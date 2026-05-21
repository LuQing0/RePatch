import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm
import math
# from layers.SelfAttention_Family import FullAttention, AttentionLayer

def create_patch(xb, patch_len, stride):
    """
    xb: [bs x seq_len x n_vars]
    """
    seq_len = xb.shape[1]
    num_patch = (max(seq_len, patch_len)-patch_len) // stride + 1
    tgt_len = patch_len  + stride*(num_patch-1)
    s_begin = seq_len - tgt_len
        
    xb = xb[:, s_begin:, :]                                                    # xb: [bs x tgt_len x nvars]
    xb = xb.unfold(dimension=1, size=patch_len, step=stride)                 # xb: [bs x num_patch x n_vars x patch_len]
    return xb, num_patch

def random_masking(xb, mask_ratio):
    '''
    Randomly mask the input sequence.
    Args:
        xb: [bs x num_patch x n_vars x patch_len]
        mask_ratio: float, the ratio of the masked sequence
    Returns:
        x_masked: [bs x num_patch x n_vars x patch_len]
        x_kept: [bs x len_keep x n_vars x patch_len]
        mask: [bs x num_patch x n_vars]
        ids_restore: [bs x num_patch x n_vars]
    '''
    # xb: [bs x num_patch x n_vars x patch_len]
    bs, L, nvars, D = xb.shape
    x = xb.clone()
    
    len_keep = int(L * (1 - mask_ratio))
        
    noise = torch.rand(bs, L, nvars, device=xb.device)  # noise in [0, 1], bs x L x nvars
        
    # sort noise for each sample
    ids_shuffle = torch.argsort(noise, dim=1)  # ascend: small is keep, large is remove
    ids_restore = torch.argsort(ids_shuffle, dim=1)                                     # ids_restore: [bs x L x nvars]

    # keep the first subset
    ids_keep = ids_shuffle[:, :len_keep, :]                                              # ids_keep: [bs x len_keep x nvars]         
    x_kept = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, 1, D))     # x_kept: [bs x len_keep x nvars  x patch_len]
   
    # removed x
    x_removed = torch.zeros(bs, L-len_keep, nvars, D, device=xb.device)                 # x_removed: [bs x (L-len_keep) x nvars x patch_len]
    x_ = torch.cat([x_kept, x_removed], dim=1)                                          # x_: [bs x L x nvars x patch_len]

    # combine the kept part and the removed one
    x_masked = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1,1,1,D)) # x_masked: [bs x num_patch x nvars x patch_len]

    # generate the binary mask: 0 is keep, 1 is remove
    mask = torch.ones([bs, L, nvars], device=x.device)                                  # mask: [bs x num_patch x nvars]
    mask[:, :len_keep, :] = 0
    # unshuffle to get the binary mask
    mask = torch.gather(mask, dim=1, index=ids_restore)                                  # [bs x num_patch x nvars]
    return x_masked, x_kept, mask, ids_restore


def gaussian_masking(
    xb: torch.Tensor, # [bs, n_patch, n_vars, patch_len/d_model]
    ps: torch.Tensor,  # [batch, n_vars, n_patch] 
    mask_ratio: float,     
):
    batch, n_vars, n_patch = ps.shape
    all_lengths = ps.flatten()
    valid_lengths = all_lengths[all_lengths > 0]
    
    L_min = max(3, torch.quantile(valid_lengths.float(), 0.05).item())
    L_max = min(32, torch.quantile(valid_lengths.float(), 0.95).item())
    L_opt = 0.7 * torch.median(valid_lengths).item() + 0.3 * torch.mean(valid_lengths.float()).item()

    L_opt = max(L_min + 1, min(L_opt, L_max - 1))
    # print('L_min: {}, L_max: {}, L_opt: {}'.format(L_min, L_max, L_opt))
    sigma = max(1.0, (L_opt - L_min) / 2) 

    diff = (ps - L_opt) / sigma
    prob_base = mask_ratio * torch.exp(-0.5 * diff**2)
    
    k = int(round(n_patch * mask_ratio))
    
    P_clamped = prob_base.clamp(min=1e-8)
    noise = -torch.log(-torch.log(torch.rand_like(P_clamped) + 1e-8))  
    
    scores = torch.log(P_clamped) + noise
    
    _, topk_indices = torch.topk(scores, k, dim=-1)  # [batch, n_vars, k]
    
    mask = torch.zeros_like(ps, dtype=torch.bool) # [bs, n_vars, n_patch]
    mask.scatter_(-1, topk_indices, True)
    mask = mask.permute(0, 2, 1) # [bs, n_patch, n_vars]
    
    masked_inputs = xb.masked_fill(mask.unsqueeze(-1), 0) 
    # [bs, n_patch, n_vars, patch_len/d_model] mask: [bs, n_patch, n_vars]
    return masked_inputs, mask

class FixedPatching(nn.Module):
    def __init__(self, patch_len, stride, padding):
        super(FixedPatching, self).__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

    def forward(self, x):
        x = self.padding_patch_layer(x)
        bs, n_vars, L = x.shape
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, N, n_patch, patch_len]
        s_pos = torch.arange(0, L - self.patch_len + 1, step=self.stride, device=x.device).unsqueeze(0).unsqueeze(0).repeat(bs, n_vars, 1)
        p_len = torch.full((bs, n_vars, x.shape[2]), self.patch_len, device=x.device)  # [B, N, n_patch]
        e_pos = s_pos + self.patch_len
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        return x, s_pos, e_pos, None

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        self.tokenConv = nn.Conv1d(in_channels=c_in, out_channels=d_model,
                                   kernel_size=3, padding=padding, padding_mode='circular', bias=False)
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='fixed', freq='h'):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == 'fixed' else nn.Embedding
        if freq == 't':
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = self.minute_embed(x[:, :, 4]) if hasattr(
            self, 'minute_embed') else 0.
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type='timeF', freq='h'):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {'h': 4, 't': 5, 's': 6,
                    'm': 1, 'a': 1, 'w': 2, 'd': 3, 'b': 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = self.value_embedding(
                x) + self.temporal_embedding(x_mark) + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = TemporalEmbedding(d_model=d_model, embed_type=embed_type,
                                                    freq=freq) if embed_type != 'timeF' else TimeFeatureEmbedding(
            d_model=d_model, embed_type=embed_type, freq=freq)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout, mask_ratio=0.0):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)
        self.mask_ratio = mask_ratio

        print('PatchEmbedding: patch_len: {}, stride: {}, padding: {}'.format(patch_len, stride, padding))

    def forward(self, x):

        B, n_vars, L = x.shape

        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride) # [B, N, n_patch, patch_len]
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3])) # [B*N, n_patch, patch_len]
        mask = None
        if self.mask_ratio > 0:
            x_patch_ = x.reshape(B, n_vars, -1, self.patch_len).permute(0, 2, 1, 3) # [B, n_patch, N, patch_len]
            x_patch, _, mask, ids_restore = random_masking(x_patch_, self.mask_ratio) # patch: [B, n_patch, N, patch_len] mask: [B, n_patch, N]
            x_patch = x_patch.permute(0, 2, 1, 3).reshape(B*n_vars, -1, self.patch_len) # [B*N, n_patch, patch_len]
            mask = torch.repeat_interleave(mask.permute(0, 2, 1).bool(), self.patch_len, dim=-1) # [B, N, n_patch] -> [B, N, n_patch*patch_len=L]
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars, mask



from torch.nn.utils.rnn import pad_sequence

def segment_and_pad(S: torch.Tensor, P: torch.Tensor) -> tuple:
    B, L, D = S.shape
    M = P.size(1)
    
    segment_lengths = P[:, 1:] - P[:, :-1]
    max_len = segment_lengths.max().item()

    batch_idx = torch.arange(B)[:, None, None].to(P.device)
    seg_idx = torch.arange(M-1)[None, :, None].to(P.device)
    pos_idx = torch.arange(max_len)[None, None, :].to(P.device) 

    global_idx = torch.minimum(P[:, :-1, None] + pos_idx, torch.tensor(L-1).to(P.device))
    padded_segments = S[batch_idx, global_idx, :]

    mask = pos_idx < segment_lengths[..., None]
    padded_segments = torch.where(mask[..., None], padded_segments, 0)
    
    return padded_segments, mask


class DynamicGRU(nn.Module):
    def __init__(self, input_size, hidden_size, seq_len, n_patch):
        super(DynamicGRU, self).__init__()
        self.hidden_size = hidden_size
        self.n_patch = n_patch
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)

        self.patch_predictor = nn.Sequential(
            nn.Linear(hidden_size, 1), 
            nn.Flatten(start_dim=-2),
            nn.ReLU(),                   
            # nn.Dropout(0.3),                 
            nn.Linear(seq_len, seq_len-1)         
        )

        self.relu = nn.ReLU()

    def forward(self, x):
        B, L, _ = x.shape
        device = x.device   
        out, _ = self.gru(x)
        patch_logits = self.patch_predictor(out)
        patch_prob = torch.sigmoid(patch_logits).clamp(min=1e-7, max=1-1e-7)
        topk_values, topk_inds = torch.topk(patch_prob, self.n_patch-1, dim=-1)
        sep_ids = torch.sort(topk_inds).values + 1 
        sep_ids_ = torch.concat([torch.full(size=(B, 1), fill_value=0, dtype=torch.long).to(device), sep_ids, torch.full(size=(B, 1), fill_value=L, dtype=torch.long).to(device)], dim=-1) 
        dynamic_patch, patch_mask = segment_and_pad(out, sep_ids_) 
        return dynamic_patch, sep_ids_, patch_prob


def extract_patches(X, Q, R, P):
    B, L = X.shape
    N = Q.shape[1]
    device = X.device
    base_indices = torch.arange(P, device=device).expand(B, N, P)
    indices = Q.unsqueeze(-1) + base_indices
    valid_mask = (indices < R.unsqueeze(-1)) & (indices < L)
    safe_indices = torch.clamp(indices, 0, L - 1)
    O = torch.gather(X.unsqueeze(1).expand(-1, N, -1), 2, safe_indices)
    O[~valid_mask] = 0
    return O


class DynamicPatchEmbedding(nn.Module):

    def __init__(self, seq_len, d_model, n_patch, dropout, mask_ratio=0.0, L_max=4):
        super().__init__()
        self.n_patch = n_patch
        self.patch_len = seq_len // n_patch
        self.L_max = L_max
        self.dynamic_patch = nn.Sequential(
            nn.Linear(seq_len, 2 * seq_len),
            nn.ReLU(),
            nn.Linear(2 * seq_len, 4 * seq_len),
            nn.ReLU(),
            nn.Linear(4 * seq_len, 2 * seq_len),
            nn.ReLU(),
            nn.Linear(2 * seq_len, seq_len - 1)
        )

        self.value_embedding = nn.Linear(self.L_max, d_model, bias=False)
        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)
        # Residual dropout
        self.dropout = nn.Dropout(dropout)
        self.mask_ratio = mask_ratio
        

    def forward(self, x: torch.Tensor):
        device = x.device
        B, N, L = x.shape
        patch_prob = self.dynamic_patch(x) 
        patch_prob = F.sigmoid(patch_prob) 

        topk_values, topk_inds = torch.topk(patch_prob, self.n_patch-1, dim=-1)
        sep_ids = torch.sort(topk_inds).values + 1 
        sep_ids = torch.concat([torch.full(size=(B, N, 1), fill_value=0, dtype=torch.long).to(device), sep_ids, torch.full(size=(B, N, 1), fill_value=L, dtype=torch.long).to(device)], dim=-1)
        starts = sep_ids[..., :-1].float()  
        ends = sep_ids[..., 1:].float()     

        dynamic_patch_ori = extract_patches(x, sep_ids, self.L_max) 
        return dynamic_patch_ori, sep_ids, patch_prob
    

class DynamicPatching(nn.Module):
    def __init__(self, seq_len, thresh=0.8, min_len=4, max_len=10, w_factor=5):
        super().__init__()
        self.L = seq_len
        self.min_len = min_len 
        self.max_len = max_len 
        self.thresh = thresh
        self.w_factor = w_factor
        
        self.conv = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            # nn.ReLU(),
            nn.Conv1d(64, 1, kernel_size=3, padding=1), 
            nn.Sigmoid()
        )
        self.linear = nn.Sequential(
            nn.Linear(seq_len, 2 * seq_len),
            nn.LeakyReLU(),
            nn.Linear(2 * seq_len, 2 * seq_len),
            nn.LeakyReLU(),
            nn.Linear(2 * seq_len, seq_len),
            nn.Sigmoid()  
        )
    
    def gumbel_softmax_sample(self, logits: torch.Tensor, tau=0.1) -> torch.Tensor:
        B, L = logits.shape
        g = -torch.log(-torch.log(torch.rand_like(logits) + 1e-9) + 1e-9)   # Gumbel noise
        y = (logits + g) / tau
        soft = torch.softmax(y, dim=-1)   # B x L
        return soft

    def forward(self, x: torch.Tensor, mask, tau=0.1) -> torch.Tensor:
        bsn, _, seq_len = x.shape
        soft_logits = self.linear(x)
        soft_logits = soft_logits.mean(dim=1)
        soft_logits = F.softmax(soft_logits, dim=-1) 
        soft_logits = torch.clamp(soft_logits, min=1e-7, max=1-1e-7).log()
        soft_logits01 = self.gumbel_softmax_sample(soft_logits, tau=tau) 
        return soft_logits01, soft_logits
    
    def generate_masks(self, b, K=6):
        length = len(b[0])
        cum_b = torch.cumsum(b, dim=1)
        U = torch.arange(start=1, end=K+1).reshape(1, -1).repeat(length, 1).to(b.device)
        V = U - cum_b.unsqueeze(-1)
        W = 1 - torch.tanh(torch.abs(V) * self.w_factor)
        return W.permute(0, 2, 1)
        
    def extract_patches(self, X: torch.Tensor, M: torch.Tensor, K: int, P: int) -> torch.Tensor:
        B, L = X.shape
        device = X.device
        boundary_mask = M > 0.8
        counts = boundary_mask.sum(dim=1)
        max_count = counts.max().item()
        all_indices = torch.where(boundary_mask, torch.arange(L, device=device).unsqueeze(0).expand(B, -1), L)
        sorted_indices = torch.sort(all_indices, dim=1).values
        valid_mask = sorted_indices < L
        start_idx = torch.full((B, K), L, device=device, dtype=torch.long)
        end_idx = torch.full((B, K), L, device=device, dtype=torch.long)
        start_idx[:, :] = sorted_indices[:, :K]
        end_idx[:, :] = sorted_indices[:, 1:K+1]
        pos_idx = torch.arange(P, device=device).view(1, 1, P) 
        abs_idx = start_idx.unsqueeze(-1) + pos_idx
        valid_pos_mask = (abs_idx < end_idx.unsqueeze(-1)) & (abs_idx < L)
        abs_idx_clamped = torch.clamp(abs_idx, 0, L-1)
        batch_idx = torch.arange(B, device=device).view(B, 1, 1).expand(-1, K, P)
        patches = X[batch_idx, abs_idx_clamped]
        patches = patches * valid_pos_mask
        return patches, valid_pos_mask