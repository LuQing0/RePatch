import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Embed import DynamicPatching, FixedPatching
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder as TransformerEncoder
from layers.Transformer_EncDec import EncoderLayer
from utils.losses import diffs_to_soft_labels, calculate_entropy, calculate_std


class Transpose(nn.Module):
    def __init__(self, *dims, contiguous=False): 
        super().__init__()
        self.dims, self.contiguous = dims, contiguous
    def forward(self, x):
        if self.contiguous: return x.transpose(*self.dims).contiguous()
        else: return x.transpose(*self.dims)


class Residual(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super(Residual, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv1d(in_channels=in_channels,
                      out_channels=num_residual_hiddens,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv1d(in_channels=num_residual_hiddens,
                      out_channels=num_hiddens,
                      kernel_size=1, stride=1, bias=False)
        )

    def forward(self, x):
        return x + self._block(x)


class Residual2d(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_hiddens):
        super(Residual2d, self).__init__()
        self._block = nn.Sequential(
            nn.ReLU(True),
            nn.Conv2d(in_channels=in_channels,
                      out_channels=num_residual_hiddens,
                      kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(True),
            nn.Conv2d(in_channels=num_residual_hiddens,
                      out_channels=num_hiddens,
                      kernel_size=1, stride=1, bias=False)
        )

    def forward(self, x):
        return x + self._block(x)

class ResidualStack(nn.Module):
    def __init__(self, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, is2d=False):
        super(ResidualStack, self).__init__()
        self._num_residual_layers = num_residual_layers
        residual_module = Residual2d if is2d else Residual
        self._layers = nn.ModuleList([residual_module(in_channels, num_hiddens, num_residual_hiddens)
                                      for _ in range(self._num_residual_layers)])

    def forward(self, x):
        for i in range(self._num_residual_layers):
            x = self._layers[i](x)
        return F.relu(x)


class Encoder(nn.Module):
    def __init__(self, configs, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, embedding_dim, compression_factor=4):
        super(Encoder, self).__init__()
        patch_len = configs.patch_len
        self.seq_len = configs.seq_len
        # self.n_patch = configs.seq_len // patch_len
        self.n_patch = configs.K
        self.L_max = 96
        self.embedding_dim = embedding_dim
        if compression_factor == 4:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens // 2,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_2 = nn.Conv1d(in_channels=num_hiddens // 2,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_3 = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)
            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._pre_vq_conv = nn.Conv1d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)

        elif compression_factor == 8:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens // 2,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_2 = nn.Conv1d(in_channels=num_hiddens // 2,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_A = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_3 = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)
            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._pre_vq_conv = nn.Conv1d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)

        elif compression_factor == 12:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens // 2,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_2 = nn.Conv1d(in_channels=num_hiddens // 2,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_3 = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=3, padding=1)
            self._conv_4 = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)
            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._pre_vq_conv = nn.Conv1d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)

        elif compression_factor == 16:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens // 2,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_2 = nn.Conv1d(in_channels=num_hiddens // 2,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_A = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_B = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=4,
                                     stride=2, padding=1)
            self._conv_3 = nn.Conv1d(in_channels=num_hiddens,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)
            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._pre_vq_conv = nn.Conv1d(in_channels=num_hiddens, out_channels=embedding_dim, kernel_size=1, stride=1)
        self.prev_attn = nn.Linear(self.L_max, embedding_dim)
        self.global_encoder = TransformerEncoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                        configs.pretrain_d_model,
                        configs.n_heads,
                        d_keys=configs.pretrain_d_model // configs.n_heads,
                        d_values=configs.pretrain_d_model // configs.n_heads
                    ),
                    configs.pretrain_d_model,
                    configs.pretrain_d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.pretrain_e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1, 2), nn.BatchNorm1d(configs.pretrain_d_model), Transpose(1, 2))
        )

    def forward(self, x_enc):
        bsn, _, L_max = x_enc.shape
        bsn = bsn // self.n_patch
        x = self._conv_1(x_enc)

        x = F.relu(x)

        x = self._conv_2(x)
        x = F.relu(x)

        x = self._conv_3(x)
        x = self._residual_stack(x)
        x = self._pre_vq_conv(x)
        x = x.reshape(-1, self.n_patch, x.shape[-2], x.shape[-1]).permute(0, 1, 3, 2).reshape(bsn, self.n_patch, -1)
        if self.n_patch > 1:
            x, attn = self.global_encoder(x)
        z = x.reshape(bsn, self.n_patch, -1, self.embedding_dim).reshape(bsn, -1, self.embedding_dim)
        return z


class Decoder(nn.Module):
    def __init__(self, configs, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, compression_factor=4):
        super(Decoder, self).__init__()
        patch_len = configs.patch_len
        self.seq_len = configs.seq_len
        # self.n_patch = configs.seq_len // patch_len
        self.n_patch = configs.K
        self.compression_length = self.seq_len // compression_factor
        self.embedding_dim = configs.embedding_dim
        if compression_factor == 4:
            self._conv_1 = nn.Conv2d(in_channels=in_channels,
                                     out_channels=num_hiddens,
                                     kernel_size=(self.n_patch, 3),
                                     stride=(1, 1), padding=(0, 1))

            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens,
                                                 is2d=False)

            self._conv_trans_1 = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens // 2,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_2 = nn.ConvTranspose1d(in_channels=num_hiddens // 2,
                                                    out_channels=1,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

        elif compression_factor == 8:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)

            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._conv_trans_A = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_1 = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens // 2,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_2 = nn.ConvTranspose1d(in_channels=num_hiddens // 2,
                                                    out_channels=1,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

        elif compression_factor == 12:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)

            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._conv_trans_2 = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens,
                                                    kernel_size=5,
                                                    stride=3, padding=1)

            self._conv_trans_3 = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens // 2,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_4 = nn.ConvTranspose1d(in_channels=num_hiddens // 2,
                                                    out_channels=1,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

        elif compression_factor == 16:
            self._conv_1 = nn.Conv1d(in_channels=in_channels,
                                     out_channels=num_hiddens,
                                     kernel_size=3,
                                     stride=1, padding=1)

            self._residual_stack = ResidualStack(in_channels=num_hiddens,
                                                 num_hiddens=num_hiddens,
                                                 num_residual_layers=num_residual_layers,
                                                 num_residual_hiddens=num_residual_hiddens)

            self._conv_trans_A = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_B = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_1 = nn.ConvTranspose1d(in_channels=num_hiddens,
                                                    out_channels=num_hiddens // 2,
                                                    kernel_size=4,
                                                    stride=2, padding=1)

            self._conv_trans_2 = nn.ConvTranspose1d(in_channels=num_hiddens // 2,
                                                    out_channels=1,
                                                    kernel_size=4,
                                                    stride=2, padding=1)
        

    def forward(self, inputs):
        inputs = inputs.reshape(-1, self.embedding_dim, self.n_patch, self.compression_length)
        x = self._conv_1(inputs)
        x = x.squeeze(2)
        x = self._residual_stack(x)
        x = self._conv_trans_1(x)
        x = F.relu(x)
        x = self._conv_trans_2(x)
        
        return torch.squeeze(x)


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, commitment_cost):
        super(VectorQuantizer, self).__init__()

        self._embedding_dim = embedding_dim
        self._num_embeddings = num_embeddings

        self._embedding = nn.Embedding(self._num_embeddings, self._embedding_dim)
        self._embedding.weight.data.uniform_(-1 / self._num_embeddings, 1 / self._num_embeddings)
        self._commitment_cost = commitment_cost
 
    def forward(self, inputs):
        inputs = inputs.contiguous()
        input_shape = inputs.shape

        # Flatten input
        flat_input = inputs.view(-1, self._embedding_dim)

        # Calculate distances
        distances = (torch.sum(flat_input ** 2, dim=1, keepdim=True) + torch.sum(self._embedding.weight ** 2, dim=1) - 2 * torch.matmul(flat_input, self._embedding.weight.t()))

        # Encoding
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self._num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        # Quantize and unflatten
        quantized = torch.matmul(encodings, self._embedding.weight).view(input_shape)

        # Loss
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self._commitment_cost * e_latent_loss

        quantized = inputs + (quantized - inputs).detach()

        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        return loss, quantized.permute(0, 2, 1).contiguous(), perplexity, self._embedding.weight, encoding_indices, encodings


class VQVAE(nn.Module):
    def __init__(self, configs):
        super(VQVAE, self).__init__()
        num_hiddens = configs.block_hidden_size
        num_residual_layers = configs.num_residual_layers
        num_residual_hiddens = configs.res_hidden_size
        embedding_dim = configs.embedding_dim
        num_embeddings = configs.num_embeddings
        commitment_cost = configs.commitment_cost

        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.encoder = Encoder(configs, 1, num_hiddens, num_residual_layers, num_residual_hiddens, embedding_dim)
        self.decoder = Decoder(configs, embedding_dim, num_hiddens, num_residual_layers, num_residual_hiddens)

    def forward(self, x):
        z = self.encoder(x)
        vq_loss, quantized, perplexity, embedding_weight, encoding_indices, encodings = self.vq(z)
        data_recon = self.decoder(quantized)
        return vq_loss, data_recon, perplexity, embedding_weight, encoding_indices, encodings, z
    

class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.L_max = 32
        self.seq_len = configs.seq_len
        # self.n_patch = configs.seq_len // configs.patch_len
        self.n_patch = configs.K
        print('n_patch: ', self.n_patch)
        self.L_min = configs.patch_min
        self.gumbel_tau = configs.gumbel_tau

        self.dynamic_patcher = DynamicPatching(
            seq_len=self.seq_len, thresh=configs.thresh, min_len=self.L_min, max_len=self.L_max, w_factor=configs.w
        )
        self.fixed_patcher = FixedPatching(patch_len=32, stride=12, padding=6)

        self.vqvae = VQVAE(configs)
        self.interval = 0.3
        self.upper_bound = (configs.S + 1) // 2 * self.interval
        u0 = torch.arange(-self.upper_bound, self.upper_bound+1e-6, self.interval)
        self.u = nn.Parameter(torch.atanh(u0 / self.upper_bound)[1:-1])

    def fetch_template(self):
        return self.upper_bound * F.tanh(self.u)

    def shared_eval(self, batch, optimizer, mode, comet_logger=None):
        if mode == 'train':
            optimizer.zero_grad()
            z = self.encoder(batch)
            vq_loss, quantized, perplexity, embedding_weight, encoding_indices, encodings = self.vq(z)
            data_recon = self.decoder(quantized)
            recon_error = F.mse_loss(data_recon, batch)
            loss = recon_error + vq_loss
            loss.backward()
            optimizer.step()

        if mode == 'val' or mode == 'test':
            with torch.no_grad():
                z = self.encoder(batch, self.compression_factor)
                vq_loss, quantized, perplexity, embedding_weight, encoding_indices, encodings = self.vq(z)
                data_recon = self.decoder(quantized, self.compression_factor)
                recon_error = F.mse_loss(data_recon, batch)
                loss = recon_error + vq_loss

        comet_logger.log_metric(f'{mode}_vqvae_loss_each_batch', loss.item())
        comet_logger.log_metric(f'{mode}_vqvae_vq_loss_each_batch', vq_loss.item())
        comet_logger.log_metric(f'{mode}_vqvae_recon_loss_each_batch', recon_error.item())
        comet_logger.log_metric(f'{mode}_vqvae_perplexity_each_batch', perplexity.item())

        return loss, vq_loss, recon_error, data_recon, perplexity, embedding_weight, encoding_indices, encodings
    

    def adaptive_patching(self, x: torch.Tensor, mode, optimizer):
        bs, n_vars, seq_len = x.shape
        ncount = 1
        binary_mask_matrix = torch.zeros((bs*n_vars, seq_len), device=x.device)
        binary_mask_matrix[:, 0] = 1.0
        entropy_loss = torch.zeros(1, device=x.device)
        dynamic_patches = x.reshape(-1, 1, seq_len)
        diff_mask = None
        logits = None
        template = self.fetch_template()
        while ncount < self.n_patch:
            ncount += 1
            binary_probs, logits = self.dynamic_patcher(dynamic_patches, binary_mask_matrix, tau=self.gumbel_tau)
            binary_mask_matrix = binary_mask_matrix + (1 - binary_mask_matrix) * binary_probs

            diff_mask = self.dynamic_patcher.generate_masks(binary_mask_matrix, K=ncount)
            sub_entropy_loss, dynamic_patches = self.patch_entropy_loss(x, diff_mask, template)
            entropy_loss = sub_entropy_loss
        return dynamic_patches, binary_mask_matrix, entropy_loss, diff_mask, logits
    
    def patch_entropy_loss(self, x_enc, diff_mask, template, temperature=0.1, eps=1e-4):
        bsn, P, seq_len = diff_mask.shape
        X_mask = x_enc.reshape(-1, 1, seq_len).expand(-1, P, -1) * diff_mask
        diffs = X_mask[..., 1:] - X_mask[..., :-1]
        centers = template.to(X_mask.device)
        soft_labels = diffs_to_soft_labels(diffs, centers, temperature)
        soft_labels_masked = soft_labels * diff_mask[..., 1:].unsqueeze(-1) * diff_mask[..., :-1].unsqueeze(-1)
        patch_prob = soft_labels_masked.mean(dim=2)
        patch_prob = soft_labels_masked.sum(dim=2) / (diff_mask[..., 1:] * diff_mask[..., :-1]).sum(dim=2).unsqueeze(-1).clamp(min=eps)
        patch_entropy = calculate_entropy(patch_prob)
        entropy_loss = patch_entropy.sum(dim=1)
        return entropy_loss.mean(), X_mask

    
    def forward(self, x_enc, mode='train', optimizer=None):

        bs, seq_len, n_vars = x_enc.shape
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means 
        stdev = torch.sqrt(
            torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev

        x_enc = x_enc.permute(0, 2, 1)
        dynamic_patches, binary_probs, entropy_loss, diff_mask, logits = self.adaptive_patching(x_enc, mode, optimizer)
        _, mask = self.dynamic_patcher.extract_patches(x_enc.reshape(-1, seq_len), binary_probs, K=self.n_patch, P=self.L_max)
        x = dynamic_patches.reshape(-1, dynamic_patches.shape[-1]).unsqueeze(1)
        vq_loss, data_recon, perplexity, embedding_weight, encoding_indices, encodings, z = self.vqvae(x)
        data_recon = data_recon.reshape(bs, n_vars, seq_len).permute(0, 2, 1)

        return entropy_loss, vq_loss, x_enc.permute(0, 2, 1), data_recon, perplexity, embedding_weight, encoding_indices, encodings


