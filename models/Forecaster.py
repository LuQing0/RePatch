import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.revin import RevIN 
from layers.basics import Transpose
import math

from models.vqvae import Model as DynamicVQVAE
from models.vqvae import Residual, ResidualStack


class SimpleMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dims, dropout=0.0):
        super(SimpleMLP, self).__init__()

        self.nlayers = len(hidden_dims)

        layers = []
        dim = in_dim
        for i in range(self.nlayers):
            layer = nn.Linear(dim, hidden_dims[i])
            layers.append(layer)
            dim = hidden_dims[i]
        self.fcs = nn.ModuleList(layers)
        self.fc_out = nn.Linear(dim, out_dim)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        """Initiate parameters in the transformer model."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        for fc in self.fcs:
            x = F.relu(fc(x))
            x = self.dropout(x)
        x = self.fc_out(x)

        return x


class MuStdModel(nn.Module):
    def __init__(self, Tin, Tout, hidden_dims, dropout=0.0, is_mlp=True):
        super(MuStdModel, self).__init__()

        # mean, std
        if is_mlp:
            self.mustd = SimpleMLP(
                in_dim=Tin + 2, out_dim=2, hidden_dims=hidden_dims, dropout=dropout
            )
        else:
            raise NotImplementedError
        self.revin_in = RevIN(num_features=Tin, eps=1e-5, affine=False)
        self.revin_out = RevIN(num_features=Tout, eps=1e-5, affine=False)
        self._reset_parameters()

    def _reset_parameters(self):
        """Initiate parameters in the transformer model."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ 
        Args:
            time: of shape (batch_size * n_vars, seq_len)
        Output:
            out: of shape (batch_size * n_vars, 2)
        """
        mean = torch.mean(x, dim=1, keepdim=True)
        std = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = torch.cat((x, mean, std), dim=1) # [bs * n_vars, seq_len + 2]
        x = self.mustd(x) # [bs * n_vars, 2]
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, emb_size: int, dropout: float = 0.0, maxlen: int = 5000):
        super(PositionalEncoding, self).__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size)) # [seq_len, d_model]
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        pos_embedding = pos_embedding.unsqueeze(-2) # [seq_len, 1, d_model]

        self.dropout = nn.Dropout(dropout)
        self.register_buffer("pos_embedding", pos_embedding)

    def forward(self, token_embedding: torch.Tensor):
        return self.dropout(
            token_embedding + self.pos_embedding[: token_embedding.size(0), :]
        )


class Decoder(nn.Module):
    def __init__(self, configs, in_channels, num_hiddens, num_residual_layers, num_residual_hiddens, compression_factor=4):
        super(Decoder, self).__init__()
        patch_len = configs.patch_len
        self.seq_len = configs.seq_len
        # self.n_patch = configs.seq_len // patch_len
        self.n_patch = configs.K
        self.compression_length = self.seq_len // compression_factor
        self.embedding_dim = configs.embedding_dim
        # [3584, 64, 10, 24]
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

            # To get the correct shape back the kernel size has to be 5 not 4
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


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.n_patch = configs.K
        self.d_model = configs.d_model
        self.embedding_dim = configs.embedding_dim
        self.pretrained_model = self.load_vqvae()
        self.has_linear_in = configs.embedding_dim != configs.d_model
        if self.has_linear_in:
            self.linear_in = nn.Linear(configs.embedding_dim, configs.d_model)

        self.pos_encoder = PositionalEncoding(configs.d_model, configs.dropout, configs.seq_len)

        encoder_layers = TransformerEncoderLayer(
            configs.d_model,
            configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            batch_first=True,
            # norm_first=norm_first,
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model,  
                        configs.n_heads,
                        d_keys=configs.d_model // configs.n_heads,
                        d_values=configs.d_model // configs.n_heads
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=nn.Sequential(Transpose(1,2), nn.BatchNorm1d(configs.d_model), Transpose(1,2))
        )
        self.decoder = Decoder(configs, in_channels=configs.embedding_dim,
                               num_hiddens=configs.block_hidden_size,
                               num_residual_layers=configs.num_residual_layers,
                               num_residual_hiddens=configs.res_hidden_size,
                               compression_factor=configs.C)

        self.linear_out = nn.Linear(configs.d_model * self.n_patch, configs.pred_len)
        self.linear = nn.Linear(configs.seq_len, configs.pred_len)

        self.use_mustd_model = configs.mustd_loss
        self.mustd_model = MuStdModel(
            Tin=configs.seq_len,
            Tout=configs.pred_len,
            hidden_dims=[512, 512],
            dropout=configs.dropout,
            is_mlp=True,
        )
        self.revin = RevIN(num_features=configs.enc_in, eps=1e-5, affine=True)


    def load_vqvae(self):
        vqvae_model = DynamicVQVAE(self.configs)
        vqvae_model.load_state_dict(torch.load(self.configs.pretrained_weight_path, map_location=self.configs.device))
        for param in vqvae_model.parameters():
            param.requires_grad = False
        return vqvae_model

    
    def _reset_parameters(self):
        """Initiate parameters in the transformer model."""
        for p in self.encoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x_enc: torch.Tensor, mode='train', optimizer=None) -> torch.Tensor:
        bs, seq_len, n_vars = x_enc.shape
        y_meanstd = self.mustd_model(x_enc.reshape(-1, seq_len))

        x_enc = self.revin(x_enc, 'norm')

        x_enc = x_enc.permute(0, 2, 1)
        dynamic_patches, binary_probs, entropy_loss, diff_mask, logits = self.pretrained_model.adaptive_patching(x_enc, mode, optimizer)
        _, mask = self.pretrained_model.dynamic_patcher.extract_patches(x_enc.reshape(-1, seq_len), binary_probs, K=self.n_patch, P=self.configs.patch_max)
        x = dynamic_patches.reshape(-1, dynamic_patches.shape[-1]).unsqueeze(1)

        z = self.pretrained_model.vqvae.encoder(x)
        vq_loss, quantized, perplexity, embedding_weight, encoding_indices, encodings = self.pretrained_model.vqvae.vq(z)

        x = quantized.permute(0, 2, 1).reshape(bs * n_vars, self.n_patch, -1, self.embedding_dim).flatten(start_dim=-2)
        x = self.pos_encoder(x.permute(1, 0, 2))
        x = x.permute(1, 0, 2)
        x, attns = self.encoder(x)
        x = x.flatten(start_dim=1)
        x = self.linear_out(x)
        x = x.reshape(bs, n_vars, -1).permute(0, 2, 1)
        

        if self.use_mustd_model:
            return x, mask, y_meanstd.reshape(bs, n_vars, 2)
        else:
            x = self.revin(x, 'denorm')
            return x, mask, y_meanstd.reshape(bs, n_vars, 2)