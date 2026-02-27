# @Author : CNN+Transformer Model
# @File : model_CNN_Transformer.py
# @Description : CNN for local feature extraction -> Transformer for global fusion (serial connection)

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from DataUtils.Common import seed_num
torch.manual_seed(seed_num)
random.seed(seed_num)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class CNN_Transformer(nn.Module):
    def __init__(self, args):
        super(CNN_Transformer, self).__init__()
        self.args = args
        
        V = args.embed_num
        D = args.embed_dim
        C = args.class_num
        
        self.embed = nn.Embedding(V, D, padding_idx=args.paddingId)
        if args.word_Embedding:
            self.embed.weight.data.copy_(args.pretrained_weight)
        
        self.transformer_hidden_dim = getattr(args, 'transformer_hidden_dim', 300)
        self.transformer_layers = getattr(args, 'transformer_layers', 2)
        self.transformer_heads = getattr(args, 'transformer_heads', 6)
        
        dropout = 0.1
        
        self.embed2hidden = nn.Sequential(
            nn.Linear(D, self.transformer_hidden_dim),
            nn.LayerNorm(self.transformer_hidden_dim)
        )
        
        self.cnn = nn.Sequential(
            nn.Conv1d(
                in_channels=self.transformer_hidden_dim,
                out_channels=self.transformer_hidden_dim,
                kernel_size=3,
                padding=1
            ),
            nn.GELU(),
            nn.Conv1d(
                in_channels=self.transformer_hidden_dim,
                out_channels=self.transformer_hidden_dim,
                kernel_size=5,
                padding=2
            ),
            nn.GELU()
        )
        self.cnn_norm = nn.LayerNorm(self.transformer_hidden_dim)
        
        self.pos_encoder = PositionalEncoding(self.transformer_hidden_dim, dropout)
        
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=self.transformer_hidden_dim,
            nhead=self.transformer_heads,
            dim_feedforward=self.transformer_hidden_dim * 4,
            dropout=dropout,
            activation='gelu',
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=self.transformer_layers)
        
        self.final_norm = nn.LayerNorm(self.transformer_hidden_dim * 2)
        
        self.fc = nn.Linear(self.transformer_hidden_dim * 2, C)
        
    def forward(self, x):
        x = x.transpose(0, 1)
        
        x_embed = self.embed(x)
        
        h = self.embed2hidden(x_embed)
        
        # CNN branch: local n-gram features
        cnn_in = h.transpose(1, 2)
        cnn_out = self.cnn(cnn_in)
        cnn_out = cnn_out.transpose(1, 2)
        cnn_out = self.cnn_norm(cnn_out)
        
        # Transformer branch: global attention features
        transformer_in = h.transpose(0, 1)
        transformer_in = self.pos_encoder(transformer_in)
        transformer_out = self.transformer_encoder(transformer_in)
        transformer_out = transformer_out.transpose(0, 1)
        
        # Pool both features
        cnn_pooled = torch.mean(cnn_out, dim=1)
        transformer_pooled = torch.mean(transformer_out, dim=1)
        
        # Concatenate: combine local and global features
        combined = torch.cat([cnn_pooled, transformer_pooled], dim=1)
        combined = self.final_norm(combined)
        logit = self.fc(combined)
        
        return logit
