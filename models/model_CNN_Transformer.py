# @Author : CNN Transformer Model
# @File : model_CNN_Transformer.py
# @Contact : CNN and Transformer in parallel, then concatenate for prediction

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
import math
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
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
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
        Co = args.kernel_num
        Ks = args.kernel_sizes
        
        self.nhead = args.transformer_nhead
        self.num_layers = args.transformer_num_layers
        self.dim_feedforward = args.transformer_dim_feedforward
        
        self.embed = nn.Embedding(V, D, padding_idx=args.paddingId)
        if args.word_Embedding:
            self.embed.weight.data.copy_(args.pretrained_weight)
        
        # CNN branch
        self.convs1 = nn.ModuleList([
            nn.Conv2d(1, Co, (K, D)) for K in Ks
        ])
        
        # Transformer branch
        self.pos_encoder = PositionalEncoding(D, dropout=args.dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=args.dropout,
            batch_first=False
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        self.dropout = nn.Dropout(args.dropout)
        self.dropout_embed = nn.Dropout(args.dropout_embed)
        
        # Fusion layer: CNN output (len(Ks)*Co) + Transformer output (D)
        fusion_dim = len(Ks) * Co + D
        self.fc1 = nn.Linear(fusion_dim, fusion_dim // 2)
        self.fc2 = nn.Linear(fusion_dim // 2, C)

    def forward(self, x):
        embed = self.embed(x)
        embed = self.dropout_embed(embed)
        
        seq_len, batch_size, D = embed.size()
        
        # CNN branch: needs (batch_size, 1, seq_len, D)
        cnn_input = embed.permute(1, 0, 2).unsqueeze(1)
        cnn_features = [F.relu(conv(cnn_input)).squeeze(3) for conv in self.convs1]
        cnn_features = [F.max_pool1d(feat, feat.size(2)).squeeze(2) for feat in cnn_features]
        cnn_out = torch.cat(cnn_features, 1)
        cnn_out = self.dropout(cnn_out)
        
        # Transformer branch: needs (seq_len, batch_size, D)
        transformer_input = embed
        transformer_input = self.pos_encoder(transformer_input)
        transformer_out = self.transformer_encoder(transformer_input)
        transformer_out = transformer_out.permute(1, 0, 2)
        transformer_out = transformer_out.permute(0, 2, 1)
        transformer_out = F.max_pool1d(transformer_out, transformer_out.size(2)).squeeze(2)
        transformer_out = self.dropout(transformer_out)
        
        # Concatenate CNN and Transformer features
        combined = torch.cat((cnn_out, transformer_out), 1)
        
        # Prediction
        out = F.relu(self.fc1(combined))
        out = self.dropout(out)
        logit = self.fc2(out)
        
        return logit
