# @Author : Transformer Model
# @File : model_Transformer.py
# @Contact : transformer for text classification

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


class TransformerEncoder(nn.Module):
    
    def __init__(self, args):
        super(TransformerEncoder, self).__init__()
        self.args = args
        
        V = args.embed_num
        D = args.embed_dim
        C = args.class_num
        
        self.nhead = args.transformer_nhead
        self.num_layers = args.transformer_num_layers
        self.dim_feedforward = args.transformer_dim_feedforward
        
        self.embed = nn.Embedding(V, D, padding_idx=args.paddingId)
        if args.word_Embedding:
            self.embed.weight.data.copy_(args.pretrained_weight)
        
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
        
        self.fc1 = nn.Linear(D, D // 2)
        self.fc2 = nn.Linear(D // 2, C)

    def forward(self, x):
        embed = self.embed(x)
        embed = embed * math.sqrt(self.args.embed_dim)
        
        embed = self.pos_encoder(embed)
        
        transformer_out = self.transformer_encoder(embed)
        
        transformer_out = torch.transpose(transformer_out, 0, 1)
        transformer_out = torch.transpose(transformer_out, 1, 2)
        out = F.max_pool1d(transformer_out, transformer_out.size(2)).squeeze(2)
        
        out = self.dropout(out)
        out = F.relu(self.fc1(out))
        out = self.dropout(out)
        logit = self.fc2(out)
        
        return logit
