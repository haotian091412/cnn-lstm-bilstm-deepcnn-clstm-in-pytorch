# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : model_CNN_BiLSTM_Serial.py
# @Last Modify Time : 2018/07/19 22:35
# @Contact : bamtercelboo@{gmail.com, 163.com}

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import random
import torch.nn.init as init
from DataUtils.Common import seed_num
torch.manual_seed(seed_num)
random.seed(seed_num)

"""
    Neural Network: CNN_BiLSTM_Serial
    Detail: CNN first, then BiLSTM. The output sequence of CNN is fed into BiLSTM.
    This is a serial cascade, different from parallel cascade.
"""


class CNN_BiLSTM_Serial(nn.Module):
    
    def __init__(self, args):
        super(CNN_BiLSTM_Serial, self).__init__()
        self.args = args
        self.hidden_dim = args.lstm_hidden_dim
        self.num_layers = args.lstm_num_layers
        V = args.embed_num
        D = args.embed_dim
        C = args.class_num
        Ci = 1
        Co = args.kernel_num
        Ks = args.kernel_sizes
        self.C = C
        self.embed = nn.Embedding(V, D, padding_idx=args.paddingId)
        if args.word_Embedding:
            self.embed.weight.data.copy_(args.pretrained_weight)

        self.convs1 = nn.ModuleList([nn.Conv2d(Ci, Co, (K, D), padding=(K//2, 0), stride=1) for K in Ks])
        print(self.convs1)
        if self.args.cuda is True:
            for conv in self.convs1:
                conv = conv.cuda()

        cnn_output_dim = len(Ks) * Co
        self.bilstm = nn.LSTM(cnn_output_dim, self.hidden_dim // 2, num_layers=self.num_layers, 
                              dropout=args.dropout, bidirectional=True, bias=False)
        print(self.bilstm)

        self.hidden2label1 = nn.Linear(self.hidden_dim, self.hidden_dim // 2)
        self.hidden2label2 = nn.Linear(self.hidden_dim // 2, C)

        self.dropout = nn.Dropout(args.dropout)
        self.dropout_embed = nn.Dropout(args.dropout_embed)

    def forward(self, x):
        embed = self.embed(x)
        embed = self.dropout_embed(embed)

        cnn_x = embed
        cnn_x = torch.transpose(cnn_x, 0, 1)
        cnn_x = cnn_x.unsqueeze(1)
        
        cnn_outputs = []
        seq_lengths = []
        for conv in self.convs1:
            conv_out = F.relu(conv(cnn_x)).squeeze(3)
            seq_lengths.append(conv_out.size(2))
            conv_out = torch.transpose(conv_out, 1, 2)
            cnn_outputs.append(conv_out)
        
        min_seq_length = min(seq_lengths)
        cnn_outputs = [out[:, :min_seq_length, :] for out in cnn_outputs]
        
        cnn_out = torch.cat(cnn_outputs, dim=2)
        cnn_out = torch.transpose(cnn_out, 0, 1)
        
        bilstm_out, _ = self.bilstm(cnn_out)
        bilstm_out = torch.transpose(bilstm_out, 0, 1)
        bilstm_out = torch.transpose(bilstm_out, 1, 2)
        bilstm_out = F.tanh(bilstm_out)
        bilstm_out = F.max_pool1d(bilstm_out, bilstm_out.size(2)).squeeze(2)
        
        y = self.hidden2label1(bilstm_out)
        y = self.hidden2label2(y)
        logit = y
        return logit
