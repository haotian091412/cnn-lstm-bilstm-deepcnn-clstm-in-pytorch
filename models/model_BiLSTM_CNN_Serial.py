# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : model_BiLSTM_CNN_Serial.py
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
    Neural Network: BiLSTM_CNN_Serial
    Detail: BiLSTM first, then CNN. The output sequence of BiLSTM is fed into CNN.
    This is a serial cascade, different from parallel cascade.
"""


class BiLSTM_CNN_Serial(nn.Module):
    
    def __init__(self, args):
        super(BiLSTM_CNN_Serial, self).__init__()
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

        self.bilstm = nn.LSTM(D, self.hidden_dim // 2, num_layers=self.num_layers, 
                              dropout=args.dropout, bidirectional=True, bias=False)
        print(self.bilstm)

        bilstm_output_dim = self.hidden_dim
        self.convs1 = [nn.Conv2d(Ci, Co, (K, bilstm_output_dim), padding=(K//2, 0), stride=1) for K in Ks]
        print(self.convs1)
        if self.args.cuda is True:
            for conv in self.convs1:
                conv = conv.cuda()

        in_fea = len(Ks) * Co
        self.hidden2label1 = nn.Linear(in_fea, in_fea // 2)
        self.hidden2label2 = nn.Linear(in_fea // 2, C)

        self.dropout = nn.Dropout(args.dropout)
        self.dropout_embed = nn.Dropout(args.dropout_embed)

    def forward(self, x):
        embed = self.embed(x)
        embed = self.dropout_embed(embed)

        bilstm_x = embed.view(len(x), embed.size(1), -1)
        bilstm_out, _ = self.bilstm(bilstm_x)
        bilstm_out = torch.transpose(bilstm_out, 0, 1)

        cnn_x = bilstm_out.unsqueeze(1)
        cnn_x = [F.relu(conv(cnn_x)).squeeze(3) for conv in self.convs1]
        cnn_x = [F.max_pool1d(i, i.size(2)).squeeze(2) for i in cnn_x]
        cnn_x = torch.cat(cnn_x, 1)
        cnn_x = self.dropout(cnn_x)

        y = self.hidden2label1(F.tanh(cnn_x))
        y = self.hidden2label2(F.tanh(y))
        logit = y
        return logit
