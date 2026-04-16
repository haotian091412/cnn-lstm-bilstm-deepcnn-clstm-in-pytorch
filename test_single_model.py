# -*- coding: utf-8 -*-
"""
测试单个模型的训练
"""

import os
import sys
import time
import torch
import torch.nn.functional as F
from torchtext import data
from torch.autograd import Variable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DataLoader import mydatasets_self_five
from Config import config

config = config.Config()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def main():
    print("="*60)
    print("测试单个模型训练 (真实数据)")
    print("="*60)
    
    config.epochs = 2
    config.batch_size = 32
    config.lr = 0.001
    config.cuda = False
    config.embed_dim = 100
    config.kernel_num = 50
    config.kernel_sizes = [3, 4, 5]
    config.dropout = 0.5
    config.dropout_embed = 0.2
    config.max_norm = None
    config.batch_normalizations = False
    config.linear_hidden_size = 100
    config.lstm_hidden_dim = 100
    config.lstm_num_layers = 1
    config.bidirectional = True
    config.char_data = False
    config.min_freq = 1
    config.epochs_shuffle = True
    
    print("\nLoading data...")
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
        path="",
        train="./Data/raw.clean.train",
        dev="./Data/raw.clean.dev",
        test="./Data/raw.clean.test",
        char_data=config.char_data,
        text_field=text_field,
        label_field=label_field
    )
    
    print(f"Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
    
    text_field.build_vocab(train_data, min_freq=config.min_freq)
    label_field.build_vocab(train_data)
    
    print(f"Vocab size: {len(text_field.vocab)}")
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    config.embed_num = len(text_field.vocab)
    config.class_num = 5
    config.paddingId = text_field.vocab.stoi['<pad>']
    config.word_Embedding = False
    
    print("\n" + "="*60)
    print("测试1: CNN模型 (需要batch_first格式)")
    print("="*60)
    
    from models.model_CNN import CNN_Text
    cnn_model = CNN_Text(config)
    print(f"CNN parameters: {count_parameters(cnn_model):,}")
    
    print("\nTraining CNN...")
    optimizer = torch.optim.Adam(cnn_model.parameters(), lr=config.lr)
    
    for epoch in range(1, config.epochs + 1):
        cnn_model.train()
        total_loss = 0
        correct = 0
        total = 0
        start_time = time.time()
        
        for batch in train_iter:
            feature, target = batch.text, batch.label
            target.data.sub_(1)
            
            feature.data.t_()
            
            if config.cuda:
                feature, target = feature.cuda(), target.cuda()
            
            target = Variable(target)
            optimizer.zero_grad()
            logit = cnn_model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data.item()
            pred = torch.max(logit, 1)[1].view(target.size())
            correct += (pred.data == target.data).sum()
            total += target.size(0)
        
        epoch_time = time.time() - start_time
        train_loss = total_loss / len(train_iter)
        train_acc = 100.0 * correct / total
        
        cnn_model.eval()
        test_correct = 0
        test_total = 0
        for batch in test_iter:
            feature, target = batch.text, batch.label
            target.data.sub_(1)
            feature.data.t_()
            
            logit = cnn_model(feature)
            pred = torch.max(logit, 1)[1].view(target.size())
            test_correct += (pred.data == target.data).sum()
            test_total += target.size(0)
        
        test_acc = 100.0 * test_correct / test_total
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, Time={epoch_time:.2f}s")
    
    print("\n" + "="*60)
    print("测试2: LSTM模型 (需要seq_first格式)")
    print("="*60)
    
    from models.model_LSTM import LSTM_Text
    lstm_model = LSTM_Text(config)
    print(f"LSTM parameters: {count_parameters(lstm_model):,}")
    
    print("\nTraining LSTM...")
    optimizer = torch.optim.Adam(lstm_model.parameters(), lr=config.lr)
    
    for epoch in range(1, config.epochs + 1):
        lstm_model.train()
        total_loss = 0
        correct = 0
        total = 0
        start_time = time.time()
        
        for batch in train_iter:
            feature, target = batch.text, batch.label
            target.data.sub_(1)
            
            if config.cuda:
                feature, target = feature.cuda(), target.cuda()
            
            target = Variable(target)
            optimizer.zero_grad()
            logit = lstm_model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.data.item()
            pred = torch.max(logit, 1)[1].view(target.size())
            correct += (pred.data == target.data).sum()
            total += target.size(0)
        
        epoch_time = time.time() - start_time
        train_loss = total_loss / len(train_iter)
        train_acc = 100.0 * correct / total
        
        lstm_model.eval()
        test_correct = 0
        test_total = 0
        for batch in test_iter:
            feature, target = batch.text, batch.label
            target.data.sub_(1)
            
            logit = lstm_model(feature)
            pred = torch.max(logit, 1)[1].view(target.size())
            test_correct += (pred.data == target.data).sum()
            test_total += target.size(0)
        
        test_acc = 100.0 * test_correct / test_total
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%, Time={epoch_time:.2f}s")
    
    print("\n" + "="*60)
    print("测试完成!")
    print("="*60)
    
    print("\n关键发现:")
    print("1. CNN模型需要输入格式: (batch_size, seq_length) - 使用 feature.data.t_() 转置")
    print("2. LSTM模型需要输入格式: (seq_length, batch_size) - TorchText原生格式，无需转置")
    print("3. 并联和串联模型都遵循LSTM风格的输入格式")

if __name__ == "__main__":
    main()
