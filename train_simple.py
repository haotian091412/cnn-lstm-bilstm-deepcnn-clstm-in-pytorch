# -*- coding: utf-8 -*-
"""
简化的训练对比脚本
使用真实数据，测试关键模型
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtext import data
from torch.autograd import Variable
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DataLoader import mydatasets_self_five

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class Args:
    def __init__(self):
        self.epochs = 10
        self.batch_size = 32
        self.lr = 0.001
        self.cuda = False
        self.embed_dim = 100
        self.kernel_num = 50
        self.kernel_sizes = [3, 4, 5]
        self.dropout = 0.5
        self.dropout_embed = 0.2
        self.max_norm = None
        self.batch_normalizations = False
        self.linear_hidden_size = 100
        self.lstm_hidden_dim = 100
        self.lstm_num_layers = 1
        self.bidirectional = True
        self.char_data = False
        self.min_freq = 1
        self.epochs_shuffle = True
        self.Adam = True
        self.SGD = False
        self.Adadelta = False
        self.init_weight_decay = 0
        self.momentum_value = 0.9
        self.wide_conv = False
        self.init_weight = False
        self.init_weight_value = 1.0
        self.bath_norm_momentum = 0.1
        self.batch_norm_affine = True

def load_data(args):
    print("Loading data...")
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
        path="",
        train="./Data/raw.clean.train",
        dev="./Data/raw.clean.dev",
        test="./Data/raw.clean.test",
        char_data=args.char_data,
        text_field=text_field,
        label_field=label_field
    )
    
    print(f"Train samples: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
    
    text_field.build_vocab(train_data, min_freq=args.min_freq)
    label_field.build_vocab(train_data)
    
    print(f"Vocab size: {len(text_field.vocab)}")
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(args.batch_size, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=args.epochs_shuffle,
        sort=False
    )
    
    return train_iter, dev_iter, test_iter, text_field

def train_epoch(model, train_iter, args, is_cnn_model=False):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    if args.Adam:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    elif args.SGD:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay,
                                    momentum=args.momentum_value)
    elif args.Adadelta:
        optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    
    for batch in train_iter:
        feature, target = batch.text, batch.label
        target.data.sub_(1)
        
        if is_cnn_model:
            feature = feature.t().contiguous()
        
        if args.cuda:
            feature, target = feature.cuda(), target.cuda()
        
        target = Variable(target)
        optimizer.zero_grad()
        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.data.item()
        pred = torch.max(logit, 1)[1].view(target.size())
        correct += (pred.data == target.data).sum()
        total += target.size(0)
    
    avg_loss = total_loss / len(train_iter) if len(train_iter) > 0 else 0
    accuracy = 100.0 * correct / total if total > 0 else 0
    return avg_loss, accuracy

def evaluate(model, data_iter, args, is_cnn_model=False):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in data_iter:
        feature, target = batch.text, batch.label
        target.data.sub_(1)
        
        if is_cnn_model:
            feature = feature.t().contiguous()
        
        if args.cuda:
            feature, target = feature.cuda(), target.cuda()
        
        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        
        total_loss += loss.data.item()
        pred = torch.max(logit, 1)[1].view(target.size())
        correct += (pred.data == target.data).sum()
        total += target.size(0)
    
    avg_loss = total_loss / len(data_iter) if len(data_iter) > 0 else 0
    accuracy = 100.0 * correct / total if total > 0 else 0
    return avg_loss, accuracy

def get_model(model_name, args):
    if model_name == 'CNN':
        from models.model_CNN import CNN_Text
        return CNN_Text(args), True
    elif model_name == 'LSTM':
        from models.model_LSTM import LSTM
        return LSTM(args), False
    elif model_name == 'BiLSTM':
        from models.model_BiLSTM import BiLSTM
        return BiLSTM(args), False
    elif model_name == 'CNN_LSTM':
        from models.model_CNN_LSTM import CNN_LSTM
        return CNN_LSTM(args), False
    elif model_name == 'CNN_BiLSTM':
        from models.model_CNN_BiLSTM import CNN_BiLSTM
        return CNN_BiLSTM(args), False
    elif model_name == 'CNN_LSTM_Serial':
        from models.model_CNN_LSTM_Serial import CNN_LSTM_Serial
        return CNN_LSTM_Serial(args), False
    elif model_name == 'LSTM_CNN_Serial':
        from models.model_LSTM_CNN_Serial import LSTM_CNN_Serial
        return LSTM_CNN_Serial(args), False
    elif model_name == 'CNN_BiLSTM_Serial':
        from models.model_CNN_BiLSTM_Serial import CNN_BiLSTM_Serial
        return CNN_BiLSTM_Serial(args), False
    elif model_name == 'BiLSTM_CNN_Serial':
        from models.model_BiLSTM_CNN_Serial import BiLSTM_CNN_Serial
        return BiLSTM_CNN_Serial(args), False
    else:
        raise ValueError(f"Unknown model: {model_name}")

def train_model(model_name, train_iter, dev_iter, test_iter, text_field, args):
    print(f"\n{'='*50}")
    print(f"Training {model_name}")
    print(f"{'='*50}")
    
    args.embed_num = len(text_field.vocab)
    args.class_num = 5
    args.paddingId = text_field.vocab.stoi['<pad>']
    args.word_Embedding = False
    
    model, is_cnn_model = get_model(model_name, args)
    
    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:,}")
    print(f"Input format: {'CNN-style (batch_first)' if is_cnn_model else 'LSTM-style (seq_first)'}")
    
    best_dev_acc = 0.0
    best_test_acc = 0.0
    best_epoch = 0
    train_times = []
    epoch_records = []
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_epoch(model, train_iter, args, is_cnn_model)
        epoch_time = time.time() - start_time
        train_times.append(epoch_time)
        
        dev_loss, dev_acc = evaluate(model, dev_iter, args, is_cnn_model)
        test_loss, test_acc = evaluate(model, test_iter, args, is_cnn_model)
        
        epoch_records.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'dev_loss': dev_loss,
            'dev_acc': dev_acc,
            'test_loss': test_loss,
            'test_acc': test_acc,
            'time': epoch_time
        })
        
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_test_acc = test_acc
            best_epoch = epoch
        
        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
              f"Time: {epoch_time:.2f}s")
    
    avg_epoch_time = sum(train_times) / len(train_times) if train_times else 0
    total_train_time = sum(train_times)
    
    return {
        'model_name': model_name,
        'param_count': param_count,
        'best_dev_acc': best_dev_acc,
        'best_test_acc': best_test_acc,
        'best_epoch': best_epoch,
        'avg_epoch_time': avg_epoch_time,
        'total_train_time': total_train_time,
        'is_cnn_style': is_cnn_model,
        'epoch_records': epoch_records
    }

def main():
    print("="*80)
    print("简化版模型对比实验 (真实数据 - 10轮训练)")
    print("="*80)
    
    args = Args()
    args.epochs = 10
    
    models_to_compare = [
        'CNN',
        'LSTM',
        'BiLSTM',
        'CNN_LSTM',
        'CNN_BiLSTM',
        'CNN_LSTM_Serial',
        'LSTM_CNN_Serial',
        'CNN_BiLSTM_Serial',
        'BiLSTM_CNN_Serial',
    ]
    
    train_iter, dev_iter, test_iter, text_field = load_data(args)
    
    results = []
    for model_name in models_to_compare:
        try:
            result = train_model(model_name, train_iter, dev_iter, test_iter, text_field, args)
            results.append(result)
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*100)
    print("对比结果汇总")
    print("="*100)
    
    print(f"\n{'模型名称':<25} {'参数数量':<12} {'最佳Dev准确率':<15} {'最佳Test准确率':<15} {'最佳轮次':<10} {'平均每轮时间':<12}")
    print("-"*95)
    
    for r in results:
        print(f"{r['model_name']:<25} {r['param_count']:<12,} {r['best_dev_acc']:<15.2f}% {r['best_test_acc']:<15.2f}% {r['best_epoch']:<10} {r['avg_epoch_time']:<12.2f}s")
    
    print("\n" + "="*100)
    print("详细训练过程记录")
    print("="*100)
    
    for r in results:
        print(f"\n[{r['model_name']}] 训练过程:")
        print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Dev Loss':<12} {'Dev Acc':<12} {'Test Acc':<12} {'Time':<10}")
        print("-"*85)
        for record in r['epoch_records']:
            marker = "*" if record['epoch'] == r['best_epoch'] else " "
            print(f"{record['epoch']:<6}{marker} {record['train_loss']:<12.4f} {record['train_acc']:<12.2f}% {record['dev_loss']:<12.4f} {record['dev_acc']:<12.2f}% {record['test_acc']:<12.2f}% {record['time']:<10.2f}s")
    
    print("\n" + "="*100)
    print("分析总结")
    print("="*100)
    
    base_models = [r for r in results if r['model_name'] in ['CNN', 'LSTM', 'BiLSTM']]
    parallel_models = [r for r in results if r['model_name'] in ['CNN_LSTM', 'CNN_BiLSTM']]
    serial_models = [r for r in results if 'Serial' in r['model_name']]
    
    print("\n1. 基础模型对比:")
    for r in base_models:
        print(f"   {r['model_name']:8} -> Test Acc: {r['best_test_acc']:.2f}%, Params: {r['param_count']:,}, Best Epoch: {r['best_epoch']}")
    
    print("\n2. 并联模型 vs 基础模型:")
    for pm in parallel_models:
        print(f"\n   {pm['model_name']} (并联) -> Test Acc: {pm['best_test_acc']:.2f}%, Params: {pm['param_count']:,}")
        print("   对比分析:")
        for r in base_models:
            diff = pm['best_test_acc'] - r['best_test_acc']
            param_ratio = pm['param_count'] / r['param_count'] if r['param_count'] > 0 else 0
            print(f"   - 相比 {r['model_name']:5}: 准确率 {'+' if diff >= 0 else ''}{diff:.2f}%, 参数 {'+' if param_ratio-1 >= 0 else ''}{(param_ratio-1)*100:.1f}%")
    
    print("\n3. 串联模型对比:")
    for r in serial_models:
        print(f"   {r['model_name']:25} -> Test Acc: {r['best_test_acc']:.2f}%, Params: {r['param_count']:,}, Best Epoch: {r['best_epoch']}")
    
    print("\n4. 串联 vs 并联 vs 基础模型:")
    if parallel_models and serial_models:
        print(f"\n   并联模型:")
        for pm in parallel_models:
            print(f"   {pm['model_name']:25} -> Test Acc: {pm['best_test_acc']:.2f}%, Params: {pm['param_count']:,}")
        
        print(f"\n   串联模型:")
        for r in serial_models:
            print(f"   {r['model_name']:25} -> Test Acc: {r['best_test_acc']:.2f}%, Params: {r['param_count']:,}")
    
    print("\n5. 运行时间对比:")
    for r in results:
        print(f"   {r['model_name']:25} -> 平均每轮: {r['avg_epoch_time']:.2f}s, 总时间: {r['total_train_time']:.2f}s")
    
    print("\n6. 输入格式说明:")
    print("   - CNN模型期望 (batch_size, seq_length) 格式 - 需要 feature.data.t_() 转置")
    print("   - 其他模型期望 (seq_length, batch_size) 格式 - TorchText原生格式，无需转置")
    
    print("\n7. 架构差异总结:")
    print("   并联 (Parallel): 输入同时进入CNN和LSTM/BiLSTM，独立提取特征后拼接融合")
    print("   串联 (Serial): 前一个模型的输出作为后一个模型的输入，形成特征抽象流水线")
    print("      - CNN→LSTM: CNN提取局部特征 → LSTM建模时序依赖")
    print("      - LSTM→CNN: LSTM建模时序依赖 → CNN提取高级特征")
    print("      - CNN→BiLSTM: CNN提取局部特征 → BiLSTM双向建模时序依赖")
    print("      - BiLSTM→CNN: BiLSTM双向建模时序依赖 → CNN提取高级特征")
    
    return results

if __name__ == "__main__":
    results = main()
