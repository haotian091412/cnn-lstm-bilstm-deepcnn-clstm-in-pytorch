# -*- coding: utf-8 -*-
"""
真实数据训练对比脚本
对比以下模型：
1. 基础模型：CNN, LSTM, BiLSTM
2. 并联模型：CNN_LSTM, CNN_BiLSTM
3. 串联模型：CNN_LSTM_Serial, LSTM_CNN_Serial, CNN_BiLSTM_Serial, BiLSTM_CNN_Serial
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtext import data
from torch.autograd import Variable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DataLoader import mydatasets_self_five
from Config import config

config = config.Config()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_data():
    print("Loading data...")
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
    
    print(f"Train samples: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
    
    text_field.build_vocab(train_data, min_freq=config.min_freq)
    label_field.build_vocab(train_data)
    
    print(f"Vocab size: {len(text_field.vocab)}")
    print(f"Number of classes: {len(label_field.vocab)}")
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    return train_iter, dev_iter, test_iter, text_field, label_field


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
            feature.data.t_()
        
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
            feature.data.t_()
        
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
        from models.model_LSTM import LSTM_Text
        return LSTM_Text(args), False
    elif model_name == 'BiLSTM':
        from models.model_BiLSTM import BiLSTM_Text
        return BiLSTM_Text(args), False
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
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    args.embed_num = len(text_field.vocab)
    args.class_num = 5
    args.paddingId = text_field.vocab.stoi['<pad>']
    args.word_Embedding = False
    
    model, is_cnn_model = get_model(model_name, args)
    
    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:,}")
    print(f"Input format: {'CNN-style (batch_first)' if is_cnn_model else 'LSTM-style (seq_first)'}")
    
    if args.cuda:
        model.cuda()
    
    best_dev_acc = 0.0
    best_test_acc = 0.0
    train_times = []
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_epoch(model, train_iter, args, is_cnn_model)
        epoch_time = time.time() - start_time
        train_times.append(epoch_time)
        
        dev_loss, dev_acc = evaluate(model, dev_iter, args, is_cnn_model)
        test_loss, test_acc = evaluate(model, test_iter, args, is_cnn_model)
        
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_test_acc = test_acc
        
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
        'avg_epoch_time': avg_epoch_time,
        'total_train_time': total_train_time,
        'is_cnn_style': is_cnn_model
    }


def main():
    print("="*70)
    print("真实数据模型对比实验")
    print("="*70)
    
    config.epochs = 5
    config.batch_size = 32
    config.lr = 0.001
    config.cuda = False
    config.Adam = True
    config.SGD = False
    config.Adadelta = False
    config.init_weight_decay = 0
    config.momentum_value = 0.9
    config.embed_dim = 100
    config.kernel_num = 100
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
    
    train_iter, dev_iter, test_iter, text_field, label_field = load_data()
    
    results = []
    for model_name in models_to_compare:
        try:
            result = train_model(model_name, train_iter, dev_iter, test_iter, text_field, config)
            results.append(result)
        except Exception as e:
            print(f"Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "="*85)
    print("对比结果汇总")
    print("="*85)
    
    print(f"\n{'模型名称':<25} {'参数数量':<12} {'最佳Dev准确率':<15} {'最佳Test准确率':<15} {'平均每轮时间':<12} {'总训练时间':<12}")
    print("-"*95)
    
    for r in results:
        print(f"{r['model_name']:<25} {r['param_count']:<12,} {r['best_dev_acc']:<15.2f}% {r['best_test_acc']:<15.2f}% {r['avg_epoch_time']:<12.2f}s {r['total_train_time']:<12.2f}s")
    
    print("\n" + "="*85)
    print("分析总结")
    print("="*85)
    
    base_models = [r for r in results if r['model_name'] in ['CNN', 'LSTM', 'BiLSTM']]
    parallel_models = [r for r in results if r['model_name'] in ['CNN_LSTM', 'CNN_BiLSTM']]
    serial_models = [r for r in results if 'Serial' in r['model_name']]
    
    print("\n1. 基础模型对比:")
    for r in base_models:
        print(f"   {r['model_name']}: Test Acc = {r['best_test_acc']:.2f}%, Params = {r['param_count']:,}, Epoch Time = {r['avg_epoch_time']:.2f}s")
    
    print("\n2. 并联模型 vs 基础模型:")
    for r in parallel_models:
        print(f"   {r['model_name']}: Test Acc = {r['best_test_acc']:.2f}%, Params = {r['param_count']:,}, Epoch Time = {r['avg_epoch_time']:.2f}s")
    
    print("\n3. 串联模型对比:")
    for r in serial_models:
        print(f"   {r['model_name']}: Test Acc = {r['best_test_acc']:.2f}%, Params = {r['param_count']:,}, Epoch Time = {r['avg_epoch_time']:.2f}s")
    
    print("\n4. 输入格式差异说明:")
    print("   - CNN模型期望 (batch_size, seq_length) 格式 - 需要在训练时转置")
    print("   - LSTM/BiLSTM/并联/串联模型期望 (seq_length, batch_size) 格式 - TorchText原生格式")
    
    return results


if __name__ == "__main__":
    results = main()
