# -*- coding: utf-8 -*-
"""
改进版训练脚本 - 解决过拟合问题
改进措施：
1. 早停策略 (Early Stopping)
2. 增大Dropout比例
3. L2正则化 (weight_decay)
4. 学习率调度 (ReduceLROnPlateau)
5. 梯度裁剪 (Gradient Clipping)
6. 减少模型复杂度
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchtext import data
from torch.autograd import Variable
from torch.optim.lr_scheduler import ReduceLROnPlateau

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DataLoader import mydatasets_self_five

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class EarlyStopping:
    """早停策略"""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_acc = 0.0
        self.best_epoch = 0
        self.best_state = None
    
    def __call__(self, val_loss, val_acc, model, epoch):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_acc = val_acc
            self.best_epoch = epoch
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_acc = val_acc
            self.best_epoch = epoch
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        
        return self.early_stop
    
    def restore_best_weights(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)

class Args:
    def __init__(self):
        self.epochs = 30
        self.batch_size = 32
        self.lr = 0.001
        self.cuda = False
        self.embed_dim = 100
        self.kernel_num = 30
        self.kernel_sizes = [3, 4, 5]
        self.dropout = 0.7
        self.dropout_embed = 0.4
        self.max_norm = None
        self.batch_normalizations = False
        self.linear_hidden_size = 64
        self.lstm_hidden_dim = 64
        self.lstm_num_layers = 1
        self.bidirectional = True
        self.char_data = False
        self.min_freq = 1
        self.epochs_shuffle = True
        self.Adam = True
        self.SGD = False
        self.Adadelta = False
        self.init_weight_decay = 1e-4
        self.momentum_value = 0.9
        self.wide_conv = False
        self.init_weight = False
        self.init_weight_value = 1.0
        self.bath_norm_momentum = 0.1
        self.batch_norm_affine = True
        self.gradient_clip = 5.0
        self.patience = 5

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

def train_epoch(model, train_iter, args, is_cnn_model=False, optimizer=None):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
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
        
        if args.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        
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
    
    with torch.no_grad():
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
    print(f"\n{'='*60}")
    print(f"Training {model_name} (改进版)")
    print(f"{'='*60}")
    
    args.embed_num = len(text_field.vocab)
    args.class_num = 5
    args.paddingId = text_field.vocab.stoi['<pad>']
    args.word_Embedding = False
    
    model, is_cnn_model = get_model(model_name, args)
    
    param_count = count_parameters(model)
    print(f"Model parameters: {param_count:,}")
    print(f"Dropout: {args.dropout}, Dropout_embed: {args.dropout_embed}")
    print(f"Weight decay: {args.init_weight_decay}, Gradient clip: {args.gradient_clip}")
    print(f"Patience: {args.patience}")
    
    if args.cuda:
        model.cuda()
    
    if args.Adam:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    elif args.SGD:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay,
                                    momentum=args.momentum_value)
    elif args.Adadelta:
        optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    early_stopping = EarlyStopping(patience=args.patience)
    
    train_times = []
    epoch_records = []
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_epoch(model, train_iter, args, is_cnn_model, optimizer)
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
            'time': epoch_time,
            'lr': optimizer.param_groups[0]['lr']
        })
        
        scheduler.step(dev_loss)
        
        if early_stopping(dev_loss, dev_acc, model, epoch):
            print(f"\nEarly stopping triggered at epoch {epoch}")
            break
        
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:2d} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
              f"LR: {current_lr:.2e} | Time: {epoch_time:.2f}s")
    
    early_stopping.restore_best_weights(model)
    final_test_loss, final_test_acc = evaluate(model, test_iter, args, is_cnn_model)
    
    print(f"\n{'='*60}")
    print(f"Training Results for {model_name}")
    print(f"{'='*60}")
    print(f"Best epoch: {early_stopping.best_epoch}")
    print(f"Best Dev Acc: {early_stopping.best_acc:.2f}%")
    print(f"Final Test Acc: {final_test_acc:.2f}%")
    
    avg_epoch_time = sum(train_times) / len(train_times) if train_times else 0
    total_train_time = sum(train_times)
    
    return {
        'model_name': model_name,
        'param_count': param_count,
        'best_dev_acc': early_stopping.best_acc,
        'best_test_acc': final_test_acc,
        'best_epoch': early_stopping.best_epoch,
        'avg_epoch_time': avg_epoch_time,
        'total_train_time': total_train_time,
        'is_cnn_style': is_cnn_model,
        'epoch_records': epoch_records,
        'early_stopped': early_stopping.early_stop
    }

def main():
    print("="*80)
    print("改进版模型对比实验 (解决过拟合问题)")
    print("="*80)
    print("\n改进措施:")
    print("  1. 早停策略 (Early Stopping) - patience=5")
    print("  2. 增大Dropout比例 - dropout=0.7, dropout_embed=0.4")
    print("  3. L2正则化 - weight_decay=1e-4")
    print("  4. 学习率调度 - ReduceLROnPlateau")
    print("  5. 梯度裁剪 - gradient_clip=5.0")
    print("  6. 减少模型复杂度 - kernel_num=30, lstm_hidden_dim=64")
    print("  7. 增加训练轮数 - epochs=30 (配合早停)")
    
    args = Args()
    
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
    print("改进版对比结果汇总")
    print("="*100)
    
    print(f"\n{'模型名称':<25} {'参数数量':<10} {'最佳Dev准确率':<15} {'最终Test准确率':<15} {'最佳轮次':<10} {'平均每轮时间':<12}")
    print("-"*95)
    
    for r in results:
        print(f"{r['model_name']:<25} {r['param_count']:<10,} {r['best_dev_acc']:<15.2f}% {r['best_test_acc']:<15.2f}% {r['best_epoch']:<10} {r['avg_epoch_time']:<12.2f}s")
    
    print("\n" + "="*100)
    print("详细训练过程记录")
    print("="*100)
    
    for r in results:
        print(f"\n[{r['model_name']}] 训练过程 {'(早停)' if r.get('early_stopped', False) else ''}:")
        print(f"{'Epoch':<6} {'Train Loss':<12} {'Train Acc':<12} {'Dev Loss':<12} {'Dev Acc':<12} {'Test Acc':<12} {'LR':<12} {'Time':<10}")
        print("-"*95)
        for record in r['epoch_records']:
            marker = "*" if record['epoch'] == r['best_epoch'] else " "
            print(f"{record['epoch']:<6}{marker} {record['train_loss']:<12.4f} {record['train_acc']:<12.2f}% {record['dev_loss']:<12.4f} {record['dev_acc']:<12.2f}% {record['test_acc']:<12.2f}% {record['lr']:<12.2e} {record['time']:<10.2f}s")
    
    print("\n" + "="*100)
    print("分析总结 (改进版)")
    print("="*100)
    
    base_models = [r for r in results if r['model_name'] in ['CNN', 'LSTM', 'BiLSTM']]
    parallel_models = [r for r in results if r['model_name'] in ['CNN_LSTM', 'CNN_BiLSTM']]
    serial_models = [r for r in results if 'Serial' in r['model_name']]
    
    print("\n1. 基础模型对比 (改进版):")
    for r in base_models:
        print(f"   {r['model_name']:8} -> Test Acc: {r['best_test_acc']:.2f}%, Params: {r['param_count']:,}, Best Epoch: {r['best_epoch']}")
    
    print("\n2. 并联模型 vs 基础模型 (改进版):")
    for pm in parallel_models:
        print(f"\n   {pm['model_name']} (并联) -> Test Acc: {pm['best_test_acc']:.2f}%, Params: {pm['param_count']:,}")
        print("   对比分析:")
        for r in base_models:
            diff = pm['best_test_acc'] - r['best_test_acc']
            param_ratio = pm['param_count'] / r['param_count'] if r['param_count'] > 0 else 0
            print(f"   - 相比 {r['model_name']:5}: 准确率 {'+' if diff >= 0 else ''}{diff:.2f}%, 参数 {'+' if param_ratio-1 >= 0 else ''}{(param_ratio-1)*100:.1f}%")
    
    print("\n3. 串联模型对比 (改进版):")
    for r in serial_models:
        print(f"   {r['model_name']:25} -> Test Acc: {r['best_test_acc']:.2f}%, Params: {r['param_count']:,}, Best Epoch: {r['best_epoch']}")
    
    print("\n4. 运行时间对比:")
    for r in results:
        print(f"   {r['model_name']:25} -> 平均每轮: {r['avg_epoch_time']:.2f}s, 总时间: {r['total_train_time']:.2f}s")
    
    print("\n5. 过拟合改进效果分析:")
    print("   改进措施效果:")
    print("   - 早停策略: 防止模型继续训练过拟合")
    print("   - 增大Dropout: 随机失活神经元，减少过拟合")
    print("   - L2正则化: 限制权重过大")
    print("   - 学习率调度: 动态调整学习率")
    print("   - 梯度裁剪: 防止梯度爆炸")
    print("   - 减少模型复杂度: 降低参数量")
    
    return results

if __name__ == "__main__":
    results = main()
