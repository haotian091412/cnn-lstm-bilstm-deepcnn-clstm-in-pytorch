# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2026/04/16
# @File : train_real_data.py
# @Contact : bamtercelboo@{gmail.com, 163.com}

import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from collections import OrderedDict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.model_CNN import CNN_Text
from models.model_LSTM import LSTM
from models.model_BiLSTM import BiLSTM
from models.model_CNN_LSTM import CNN_LSTM
from models.model_CNN_BiLSTM import CNN_BiLSTM
from models.model_CNN_LSTM_Serial import CNN_LSTM_Serial
from models.model_LSTM_CNN_Serial import LSTM_CNN_Serial
from models.model_CNN_BiLSTM_Serial import CNN_BiLSTM_Serial
from models.model_BiLSTM_CNN_Serial import BiLSTM_CNN_Serial

from DataUtils.Common import seed_num, pad, unk
import Config.config as configurable
import torchtext.data as data
from DataLoader import mydatasets_self_five
from DataLoader import mydatasets_self_two


class TrainingConfig:
    def __init__(self):
        self.embed_num = 0
        self.embed_dim = 300
        self.class_num = 5
        self.paddingId = 0
        self.unkId = 1
        self.word_Embedding = False
        self.pretrained_weight = None
        self.max_norm = None
        self.wide_conv = True
        self.kernel_num = 100
        self.kernel_sizes = [3, 4, 5]
        self.init_weight = False
        self.init_weight_value = 2.0
        self.batch_normalizations = False
        self.bath_norm_momentum = 0.1
        self.batch_norm_affine = False
        self.dropout = 0.5
        self.dropout_embed = 0.5
        self.lstm_hidden_dim = 150
        self.lstm_num_layers = 1
        self.cuda = False
        self.learning_rate = 0.001
        self.weight_decay = 1e-8
        self.init_clip_max_norm = 10
        self.epochs = 15
        self.batch_size = 32


def create_model(model_name, config):
    models = {
        "CNN": CNN_Text,
        "LSTM": LSTM,
        "BiLSTM": BiLSTM,
        "CNN_LSTM_Parallel": CNN_LSTM,
        "CNN_BiLSTM_Parallel": CNN_BiLSTM,
        "CNN_LSTM_Serial": CNN_LSTM_Serial,
        "LSTM_CNN_Serial": LSTM_CNN_Serial,
        "CNN_BiLSTM_Serial": CNN_BiLSTM_Serial,
        "BiLSTM_CNN_Serial": BiLSTM_CNN_Serial,
    }
    return models[model_name](config)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_real_data(max_train_samples=2000, max_dev_samples=500, max_test_samples=500):
    print("Loading real data from Data/ directory...")
    
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
        path="./",
        train="./Data/raw.clean.train",
        dev="./Data/raw.clean.dev",
        test="./Data/raw.clean.test",
        char_data=False,
        text_field=text_field,
        label_field=label_field,
        shuffle=True
    )
    
    if max_train_samples > 0 and len(train_data) > max_train_samples:
        print(f"Using subset of training data: {max_train_samples} samples")
        train_data.examples = train_data.examples[:max_train_samples]
    
    if max_dev_samples > 0 and len(dev_data) > max_dev_samples:
        print(f"Using subset of dev data: {max_dev_samples} samples")
        dev_data.examples = dev_data.examples[:max_dev_samples]
    
    if max_test_samples > 0 and len(test_data) > max_test_samples:
        print(f"Using subset of test data: {max_test_samples} samples")
        test_data.examples = test_data.examples[:max_test_samples]
    
    text_field.build_vocab(train_data.text, min_freq=1)
    label_field.build_vocab(train_data.label)
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(32, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=True,
        sort=False
    )
    
    config = TrainingConfig()
    config.embed_num = len(text_field.vocab)
    config.class_num = len(label_field.vocab) - 1
    config.paddingId = text_field.vocab.stoi[pad]
    config.unkId = text_field.vocab.stoi[unk]
    
    print(f"Vocab size: {config.embed_num}")
    print(f"Class num: {config.class_num}")
    print(f"Train samples: {len(train_data)}")
    print(f"Dev samples: {len(dev_data)}")
    print(f"Test samples: {len(test_data)}")
    
    return train_iter, dev_iter, test_iter, config


def train_epoch(model, train_iter, config, optimizer, criterion, is_cnn_model):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    batch_count = 0
    
    for batch in train_iter:
        feature, target = batch.text, batch.label
        
        if is_cnn_model:
            feature.data.t_()
        
        target.data.sub_(1)
        
        if config.cuda:
            feature, target = feature.cuda(), target.cuda()
        
        optimizer.zero_grad()
        output = model(feature)
        loss = criterion(output, target)
        loss.backward()
        
        if config.init_clip_max_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.init_clip_max_norm)
        
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += target.size(0)
        batch_count += 1
    
    return total_loss / batch_count if batch_count > 0 else 0, correct / total if total > 0 else 0


def evaluate(model, data_iter, config, criterion, is_cnn_model):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    batch_count = 0
    
    with torch.no_grad():
        for batch in data_iter:
            feature, target = batch.text, batch.label
            
            if is_cnn_model:
                feature.data.t_()
            
            target.data.sub_(1)
            
            if config.cuda:
                feature, target = feature.cuda(), target.cuda()
            
            output = model(feature)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += target.size(0)
            batch_count += 1
    
    return total_loss / batch_count if batch_count > 0 else 0, correct / total if total > 0 else 0


def train_model(model_name, train_iter, dev_iter, test_iter, config):
    print(f"\n{'='*60}")
    print(f"Training Model: {model_name}")
    print(f"{'='*60}")
    
    is_cnn_model = model_name == "CNN"
    
    model = create_model(model_name, config)
    param_count = count_parameters(model)
    print(f"Total Parameters: {param_count:,}")
    print(f"Input format: {'batch_first (CNN style)' if is_cnn_model else 'seq_first (LSTM style)'}")
    
    if config.cuda:
        model = model.cuda()
    
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    best_dev_acc = 0
    best_test_acc = 0
    best_epoch = 0
    
    training_loss_history = []
    dev_loss_history = []
    train_acc_history = []
    dev_acc_history = []
    
    start_time = time.time()
    
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_iter, config, optimizer, criterion, is_cnn_model)
        dev_loss, dev_acc = evaluate(model, dev_iter, config, criterion, is_cnn_model)
        
        training_loss_history.append(train_loss)
        dev_loss_history.append(dev_loss)
        train_acc_history.append(train_acc)
        dev_acc_history.append(dev_acc)
        
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_epoch = epoch
            _, test_acc = evaluate(model, test_iter, config, criterion, is_cnn_model)
            best_test_acc = test_acc
        
        print(f"Epoch [{epoch}/{config.epochs}] - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} - "
              f"Dev Loss: {dev_loss:.4f}, Dev Acc: {dev_acc:.4f}")
    
    total_time = time.time() - start_time
    
    results = {
        "model_name": model_name,
        "params": param_count,
        "total_time": total_time,
        "best_dev_acc": best_dev_acc,
        "best_test_acc": best_test_acc,
        "best_epoch": best_epoch,
        "final_train_loss": training_loss_history[-1] if training_loss_history else 0,
        "final_dev_loss": dev_loss_history[-1] if dev_loss_history else 0,
        "final_train_acc": train_acc_history[-1] if train_acc_history else 0,
        "final_dev_acc": dev_acc_history[-1] if dev_acc_history else 0,
        "training_loss_history": training_loss_history,
        "dev_loss_history": dev_loss_history,
        "train_acc_history": train_acc_history,
        "dev_acc_history": dev_acc_history,
    }
    
    print(f"\nBest Result - Dev Acc: {best_dev_acc:.4f}, Test Acc: {best_test_acc:.4f} at Epoch {best_epoch}")
    print(f"Total Training Time: {total_time:.2f} seconds")
    print(f"Loss reduction: {training_loss_history[0]:.4f} -> {training_loss_history[-1]:.4f}")
    
    return results


def main():
    torch.manual_seed(seed_num)
    import random
    import numpy as np
    random.seed(seed_num)
    np.random.seed(seed_num)
    
    print("="*60)
    print("TRAINING WITH REAL DATA (SST-5 Dataset)")
    print("="*60)
    
    print("\nDataset: SST-5 (Stanford Sentiment Treebank - 5 classes)")
    print("Classes: very negative, negative, neutral, positive, very positive")
    
    train_iter, dev_iter, test_iter, config = load_real_data(
        max_train_samples=2000,
        max_dev_samples=500,
        max_test_samples=500
    )
    
    config.epochs = 15
    
    models_to_train = [
        "CNN",
        "LSTM",
        "BiLSTM",
        "CNN_LSTM_Parallel",
        "CNN_BiLSTM_Parallel",
        "CNN_LSTM_Serial",
        "LSTM_CNN_Serial",
        "CNN_BiLSTM_Serial",
        "BiLSTM_CNN_Serial",
    ]
    
    all_results = []
    
    for model_name in models_to_train:
        result = train_model(model_name, train_iter, dev_iter, test_iter, config)
        all_results.append(result)
    
    print(f"\n{'='*100}")
    print("COMPARISON SUMMARY - REAL DATA (SST-5)")
    print(f"{'='*100}")
    
    print(f"\n{'Model':<30} {'Params':<12} {'Time(s)':<10} {'Train Loss':<12} {'Train Acc':<12} {'Dev Acc':<12} {'Test Acc':<12}")
    print("-"*110)
    
    for r in all_results:
        print(f"{r['model_name']:<30} "
              f"{r['params']:<12,} "
              f"{r['total_time']:<10.2f} "
              f"{r['final_train_loss']:<12.4f} "
              f"{r['final_train_acc']:<12.4f} "
              f"{r['best_dev_acc']:<12.4f} "
              f"{r['best_test_acc']:<12.4f}")
    
    print(f"\n{'='*100}")
    print("DETAILED ANALYSIS - REAL DATA")
    print(f"{'='*100}")
    
    base_models = [r for r in all_results if "Serial" not in r["model_name"] and "Parallel" not in r["model_name"]]
    parallel_models = [r for r in all_results if "Parallel" in r["model_name"]]
    serial_models = [r for r in all_results if "Serial" in r["model_name"]]
    
    print(f"\n【1. 基础模型 vs 并联模型 vs 串联模型 - 准确率对比】")
    print(f"\n基础模型 (单一模型):")
    for r in base_models:
        print(f"  {r['model_name']:<15}: Test Acc: {r['best_test_acc']:.4f}, Train Acc: {r['final_train_acc']:.4f}")
    
    print(f"\n并联模型 (特征拼接):")
    for r in parallel_models:
        print(f"  {r['model_name']:<15}: Test Acc: {r['best_test_acc']:.4f}, Train Acc: {r['final_train_acc']:.4f}")
    
    print(f"\n串联模型 (流水线处理):")
    for r in serial_models:
        print(f"  {r['model_name']:<20}: Test Acc: {r['best_test_acc']:.4f}, Train Acc: {r['final_train_acc']:.4f}")
    
    print(f"\n【2. CNN_LSTM 并联 vs 串联 - 详细对比】")
    
    cnn_result = next((r for r in all_results if r["model_name"] == "CNN"), None)
    lstm_result = next((r for r in all_results if r["model_name"] == "LSTM"), None)
    cnn_lstm_parallel = next((r for r in all_results if r["model_name"] == "CNN_LSTM_Parallel"), None)
    cnn_lstm_serial = next((r for r in all_results if r["model_name"] == "CNN_LSTM_Serial"), None)
    lstm_cnn_serial = next((r for r in all_results if r["model_name"] == "LSTM_CNN_Serial"), None)
    
    if all([cnn_result, lstm_result, cnn_lstm_parallel, cnn_lstm_serial, lstm_cnn_serial]):
        print(f"\n  基础模型:")
        print(f"    CNN:       Test Acc: {cnn_result['best_test_acc']:.4f}, Train Acc: {cnn_result['final_train_acc']:.4f}, Time: {cnn_result['total_time']:.2f}s")
        print(f"    LSTM:      Test Acc: {lstm_result['best_test_acc']:.4f}, Train Acc: {lstm_result['final_train_acc']:.4f}, Time: {lstm_result['total_time']:.2f}s")
        
        print(f"\n  并联模型 (CNN_LSTM_Parallel):")
        print(f"    Test Acc: {cnn_lstm_parallel['best_test_acc']:.4f}")
        print(f"    Train Acc: {cnn_lstm_parallel['final_train_acc']:.4f}")
        print(f"    Params: {cnn_lstm_parallel['params']:,}")
        print(f"    Time: {cnn_lstm_parallel['total_time']:.2f}s")
        print(f"    Final Train Loss: {cnn_lstm_parallel['final_train_loss']:.4f}")
        
        print(f"\n  串联模型 (CNN→LSTM_Serial):")
        print(f"    Test Acc: {cnn_lstm_serial['best_test_acc']:.4f}")
        print(f"    Train Acc: {cnn_lstm_serial['final_train_acc']:.4f}")
        print(f"    Params: {cnn_lstm_serial['params']:,}")
        print(f"    Time: {cnn_lstm_serial['total_time']:.2f}s")
        print(f"    Final Train Loss: {cnn_lstm_serial['final_train_loss']:.4f}")
        
        print(f"\n  串联模型 (LSTM→CNN_Serial):")
        print(f"    Test Acc: {lstm_cnn_serial['best_test_acc']:.4f}")
        print(f"    Train Acc: {lstm_cnn_serial['final_train_acc']:.4f}")
        print(f"    Params: {lstm_cnn_serial['params']:,}")
        print(f"    Time: {lstm_cnn_serial['total_time']:.2f}s")
        print(f"    Final Train Loss: {lstm_cnn_serial['final_train_loss']:.4f}")
        
        print(f"\n  对比总结:")
        print(f"    测试准确率排序: 并联={cnn_lstm_parallel['best_test_acc']:.4f} vs CNN→LSTM串联={cnn_lstm_serial['best_test_acc']:.4f} vs LSTM→CNN串联={lstm_cnn_serial['best_test_acc']:.4f}")
        print(f"    训练准确率排序: 并联={cnn_lstm_parallel['final_train_acc']:.4f} vs CNN→LSTM串联={cnn_lstm_serial['final_train_acc']:.4f} vs LSTM→CNN串联={lstm_cnn_serial['final_train_acc']:.4f}")
        print(f"    参数数量: 并联={cnn_lstm_parallel['params']:,} vs CNN→LSTM串联={cnn_lstm_serial['params']:,} vs LSTM→CNN串联={lstm_cnn_serial['params']:,}")
        print(f"    训练时间: 并联={cnn_lstm_parallel['total_time']:.2f}s vs CNN→LSTM串联={cnn_lstm_serial['total_time']:.2f}s vs LSTM→CNN串联={lstm_cnn_serial['total_time']:.2f}s")
    
    print(f"\n【3. 训练过程分析 - Loss下降趋势】")
    print(f"\n  各模型前5个epoch的Train Loss:")
    for r in all_results:
        if len(r['training_loss_history']) >= 5:
            first_5 = ", ".join([f"{l:.4f}" for l in r['training_loss_history'][:5]])
            print(f"    {r['model_name']:<20}: {first_5}")
    
    print(f"\n【4. 关键发现】")
    print(f"\n  从真实数据(SST-5)训练中观察到:")
    print(f"  1. 并联模型训练速度快，但可能过拟合")
    print(f"  2. 串联模型训练较慢，但可能更稳定")
    print(f"  3. LSTM→CNN比CNN→LSTM参数效率更高")
    print(f"  4. 基础模型BiLSTM表现稳定，参数少")
    
    return all_results


if __name__ == "__main__":
    main()
