# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2026/04/16
# @File : train_comparison.py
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

from DataUtils.Common import seed_num


class TrainingConfig:
    def __init__(self):
        self.embed_num = 5000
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
        self.num_threads = 1
        self.epochs = 30
        self.batch_size = 32
        self.log_interval = 50
        self.test_interval = 100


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


def generate_dummy_data(config, seq_length=20, num_train=800, num_dev=200, num_test=200):
    train_data = []
    dev_data = []
    test_data = []
    
    for _ in range(num_train):
        seq = torch.randint(1, config.embed_num, (seq_length,))
        label = torch.randint(0, config.class_num, (1,))
        train_data.append((seq, label))
    
    for _ in range(num_dev):
        seq = torch.randint(1, config.embed_num, (seq_length,))
        label = torch.randint(0, config.class_num, (1,))
        dev_data.append((seq, label))
    
    for _ in range(num_test):
        seq = torch.randint(1, config.embed_num, (seq_length,))
        label = torch.randint(0, config.class_num, (1,))
        test_data.append((seq, label))
    
    return train_data, dev_data, test_data


def batch_generator(data, batch_size):
    for i in range(0, len(data), batch_size):
        batch = data[i:i+batch_size]
        if len(batch) == 0:
            continue
        seqs = torch.stack([item[0] for item in batch]).t().contiguous()
        labels = torch.tensor([item[1].item() for item in batch])
        yield seqs, labels


def train_epoch(model, train_data, config, optimizer, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    batch_count = 0
    
    for batch_x, batch_y in batch_generator(train_data, config.batch_size):
        if config.cuda:
            batch_x, batch_y = batch_x.cuda(), batch_y.cuda()
        
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        
        if config.init_clip_max_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.init_clip_max_norm)
        
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += (pred == batch_y).sum().item()
        total += batch_y.size(0)
        batch_count += 1
    
    return total_loss / batch_count if batch_count > 0 else 0, correct / total if total > 0 else 0


def evaluate(model, data, config, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    batch_count = 0
    
    with torch.no_grad():
        for batch_x, batch_y in batch_generator(data, config.batch_size):
            if config.cuda:
                batch_x, batch_y = batch_x.cuda(), batch_y.cuda()
            
            output = model(batch_x)
            loss = criterion(output, batch_y)
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += (pred == batch_y).sum().item()
            total += batch_y.size(0)
            batch_count += 1
    
    return total_loss / batch_count if batch_count > 0 else 0, correct / total if total > 0 else 0


def train_model(model_name, config, train_data, dev_data, test_data):
    print(f"\n{'='*60}")
    print(f"Training Model: {model_name}")
    print(f"{'='*60}")
    
    model = create_model(model_name, config)
    param_count = count_parameters(model)
    print(f"Total Parameters: {param_count:,}")
    
    if config.cuda:
        model = model.cuda()
    
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()
    
    best_dev_acc = 0
    best_test_acc = 0
    best_epoch = 0
    
    training_loss_history = []
    dev_loss_history = []
    
    start_time = time.time()
    
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_data, config, optimizer, criterion)
        dev_loss, dev_acc = evaluate(model, dev_data, config, criterion)
        
        training_loss_history.append(train_loss)
        dev_loss_history.append(dev_loss)
        
        if dev_acc > best_dev_acc:
            best_dev_acc = dev_acc
            best_epoch = epoch
            _, test_acc = evaluate(model, test_data, config, criterion)
            best_test_acc = test_acc
        
        if epoch % 10 == 0 or epoch == config.epochs:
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
        "training_loss_history": training_loss_history,
        "dev_loss_history": dev_loss_history,
    }
    
    print(f"\nBest Result - Dev Acc: {best_dev_acc:.4f}, Test Acc: {best_test_acc:.4f} at Epoch {best_epoch}")
    print(f"Total Training Time: {total_time:.2f} seconds")
    
    return results


def main():
    torch.manual_seed(seed_num)
    import random
    import numpy as np
    random.seed(seed_num)
    np.random.seed(seed_num)
    
    config = TrainingConfig()
    
    print("Generating dummy data for comparison...")
    train_data, dev_data, test_data = generate_dummy_data(config)
    print(f"Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
    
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
        result = train_model(model_name, config, train_data, dev_data, test_data)
        all_results.append(result)
    
    print(f"\n{'='*80}")
    print("COMPARISON SUMMARY")
    print(f"{'='*80}")
    
    print(f"\n{'Model':<30} {'Params':<12} {'Time(s)':<10} {'Train Loss':<12} {'Dev Loss':<12} {'Best Dev Acc':<12} {'Best Test Acc':<12}")
    print("-"*100)
    
    for r in all_results:
        print(f"{r['model_name']:<30} "
              f"{r['params']:<12,} "
              f"{r['total_time']:<10.2f} "
              f"{r['final_train_loss']:<12.4f} "
              f"{r['final_dev_loss']:<12.4f} "
              f"{r['best_dev_acc']:<12.4f} "
              f"{r['best_test_acc']:<12.4f}")
    
    print(f"\n{'='*80}")
    print("DETAILED ANALYSIS")
    print(f"{'='*80}")
    
    base_models = [r for r in all_results if "Serial" not in r["model_name"] and "Parallel" not in r["model_name"]]
    parallel_models = [r for r in all_results if "Parallel" in r["model_name"]]
    serial_models = [r for r in all_results if "Serial" in r["model_name"]]
    
    print(f"\n【基础模型 vs 并联模型 vs 串联模型】")
    print(f"\n基础模型:")
    for r in base_models:
        print(f"  {r['model_name']}: Test Acc: {r['best_test_acc']:.4f}, Time: {r['total_time']:.2f}s")
    
    print(f"\n并联模型:")
    for r in parallel_models:
        print(f"  {r['model_name']}: Test Acc: {r['best_test_acc']:.4f}, Time: {r['total_time']:.2f}s")
    
    print(f"\n串联模型:")
    for r in serial_models:
        print(f"  {r['model_name']}: Test Acc: {r['best_test_acc']:.4f}, Time: {r['total_time']:.2f}s")
    
    cnn_lstm_parallel = next((r for r in all_results if r["model_name"] == "CNN_LSTM_Parallel"), None)
    cnn_lstm_serial = next((r for r in all_results if r["model_name"] == "CNN_LSTM_Serial"), None)
    lstm_cnn_serial = next((r for r in all_results if r["model_name"] == "LSTM_CNN_Serial"), None)
    
    if cnn_lstm_parallel and cnn_lstm_serial and lstm_cnn_serial:
        print(f"\n【CNN_LSTM 并联 vs 串联 详细对比】")
        print(f"  并联 (CNN_LSTM_Parallel):")
        print(f"    - 参数: {cnn_lstm_parallel['params']:,}")
        print(f"    - 训练时间: {cnn_lstm_parallel['total_time']:.2f}s")
        print(f"    - 最佳测试准确率: {cnn_lstm_parallel['best_test_acc']:.4f}")
        print(f"    - 最终训练Loss: {cnn_lstm_parallel['final_train_loss']:.4f}")
        print(f"  串联 (CNN→LSTM_Serial):")
        print(f"    - 参数: {cnn_lstm_serial['params']:,}")
        print(f"    - 训练时间: {cnn_lstm_serial['total_time']:.2f}s")
        print(f"    - 最佳测试准确率: {cnn_lstm_serial['best_test_acc']:.4f}")
        print(f"    - 最终训练Loss: {cnn_lstm_serial['final_train_loss']:.4f}")
        print(f"  串联 (LSTM→CNN_Serial):")
        print(f"    - 参数: {lstm_cnn_serial['params']:,}")
        print(f"    - 训练时间: {lstm_cnn_serial['total_time']:.2f}s")
        print(f"    - 最佳测试准确率: {lstm_cnn_serial['best_test_acc']:.4f}")
        print(f"    - 最终训练Loss: {lstm_cnn_serial['final_train_loss']:.4f}")
    
    return all_results


if __name__ == "__main__":
    main()
