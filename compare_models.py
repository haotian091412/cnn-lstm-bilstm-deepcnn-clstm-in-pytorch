# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : compare_models.py
# @Last Modify Time : 2018/07/19 22:35
# @Contact : bamtercelboo@{gmail.com, 163.com}

import os
import sys
import time
import torch
import torch.nn as nn
import numpy as np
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


class Config:
    def __init__(self):
        self.embed_num = 10000
        self.embed_dim = 300
        self.class_num = 2
        self.paddingId = 0
        self.unkId = 1
        self.word_Embedding = False
        self.pretrained_weight = None
        self.max_norm = None
        self.wide_conv = True
        self.kernel_num = 300
        self.kernel_sizes = [3, 4, 5]
        self.init_weight = True
        self.init_weight_value = 2.0
        self.batch_normalizations = False
        self.bath_norm_momentum = 0.1
        self.batch_norm_affine = False
        self.dropout = 0.5
        self.dropout_embed = 0.5
        self.lstm_hidden_dim = 300
        self.lstm_num_layers = 1
        self.cuda = False


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def measure_forward_time(model, input_tensor, iterations=100):
    model.eval()
    with torch.no_grad():
        start = time.time()
        for _ in range(iterations):
            _ = model(input_tensor)
        end = time.time()
    return (end - start) / iterations * 1000


def measure_backward_time(model, input_tensor, target_tensor, iterations=100):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    start = time.time()
    for _ in range(iterations):
        optimizer.zero_grad()
        output = model(input_tensor)
        loss = criterion(output, target_tensor)
        loss.backward()
        optimizer.step()
    end = time.time()
    return (end - start) / iterations * 1000


def analyze_model_structure(model, model_name):
    print(f"\n{'='*60}")
    print(f"Model: {model_name}")
    print(f"{'='*60}")
    
    param_count = count_parameters(model)
    print(f"Total trainable parameters: {param_count:,}")
    
    print(f"\nModel Structure:")
    for name, module in model.named_children():
        if list(module.parameters()):
            module_params = sum(p.numel() for p in module.parameters())
            print(f"  {name}: {module_params:,} parameters ({type(module).__name__})")
    
    return param_count


def compare_models():
    config = Config()
    
    batch_size = 16
    seq_length = 50
    
    input_tensor_seq_first = torch.randint(0, config.embed_num, (seq_length, batch_size))
    input_tensor_batch_first = torch.randint(0, config.embed_num, (batch_size, seq_length))
    target_tensor = torch.randint(0, config.class_num, (batch_size,))
    
    models = OrderedDict([
        ("CNN (基础模型)", (CNN_Text(config), input_tensor_batch_first)),
        ("LSTM (基础模型)", (LSTM(config), input_tensor_seq_first)),
        ("BiLSTM (基础模型)", (BiLSTM(config), input_tensor_seq_first)),
        ("CNN_LSTM (并联)", (CNN_LSTM(config), input_tensor_seq_first)),
        ("CNN_BiLSTM (并联)", (CNN_BiLSTM(config), input_tensor_seq_first)),
        ("CNN_LSTM_Serial (串联: CNN→LSTM)", (CNN_LSTM_Serial(config), input_tensor_seq_first)),
        ("LSTM_CNN_Serial (串联: LSTM→CNN)", (LSTM_CNN_Serial(config), input_tensor_seq_first)),
        ("CNN_BiLSTM_Serial (串联: CNN→BiLSTM)", (CNN_BiLSTM_Serial(config), input_tensor_seq_first)),
        ("BiLSTM_CNN_Serial (串联: BiLSTM→CNN)", (BiLSTM_CNN_Serial(config), input_tensor_seq_first)),
    ])
    
    results = []
    
    print("\n" + "="*80)
    print("模型对比分析")
    print("="*80)
    
    for name, (model, input_tensor) in models.items():
        print(f"\n\n分析模型: {name}")
        print("-"*40)
        
        param_count = analyze_model_structure(model, name)
        
        forward_time = measure_forward_time(model, input_tensor, iterations=50)
        backward_time = measure_backward_time(model, input_tensor, target_tensor, iterations=50)
        
        results.append({
            'name': name,
            'params': param_count,
            'forward_ms': forward_time,
            'backward_ms': backward_time,
            'total_ms': forward_time + backward_time
        })
        
        print(f"\n性能指标:")
        print(f"  前向传播时间: {forward_time:.4f} ms/batch")
        print(f"  反向传播时间: {backward_time:.4f} ms/batch")
        print(f"  单次迭代总时间: {forward_time + backward_time:.4f} ms/batch")
    
    print("\n" + "="*80)
    print("汇总对比表")
    print("="*80)
    
    print(f"\n{'模型名称':<45} {'参数数量':<15} {'前向(ms)':<12} {'反向(ms)':<12} {'总时间(ms)':<12}")
    print("-"*95)
    
    for r in results:
        print(f"{r['name']:<45} {r['params']:<15,} {r['forward_ms']:<12.4f} {r['backward_ms']:<12.4f} {r['total_ms']:<12.4f}")
    
    print("\n" + "="*80)
    print("串联 vs 并联 对比分析")
    print("="*80)
    
    base_cnn = next(r for r in results if "CNN (基础模型)" in r['name'])
    base_lstm = next(r for r in results if "LSTM (基础模型)" in r['name'])
    base_bilstm = next(r for r in results if "BiLSTM (基础模型)" in r['name'])
    parallel_cnn_lstm = next(r for r in results if "CNN_LSTM (并联)" in r['name'])
    parallel_cnn_bilstm = next(r for r in results if "CNN_BiLSTM (并联)" in r['name'])
    serial_cnn_lstm = next(r for r in results if "CNN_LSTM_Serial" in r['name'])
    serial_lstm_cnn = next(r for r in results if "LSTM_CNN_Serial" in r['name'])
    serial_cnn_bilstm = next(r for r in results if "CNN_BiLSTM_Serial" in r['name'])
    serial_bilstm_cnn = next(r for r in results if "BiLSTM_CNN_Serial" in r['name'])
    
    print(f"\n【输入输出结构对比】")
    print(f"\n并联模型 (CNN_LSTM):")
    print(f"  - 输入: 词嵌入序列 (batch_size, seq_length, embed_dim)")
    print(f"  - 处理方式: CNN和LSTM并行处理同一输入")
    print(f"  - CNN分支: 提取局部n-gram特征")
    print(f"  - LSTM分支: 提取时序依赖特征")
    print(f"  - 输出融合: 特征拼接 (concat) → 全连接层")
    print(f"  - 特点: 两个模型独立提取特征，信息互补")
    
    print(f"\n串联模型 (CNN→LSTM):")
    print(f"  - 输入: 词嵌入序列 (batch_size, seq_length, embed_dim)")
    print(f"  - 处理方式: 流水线处理，CNN输出作为LSTM输入")
    print(f"  - CNN阶段: 提取局部特征序列")
    print(f"  - LSTM阶段: 对CNN特征序列进行时序建模")
    print(f"  - 输出融合: LSTM输出 → 全连接层")
    print(f"  - 特点: 特征经过多层次抽象，可能捕捉更复杂的模式")
    
    print(f"\n串联模型 (LSTM→CNN):")
    print(f"  - 输入: 词嵌入序列 (batch_size, seq_length, embed_dim)")
    print(f"  - 处理方式: 流水线处理，LSTM输出作为CNN输入")
    print(f"  - LSTM阶段: 先进行时序建模")
    print(f"  - CNN阶段: 对LSTM特征序列进行局部特征提取")
    print(f"  - 输出融合: CNN输出 → 全连接层")
    print(f"  - 特点: 先捕捉时序依赖，再提取局部模式")
    
    print(f"\n【参数数量对比】")
    print(f"  CNN基础模型: {base_cnn['params']:,}")
    print(f"  LSTM基础模型: {base_lstm['params']:,}")
    print(f"  BiLSTM基础模型: {base_bilstm['params']:,}")
    print(f"\n  CNN_LSTM并联: {parallel_cnn_lstm['params']:,}")
    print(f"  CNN_BiLSTM并联: {parallel_cnn_bilstm['params']:,}")
    print(f"\n  CNN→LSTM串联: {serial_cnn_lstm['params']:,}")
    print(f"  LSTM→CNN串联: {serial_lstm_cnn['params']:,}")
    print(f"  CNN→BiLSTM串联: {serial_cnn_bilstm['params']:,}")
    print(f"  BiLSTM→CNN串联: {serial_bilstm_cnn['params']:,}")
    
    print(f"\n【运行时间对比】")
    print(f"  CNN基础模型: 前向 {base_cnn['forward_ms']:.4f}ms, 反向 {base_cnn['backward_ms']:.4f}ms")
    print(f"  LSTM基础模型: 前向 {base_lstm['forward_ms']:.4f}ms, 反向 {base_lstm['backward_ms']:.4f}ms")
    print(f"\n  CNN_LSTM并联: 前向 {parallel_cnn_lstm['forward_ms']:.4f}ms, 反向 {parallel_cnn_lstm['backward_ms']:.4f}ms")
    print(f"  CNN→LSTM串联: 前向 {serial_cnn_lstm['forward_ms']:.4f}ms, 反向 {serial_cnn_lstm['backward_ms']:.4f}ms")
    print(f"  LSTM→CNN串联: 前向 {serial_lstm_cnn['forward_ms']:.4f}ms, 反向 {serial_lstm_cnn['backward_ms']:.4f}ms")
    
    print(f"\n【理论分析】")
    print(f"  1. 并联模型 vs 串联模型:")
    print(f"     - 并联: 两个模型独立工作，参数和计算量大致是两者之和")
    print(f"     - 串联: 流水线处理，前一个模型的输出是后一个模型的输入")
    print(f"  2. 信息流动:")
    print(f"     - 并联: 原始输入分别进入两个模型，信息在最后融合")
    print(f"     - 串联: 信息经过层层处理，每一步都可能丢失或变换信息")
    print(f"  3. 梯度传播:")
    print(f"     - 并联: 梯度分别传播到两个模型，互不干扰")
    print(f"     - 串联: 梯度需要穿过整个链条，可能存在梯度消失问题")
    
    return results


if __name__ == "__main__":
    compare_models()
