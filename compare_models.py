# coding=utf-8
# @Author : Model Comparison Script
# @File : compare_models.py
# @Contact : Compare BiLSTM, Transformer, CNN+Transformer on same data split

import os
import sys
import torch
import torch.autograd as autograd
import torch.nn.functional as F
import torch.nn.utils as utils
import torch.optim.lr_scheduler as lr_scheduler
import shutil
import random
import numpy as np
import datetime
import argparse
import torchtext.data as data
from configparser import ConfigParser
from collections import OrderedDict
import tqdm
import json

from DataUtils.Common import seed_num, pad, unk
from DataLoader import mydatasets_self_two
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
from models.model_BiLSTM import BiLSTM
from models.model_Transformer import TransformerEncoder
from models.model_CNN_Transformer import CNN_Transformer

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)


class Config:
    def __init__(self):
        self.word_Embedding = True
        self.word_Embedding_Path = "./word2vec/glove.sentiment.conj.pretrained.txt"
        self.datafile_path = "./Data/"
        self.name_trainfile = "raw.clean.train"
        self.name_devfile = "raw.clean.dev"
        self.name_testfile = "raw.clean.test"
        self.min_freq = 1
        self.char_data = False
        self.shuffle = True
        self.epochs_shuffle = True
        self.TWO_CLASS_TASK = True
        
        self.embed_dim = 300
        self.lstm_hidden_dim = 300
        self.lstm_num_layers = 1
        self.dropout = 0.3
        self.dropout_embed = 0.3
        self.kernel_num = 300
        self.kernel_sizes = [3, 4, 5]
        self.transformer_nhead = 6
        self.transformer_num_layers = 2
        self.transformer_dim_feedforward = 512
        
        self.cuda = torch.cuda.is_available()
        self.epochs = 15
        self.batch_size = 32
        self.lr = 0.001
        self.weight_decay = 1e-8
        self.init_clip_max_norm = 10
        self.num_threads = 1
        self.log_interval = 100
        self.test_interval = 200
        self.save_interval = 1000
        
        self.max_norm = None
        self.paddingId = 0
        self.unkId = 1


class Best_Result:
    def __init__(self):
        self.best_dev_accuracy = -1
        self.best_accuracy = -1
        self.best_epoch = 1
        self.best_test = False
        self.accuracy = -1


def load_data(config):
    print("Loading data...")
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
        config.datafile_path, 
        config.name_trainfile, 
        config.name_devfile, 
        config.name_testfile, 
        config.char_data, 
        text_field, 
        label_field
    )
    
    print("len(train_data) {}".format(len(train_data)))
    text_field.build_vocab(train_data.text, min_freq=config.min_freq)
    label_field.build_vocab(train_data.label)
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
        device=-1 if not config.cuda else 0,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    config.text_field = text_field
    config.label_field = label_field
    config.embed_num = len(text_field.vocab)
    config.class_num = len(label_field.vocab) - 1
    config.paddingId = text_field.vocab.stoi[pad]
    config.unkId = text_field.vocab.stoi[unk]
    
    return train_iter, dev_iter, test_iter


def load_pretrained_embedding(config):
    if config.word_Embedding:
        print("Loading pretrained embedding...")
        path = config.word_Embedding_Path
        pretrain_embed = load_pretrained_emb_avg(
            path=path, 
            text_field_words_dict=config.text_field.vocab.itos,
            pad=pad
        )
        config.pretrained_weight = pretrain_embed
        print("Pretrained embedding loaded!")


def train_epoch(train_iter, model, optimizer, config):
    model.train()
    total_loss = 0
    corrects = 0
    total = 0
    
    for batch in train_iter:
        feature, target = batch.text, batch.label.data.sub_(1)
        if config.cuda:
            feature, target = feature.cuda(), target.cuda()
        
        target = autograd.Variable(target)
        optimizer.zero_grad()
        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        loss.backward()
        
        if config.init_clip_max_norm is not None:
            utils.clip_grad_norm_(model.parameters(), max_norm=config.init_clip_max_norm)
        optimizer.step()
        
        total_loss += loss.item()
        corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
        total += batch.batch_size
    
    avg_loss = total_loss / len(train_iter)
    accuracy = float(corrects) / total * 100.0
    return avg_loss, accuracy


def evaluate(data_iter, model, config):
    model.eval()
    corrects, avg_loss = 0, 0
    
    for batch in data_iter:
        feature, target = batch.text, batch.label
        target.data.sub_(1)
        if config.cuda:
            feature, target = feature.cuda(), target.cuda()
        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        
        avg_loss += loss.item()
        corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
    
    size = len(data_iter.dataset)
    avg_loss = avg_loss / size
    accuracy = float(corrects) / size * 100.0
    model.train()
    return accuracy, avg_loss


def train_model(model, train_iter, dev_iter, test_iter, config, model_name):
    print(f"\n{'='*50}")
    print(f"Training {model_name}...")
    print(f"{'='*50}")
    
    if config.cuda:
        model.cuda()
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    
    best_result = Best_Result()
    history = {
        'train_loss': [],
        'train_acc': [],
        'dev_acc': [],
        'test_acc': []
    }
    
    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc = train_epoch(train_iter, model, optimizer, config)
        dev_acc, _ = evaluate(dev_iter, model, config)
        test_acc, _ = evaluate(test_iter, model, config)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['dev_acc'].append(dev_acc)
        history['test_acc'].append(test_acc)
        
        print(f"Epoch {epoch}/{config.epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Dev Acc: {dev_acc:.2f}%, Test Acc: {test_acc:.2f}%")
        
        if dev_acc >= best_result.best_dev_accuracy:
            best_result.best_dev_accuracy = dev_acc
            best_result.best_epoch = epoch
            best_result.accuracy = test_acc
            best_result.best_test = True
    
    print(f"\nBest Dev Accuracy: {best_result.best_dev_accuracy:.2f}% at Epoch {best_result.best_epoch}")
    print(f"Corresponding Test Accuracy: {best_result.accuracy:.2f}%")
    
    return best_result, history


def run_comparison():
    config = Config()
    
    train_iter, dev_iter, test_iter = load_data(config)
    load_pretrained_embedding(config)
    
    results = {}
    histories = {}
    
    print("\n" + "="*60)
    print("Starting Model Comparison Experiment")
    print("="*60)
    print(f"Dataset: Train={len(train_iter.dataset)}, Dev={len(dev_iter.dataset)}, Test={len(test_iter.dataset)}")
    print(f"Vocab Size: {config.embed_num}")
    print(f"Embedding Dim: {config.embed_dim}")
    print(f"Epochs: {config.epochs}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Learning Rate: {config.lr}")
    print(f"Dropout: {config.dropout}")
    print("="*60)
    
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    
    print("\n" + "-"*60)
    print("Model 1: BiLSTM")
    print("-"*60)
    model_bilstm = BiLSTM(config)
    result_bilstm, history_bilstm = train_model(model_bilstm, train_iter, dev_iter, test_iter, config, "BiLSTM")
    results['BiLSTM'] = result_bilstm
    histories['BiLSTM'] = history_bilstm
    
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    
    print("\n" + "-"*60)
    print("Model 2: Transformer")
    print("-"*60)
    model_transformer = TransformerEncoder(config)
    result_transformer, history_transformer = train_model(model_transformer, train_iter, dev_iter, test_iter, config, "Transformer")
    results['Transformer'] = result_transformer
    histories['Transformer'] = history_transformer
    
    torch.manual_seed(seed_num)
    random.seed(seed_num)
    np.random.seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)
    
    print("\n" + "-"*60)
    print("Model 3: CNN+Transformer")
    print("-"*60)
    model_cnn_transformer = CNN_Transformer(config)
    result_cnn_transformer, history_cnn_transformer = train_model(model_cnn_transformer, train_iter, dev_iter, test_iter, config, "CNN+Transformer")
    results['CNN+Transformer'] = result_cnn_transformer
    histories['CNN+Transformer'] = history_cnn_transformer
    
    print("\n" + "="*60)
    print("EXPERIMENT RESULTS SUMMARY")
    print("="*60)
    print(f"{'Model':<20} {'Best Dev Acc':<15} {'Test Acc':<15} {'Best Epoch':<10}")
    print("-"*60)
    
    sorted_results = sorted(results.items(), key=lambda x: x[1].best_dev_accuracy, reverse=True)
    
    for model_name, result in sorted_results:
        print(f"{model_name:<20} {result.best_dev_accuracy:.2f}%{'':<8} {result.accuracy:.2f}%{'':<8} {result.best_epoch:<10}")
    
    print("-"*60)
    
    best_model = sorted_results[0][0]
    print(f"\nBest Model: {best_model} with Dev Acc: {sorted_results[0][1].best_dev_accuracy:.2f}%, Test Acc: {sorted_results[0][1].accuracy:.2f}%")
    
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    result_dir = f"./comparison_results_{timestamp}"
    os.makedirs(result_dir, exist_ok=True)
    
    summary = {
        'config': {
            'embed_dim': config.embed_dim,
            'lstm_hidden_dim': config.lstm_hidden_dim,
            'dropout': config.dropout,
            'epochs': config.epochs,
            'batch_size': config.batch_size,
            'learning_rate': config.lr,
            'transformer_nhead': config.transformer_nhead,
            'transformer_num_layers': config.transformer_num_layers,
            'transformer_dim_feedforward': config.transformer_dim_feedforward
        },
        'results': {}
    }
    
    for model_name, result in results.items():
        summary['results'][model_name] = {
            'best_dev_accuracy': result.best_dev_accuracy,
            'test_accuracy': result.accuracy,
            'best_epoch': result.best_epoch,
            'history': histories[model_name]
        }
    
    with open(os.path.join(result_dir, 'results.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to {result_dir}/results.json")
    
    return results, histories


if __name__ == "__main__":
    results, histories = run_comparison()
