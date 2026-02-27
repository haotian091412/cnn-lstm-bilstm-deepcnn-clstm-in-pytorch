# coding=utf-8
import os
import sys
import argparse
import torch
import torchtext.data as data
import numpy as np
import random
import time

from DataUtils.Common import seed_num, pad, unk
from Config import config as configurable
from DataLoader import mydatasets_self_two
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg

from models.model_BiLSTM import BiLSTM
from models.model_Transformer import Transformer_Text
from models.model_CNN_Transformer import CNN_Transformer

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)
torch.cuda.manual_seed(seed_num)


class Args:
    def __init__(self, config, args_cmd):
        self.word_Embedding = config.word_Embedding
        self.word_Embedding_Path = config.word_Embedding_Path
        self.datafile_path = config.datafile_path
        self.name_trainfile = config.name_trainfile
        self.name_devfile = config.name_devfile
        self.name_testfile = config.name_testfile
        self.min_freq = config.min_freq
        self.char_data = config.char_data
        self.FIVE_CLASS_TASK = config.FIVE_CLASS_TASK
        self.TWO_CLASS_TASK = config.TWO_CLASS_TASK
        self.wide_conv = config.wide_conv
        self.embed_dim = config.embed_dim
        self.lstm_hidden_dim = config.lstm_hidden_dim
        self.lstm_num_layers = config.lstm_num_layers
        self.dropout = config.dropout
        self.dropout_embed = config.dropout_embed
        self.kernel_num = config.kernel_num
        self.kernel_sizes = config.kernel_sizes
        self.init_weight = config.init_weight
        self.init_weight_value = config.init_weight_value
        self.Adam = config.Adam
        self.SGD = config.SGD
        self.Adadelta = config.Adadelta
        self.momentum_value = config.momentum_value
        self.weight_decay = config.weight_decay
        self.clip_max_norm = config.clip_max_norm
        self.transformer_hidden_dim = config.transformer_hidden_dim
        self.transformer_layers = config.transformer_layers
        self.transformer_heads = config.transformer_heads
        
        self.cuda = args_cmd.cuda if torch.cuda.is_available() else False
        self.batch_size = args_cmd.batch_size
        self.epochs = args_cmd.epochs
        self.lr = config.learning_rate
        self.init_weight_decay = config.weight_decay
        self.init_clip_max_norm = config.clip_max_norm


def load_data(args):
    print("Loading data...")
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    print("Executing 2 Classification Task...")
    train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
        args.datafile_path, args.name_trainfile, args.name_devfile, 
        args.name_testfile, args.char_data, text_field, label_field)
    
    print(f"Train: {len(train_data)}, Dev: {len(dev_data)}, Test: {len(test_data)}")
    
    text_field.build_vocab(train_data.text, min_freq=args.min_freq)
    label_field.build_vocab(train_data.label)
    
    device_type = None if args.cuda else -1
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(args.batch_size, len(dev_data), len(test_data)),
        device=device_type,
        repeat=False, 
        shuffle=False,
        sort=False)
    
    args.embed_num = len(text_field.vocab)
    args.class_num = len(label_field.vocab) - 1
    args.paddingId = text_field.vocab.stoi[pad]
    args.unkId = text_field.vocab.stoi[unk]
    args.text_field = text_field
    args.label_field = label_field
    
    print(f"Vocab size: {args.embed_num}, Class num: {args.class_num}")
    
    return train_iter, dev_iter, test_iter


def load_embedding(args):
    if args.word_Embedding:
        print("Loading pretrained embedding...")
        path = args.word_Embedding_Path
        paddingkey = pad
        pretrain_embed = load_pretrained_emb_avg(
            path=path, 
            text_field_words_dict=args.text_field.vocab.itos,
            pad=paddingkey)
        args.pretrained_weight = pretrain_embed
        print("Pretrained embedding loaded!")
    else:
        args.pretrained_weight = None


def eval_model(data_iter, model, args):
    import torch.nn.functional as F
    model.eval()
    corrects, avg_loss = 0, 0
    count = 0
    for batch in data_iter:
        feature, target = batch.text, batch.label
        target.data.sub_(1)
        if args.cuda is True:
            feature, target = feature.cuda(), target.cuda()
        with torch.no_grad():
            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            avg_loss += loss.item()
            corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
        count += 1
    
    size = len(data_iter.dataset)
    accuracy = float(corrects) / size * 100.0
    return accuracy, avg_loss / count


def train_and_eval(train_iter, dev_iter, test_iter, model, args, model_name):
    import torch.nn.functional as F
    import torch.nn.utils as utils
    
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    if args.cuda:
        model.cuda()
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    best_dev_acc = -1
    best_test_acc = -1
    best_epoch = 0
    
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0
        corrects = 0
        total = 0
        steps = 0
        
        for batch in train_iter:
            feature, target = batch.text, batch.label.data.sub_(1)
            if args.cuda:
                feature, target = feature.cuda(), target.cuda()
            
            optimizer.zero_grad()
            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            if args.init_clip_max_norm is not None:
                utils.clip_grad_norm_(model.parameters(), max_norm=args.init_clip_max_norm)
            optimizer.step()
            
            epoch_loss += loss.item()
            corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
            total += batch.batch_size
            steps += 1
        
        train_acc = float(corrects) / total * 100.0
        avg_loss = epoch_loss / steps
        
        dev_acc, _ = eval_model(dev_iter, model, args)
        test_acc, _ = eval_model(test_iter, model, args)
        
        print(f"[Epoch {epoch:3d}] Loss: {avg_loss:.4f} | Train: {train_acc:.2f}% | Dev: {dev_acc:.2f}% | Test: {test_acc:.2f}%")
        
        if dev_acc >= best_dev_acc:
            best_dev_acc = dev_acc
            best_test_acc = test_acc
            best_epoch = epoch
    
    train_time = time.time() - start_time
    print(f"\n{model_name} Best - Dev: {best_dev_acc:.2f}%, Test: {best_test_acc:.2f}% (Epoch {best_epoch})")
    print(f"Training time: {train_time/60:.2f} min")
    
    return {
        'dev_acc': best_dev_acc,
        'test_acc': best_test_acc,
        'epoch': best_epoch,
        'params': total_params,
        'time': train_time
    }


def main():
    argparser = argparse.ArgumentParser(description='Model Comparison')
    argparser.add_argument('--config_file', default='./Config/config.cfg', type=str)
    argparser.add_argument('--epochs', default=5, type=int)
    argparser.add_argument('--cuda', default=True, type=lambda x: (str(x).lower() == 'true'))
    argparser.add_argument('--batch_size', default=64, type=int)
    args_cmd = argparser.parse_args()
    
    print("="*60)
    print("Starting Comparison: BiLSTM vs Transformer vs CNN+Transformer")
    print("="*60)
    
    config = configurable.Configurable(config_file=args_cmd.config_file)
    args = Args(config, args_cmd)
    
    print(f"Device: {'CUDA' if args.cuda else 'CPU'}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    
    train_iter, dev_iter, test_iter = load_data(args)
    load_embedding(args)
    
    results = {}
    
    # BiLSTM (keep original config)
    args.weight_decay = 0.0
    model = BiLSTM(args)
    results['BiLSTM'] = train_and_eval(train_iter, dev_iter, test_iter, model, args, "BiLSTM")
    del model
    
    # Transformer (better config)
    args.lr = 0.0001
    args.dropout = 0.1
    args.weight_decay = 0.0
    model = Transformer_Text(args)
    results['Transformer'] = train_and_eval(train_iter, dev_iter, test_iter, model, args, "Transformer")
    del model
    
    # CNN+Transformer (parallel fusion with regularization)
    args.lr = 0.00005
    args.dropout = 0.3
    args.weight_decay = 0.0005
    model = CNN_Transformer(args)
    results['CNN+Transformer'] = train_and_eval(train_iter, dev_iter, test_iter, model, args, "CNN+Transformer")
    del model
    
    print("\n" + "="*80)
    print("FINAL COMPARISON RESULTS")
    print("="*80)
    print(f"\n{'Model':<20} {'Test Acc':<12} {'Dev Acc':<12} {'Best Epoch':<12} {'Params':<15} {'Time(min)':<12}")
    print("-"*83)
    for name, r in results.items():
        print(f"{name:<20} {r['test_acc']:<12.4f} {r['dev_acc']:<12.4f} {r['epoch']:<12} {r['params']:<15} {r['time']/60:<12.2f}")
    
    sorted_results = sorted(results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
    print(f"\nRanking by Test Accuracy:")
    for i, (name, r) in enumerate(sorted_results, 1):
        print(f"  {i}. {name}: {r['test_acc']:.4f}% (params: {r['params']:,})")
    
    with open("./Compare_Result.txt", "w") as f:
        f.write("="*80 + "\n")
        f.write("COMPARISON RESULTS: BiLSTM vs Transformer vs CNN+Transformer\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Model':<20} {'Test Acc':<12} {'Dev Acc':<12} {'Best Epoch':<12} {'Params':<15} {'Time(min)':<12}\n")
        f.write("-"*83 + "\n")
        for name, r in results.items():
            f.write(f"{name:<20} {r['test_acc']:<12.4f} {r['dev_acc']:<12.4f} {r['epoch']:<12} {r['params']:<15} {r['time']/60:<12.2f}\n")
        f.write("\nRanking by Test Accuracy:\n")
        for i, (name, r) in enumerate(sorted_results, 1):
            f.write(f"  {i}. {name}: {r['test_acc']:.4f}%\n")
        f.write(f"\nBest Model: {sorted_results[0][0]} with Test Accuracy: {sorted_results[0][1]['test_acc']:.4f}%\n")
    
    print(f"\nResults saved to ./Compare_Result.txt")

if __name__ == "__main__":
    main()
