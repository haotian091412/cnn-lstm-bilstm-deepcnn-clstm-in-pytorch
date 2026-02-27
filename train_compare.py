# coding=utf-8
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
import time
from DataUtils.Common import seed_num

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)
torch.cuda.manual_seed(seed_num)


class Best_Result:
    def __init__(self):
        self.best_dev_accuracy = -1
        self.best_accuracy = -1
        self.best_epoch = 1
        self.best_test = False
        self.accuracy = -1
        self.train_time = 0
        self.total_params = 0


def train_model(train_iter, dev_iter, test_iter, model, args, model_name):
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    if args.cuda:
        model.cuda()
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")
    
    if args.Adam is True:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    elif args.SGD is True:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay,
                                    momentum=args.momentum_value)
    elif args.Adadelta is True:
        optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    
    steps = 0
    best_accuracy = Best_Result()
    best_accuracy.total_params = total_params
    model.train()
    
    for epoch in range(1, args.epochs + 1):
        steps = 0
        epoch_loss = 0
        epoch_corrects = 0
        epoch_total = 0
        
        for batch in train_iter:
            feature, target = batch.text, batch.label.data.sub_(1)
            if args.cuda is True:
                feature, target = feature.cuda(), target.cuda()
            
            target = autograd.Variable(target)
            optimizer.zero_grad()
            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            if args.init_clip_max_norm is not None:
                utils.clip_grad_norm_(model.parameters(), max_norm=args.init_clip_max_norm)
            optimizer.step()
            
            steps += 1
            epoch_loss += loss.item()
            corrects = (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
            epoch_corrects += corrects
            epoch_total += batch.batch_size
        
        dev_acc = eval(dev_iter, model, args)
        test_acc = eval(test_iter, model, args)
        
        train_acc = float(epoch_corrects) / epoch_total * 100.0
        avg_loss = epoch_loss / steps
        
        print(f"[Epoch {epoch:3d}] Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Dev Acc: {dev_acc:.2f}% | Test Acc: {test_acc:.2f}%")
        
        if dev_acc >= best_accuracy.best_dev_accuracy:
            best_accuracy.best_dev_accuracy = dev_acc
            best_accuracy.accuracy = test_acc
            best_accuracy.best_epoch = epoch
        
        model.train()
    
    best_accuracy.train_time = time.time() - start_time
    return best_accuracy


def eval(data_iter, model, args):
    model.eval()
    corrects, avg_loss = 0, 0
    for batch in data_iter:
        feature, target = batch.text, batch.label
        target.data.sub_(1)
        if args.cuda is True:
            feature, target = feature.cuda(), target.cuda()
        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        
        avg_loss += loss.item()
        corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
    
    size = len(data_iter.dataset)
    accuracy = float(corrects) / size * 100.0
    return accuracy


def compare_results(results):
    print("\n" + "="*80)
    print("COMPARISON RESULTS")
    print("="*80)
    
    print(f"\n{'Model':<25} {'Best Dev Acc':<15} {'Test Acc':<15} {'Epoch':<10} {'Params':<15} {'Time(min)':<10}")
    print("-"*90)
    
    for model_name, result in results.items():
        print(f"{model_name:<25} {result.best_dev_accuracy:<15.4f} {result.accuracy:<15.4f} {result.best_epoch:<10} {result.total_params:<15} {result.train_time/60:<10.2f}")
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    sorted_by_test = sorted(results.items(), key=lambda x: x[1].accuracy, reverse=True)
    print(f"\nRanking by Test Accuracy:")
    for i, (model_name, result) in enumerate(sorted_by_test, 1):
        print(f"  {i}. {model_name}: {result.accuracy:.4f}%")
    
    best_model = sorted_by_test[0]
    print(f"\nBest Model: {best_model[0]} with Test Accuracy {best_model[1].accuracy:.4f}%")
    
    print(f"\nModel Efficiency (Accuracy per 100K params):")
    for model_name, result in sorted_by_test:
        eff = result.accuracy / (result.total_params / 100000)
        print(f"  {model_name}: {eff:.4f}")
    
    print(f"\nTraining Speed (params per second):")
    for model_name, result in sorted_by_test:
        speed = result.total_params / result.train_time
        print(f"  {model_name}: {speed:.2f} params/sec")
    
    with open("./Compare_Result.txt", "w") as f:
        f.write("="*80 + "\n")
        f.write("COMPARISON RESULTS\n")
        f.write("="*80 + "\n\n")
        f.write(f"{'Model':<25} {'Best Dev Acc':<15} {'Test Acc':<15} {'Epoch':<10} {'Params':<15} {'Time(min)':<10}\n")
        f.write("-"*90 + "\n")
        for model_name, result in results.items():
            f.write(f"{model_name:<25} {result.best_dev_accuracy:<15.4f} {result.accuracy:<15.4f} {result.best_epoch:<10} {result.total_params:<15} {result.train_time/60:<10.2f}\n")
        
        f.write("\n\nRanking by Test Accuracy:\n")
        for i, (model_name, result) in enumerate(sorted_by_test, 1):
            f.write(f"  {i}. {model_name}: {result.accuracy:.4f}%\n")
        f.write(f"\nBest Model: {best_model[0]} with Test Accuracy {best_model[1].accuracy:.4f}%\n")
    
    print(f"\nResults saved to ./Compare_Result.txt")
