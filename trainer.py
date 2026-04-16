# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : trainer.py
# @Last Modify Time : 2026/04/16
# @Contact : bamtercelboo@{gmail.com, 163.com}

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
from datetime import datetime
from DataUtils.Common import seed_num

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)


class BestResult:
    def __init__(self):
        self.best_dev_accuracy = -1.0
        self.best_dev_loss = float('inf')
        self.best_test_accuracy = -1.0
        self.best_epoch = 1
        self.best_test = False
        self.accuracy = -1.0


class TrainingLogger:
    def __init__(self, save_dir, model_name, num_classes=2):
        self.save_dir = save_dir
        self.model_name = model_name
        self.num_classes = num_classes
        
        self.snapshot_log_file = os.path.join(save_dir, 'training_log.txt')
        
        result_dir = './result'
        if not os.path.exists(result_dir):
            os.makedirs(result_dir)
        
        model_name_lower = model_name.lower().replace('_', '-')
        self.result_log_file = os.path.join(result_dir, f'log-{model_name_lower}-{num_classes}')
        
        self.metrics_history = {
            'train_loss': [],
            'train_acc': [],
            'dev_loss': [],
            'dev_acc': [],
            'test_loss': [],
            'test_acc': []
        }
        
    def log(self, message, print_msg=True):
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_msg = f'[{timestamp}] {message}'
        if print_msg:
            print(log_msg)
        
        with open(self.snapshot_log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + '\n')
        
        with open(self.result_log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + '\n')
    
    def log_epoch_start(self, epoch, total_epochs):
        self.log(f"\n{'='*60}")
        self.log(f"Epoch {epoch}/{total_epochs}")
        self.log('='*60)
    
    def log_batch(self, steps, total_steps, loss, accuracy, corrects, batch_size):
        msg = f'Batch[{steps}/{total_steps}] - loss: {loss:.6f}  acc: {accuracy:.4f}%({corrects}/{batch_size})'
        sys.stdout.write('\r' + msg)
        sys.stdout.flush()
    
    def log_evaluation(self, dataset_name, loss, accuracy, corrects, size):
        msg = f'[{dataset_name}] loss: {loss:.6f}  acc: {accuracy:.4f}%({corrects}/{size})'
        self.log(msg)
    
    def log_best_result(self, best_dev_acc, best_test_acc, best_epoch):
        self.log(f"\n{'*'*60}")
        self.log(f"BEST RESULT - Dev Acc: {best_dev_acc:.4f}%, Test Acc: {best_test_acc:.4f}% (Epoch {best_epoch})")
        self.log('*'*60 + '\n')
    
    def save_metrics_comparison(self, model_names=None, all_metrics=None):
        comparison_file = os.path.join(self.save_dir, 'metrics_comparison.csv')
        with open(comparison_file, 'w', encoding='utf-8') as f:
            f.write('Model,Epoch,Train_Loss,Train_Acc,Dev_Loss,Dev_Acc,Test_Loss,Test_Acc\n')
            if all_metrics:
                for model_name, metrics in all_metrics.items():
                    for i in range(len(metrics['dev_acc'])):
                        row = [
                            model_name,
                            str(i + 1),
                            f"{metrics['train_loss'][i]:.6f}" if i < len(metrics['train_loss']) else '',
                            f"{metrics['train_acc'][i]:.4f}" if i < len(metrics['train_acc']) else '',
                            f"{metrics['dev_loss'][i]:.6f}" if i < len(metrics['dev_loss']) else '',
                            f"{metrics['dev_acc'][i]:.4f}" if i < len(metrics['dev_acc']) else '',
                            f"{metrics['test_loss'][i]:.6f}" if i < len(metrics['test_loss']) else '',
                            f"{metrics['test_acc'][i]:.4f}" if i < len(metrics['test_acc']) else ''
                        ]
                        f.write(','.join(row) + '\n')
        self.log(f"\nMetrics comparison saved to: {comparison_file}")


def get_optimizer(model, args):
    if args.Adam:
        print("Using Adam Optimizer...")
        return torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    elif args.SGD:
        print("Using SGD Optimizer...")
        return torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay,
                                momentum=args.momentum_value)
    elif args.Adadelta:
        print("Using Adadelta Optimizer...")
        return torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    return None


def is_cnn_model(model_name):
    cnn_models = {'CNN', 'HighWay_CNN', 'DEEP_CNN', 'DEEP_CNN_MUI', 'CNN_MUI'}
    return model_name in cnn_models


def train(train_iter, dev_iter, test_iter, model, args, model_name="model"):
    if args.cuda:
        model.cuda()

    optimizer = get_optimizer(model, args)
    if optimizer is None:
        raise ValueError("No optimizer specified!")

    steps = 0
    best_result = BestResult()
    
    num_classes = 5 if getattr(args, 'FIVE_CLASS_TASK', False) else 2
    logger = TrainingLogger(args.save_dir, model_name, num_classes)
    
    use_batch_first = is_cnn_model(model_name)
    logger.log(f"Starting training for model: {model_name}")
    logger.log(f"Input format: {'batch_first (CNN-style)' if use_batch_first else 'sequence_first (LSTM-style)'}")
    logger.log(f"Total Epochs: {args.epochs}, Batch Size: {args.batch_size}")
    logger.log(f"Optimizer: {'Adam' if args.Adam else 'SGD' if args.SGD else 'Adadelta'}, LR: {args.lr}")

    model.train()
    for epoch in range(1, args.epochs + 1):
        logger.log_epoch_start(epoch, args.epochs)
        steps = 0
        epoch_train_loss = 0.0
        epoch_train_corrects = 0
        epoch_train_total = 0
        
        for batch in train_iter:
            feature, target = batch.text, batch.label
            
            if use_batch_first:
                feature = feature.t().contiguous()
            
            target = target - 1
            
            if args.cuda:
                feature, target = feature.cuda(), target.cuda()

            optimizer.zero_grad()
            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            
            if args.init_clip_max_norm is not None:
                utils.clip_grad_norm_(model.parameters(), max_norm=args.init_clip_max_norm)
            optimizer.step()

            steps += 1
            batch_size = batch.batch_size
            corrects = (torch.max(logit, 1)[1].view(target.size()) == target).sum().item()
            accuracy = float(corrects) / batch_size * 100.0
            
            epoch_train_loss += loss.item() * batch_size
            epoch_train_corrects += corrects
            epoch_train_total += batch_size

            if steps % args.log_interval == 0:
                train_size = len(train_iter.dataset)
                logger.log_batch(steps, train_size, loss.item(), accuracy, corrects, batch_size)

            if steps % args.test_interval == 0:
                logger.log(f"\n\nEvaluation at Step {steps}:")
                dev_loss, dev_acc = evaluate(dev_iter, model, args, logger, "Dev", use_batch_first)
                test_loss, test_acc = evaluate(test_iter, model, args, logger, "Test", use_batch_first)
                
                update_best_result(dev_acc, dev_loss, test_acc, epoch, best_result)
                
                if best_result.best_dev_accuracy == dev_acc:
                    save_best_model(model, args, model_name, epoch, dev_acc, test_acc, logger)
                
                logger.log(f"Current Best - Dev Acc: {best_result.best_dev_accuracy:.4f}%, "
                          f"Test Acc: {best_result.accuracy:.4f}% (Epoch {best_result.best_epoch})")

            if steps % args.save_interval == 0:
                save_checkpoint(model, args, steps, logger)

        if epoch_train_total > 0:
            avg_train_loss = epoch_train_loss / epoch_train_total
            avg_train_acc = float(epoch_train_corrects) / epoch_train_total * 100.0
            logger.metrics_history['train_loss'].append(avg_train_loss)
            logger.metrics_history['train_acc'].append(avg_train_acc)

    logger.log_best_result(best_result.best_dev_accuracy, best_result.accuracy, best_result.best_epoch)
    return logger.metrics_history


def evaluate(data_iter, model, args, logger=None, dataset_name="Eval", use_batch_first=False):
    model.eval()
    corrects, avg_loss = 0, 0.0
    total = 0
    
    for batch in data_iter:
        feature, target = batch.text, batch.label
        
        if use_batch_first:
            feature = feature.t().contiguous()
        
        target = target - 1
        
        if args.cuda:
            feature, target = feature.cuda(), target.cuda()

        logit = model(feature)
        loss = F.cross_entropy(logit, target)
        
        batch_size = batch.batch_size
        avg_loss += loss.item() * batch_size
        corrects += (torch.max(logit, 1)[1].view(target.size()) == target).sum().item()
        total += batch_size

    size = len(data_iter.dataset)
    avg_loss = avg_loss / total if total > 0 else 0.0
    accuracy = 100.0 * float(corrects) / size if size > 0 else 0.0
    model.train()
    
    if logger:
        logger.log_evaluation(dataset_name, avg_loss, accuracy, corrects, size)
    
    return avg_loss, accuracy


def update_best_result(dev_acc, dev_loss, test_acc, epoch, best_result):
    if dev_acc >= best_result.best_dev_accuracy:
        best_result.best_dev_accuracy = dev_acc
        best_result.best_dev_loss = dev_loss
        best_result.best_epoch = epoch
        best_result.best_test = True
        best_result.accuracy = test_acc
    elif best_result.best_test:
        best_result.accuracy = test_acc
        best_result.best_test = False


def save_checkpoint(model, args, steps, logger=None):
    if not os.path.isdir(args.save_dir):
        os.makedirs(args.save_dir)
    
    save_prefix = os.path.join(args.save_dir, 'checkpoint')
    save_path = f'{save_prefix}_steps{steps}.pt'
    torch.save(model.state_dict(), save_path)
    
    if logger:
        logger.log(f"Checkpoint saved: {save_path}")
    
    if os.path.isfile(save_path) and args.rm_model:
        os.remove(save_path)
        if logger:
            logger.log(f"Checkpoint removed (rm_model=True)")


def save_best_model(model, args, model_name, epoch, dev_acc, test_acc, logger=None):
    if not os.path.isdir(args.save_dir):
        os.makedirs(args.save_dir)
    
    best_model_path = os.path.join(args.save_dir, f'best_model_{model_name}.pt')
    
    save_dict = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'dev_accuracy': dev_acc,
        'test_accuracy': test_acc,
        'model_name': model_name,
        'config': {
            'lr': args.lr,
            'batch_size': getattr(args, 'batch_size', None),
            'epochs': getattr(args, 'epochs', None)
        }
    }
    
    torch.save(save_dict, best_model_path)
    
    if logger:
        logger.log(f"BEST MODEL SAVED: {best_model_path}")
        logger.log(f"  - Epoch: {epoch}")
        logger.log(f"  - Dev Accuracy: {dev_acc:.4f}%")
        logger.log(f"  - Test Accuracy: {test_acc:.4f}%")


def load_best_model(model, model_path, args, logger=None):
    if logger:
        logger.log(f"Loading best model from: {model_path}")
    
    checkpoint = torch.load(model_path, map_location='cuda' if args.cuda else 'cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if logger:
        logger.log(f"Loaded model info:")
        logger.log(f"  - Epoch: {checkpoint.get('epoch', 'N/A')}")
        logger.log(f"  - Dev Accuracy: {checkpoint.get('dev_accuracy', 'N/A')}")
        logger.log(f"  - Test Accuracy: {checkpoint.get('test_accuracy', 'N/A')}")
    
    return model, checkpoint


def compare_models(model_paths, model_classes, configs, train_iter, dev_iter, test_iter, args, logger):
    """
    Compare multiple trained models on the same dataset
    """
    logger.log("\n" + "="*60)
    logger.log("MODEL COMPARISON")
    logger.log("="*60)
    
    results = {}
    
    for model_name, model_path in model_paths.items():
        logger.log(f"\nEvaluating model: {model_name}")
        
        if model_name in model_classes:
            model = model_classes[model_name](configs.get(model_name, args))
            
            if args.cuda:
                model = model.cuda()
            
            model, checkpoint = load_best_model(model, model_path, args, logger)
            
            logger.log(f"\nRunning evaluation on Dev set:")
            dev_loss, dev_acc = evaluate(dev_iter, model, args, logger, "Dev")
            
            logger.log(f"Running evaluation on Test set:")
            test_loss, test_acc = evaluate(test_iter, model, args, logger, "Test")
            
            results[model_name] = {
                'dev_loss': dev_loss,
                'dev_acc': dev_acc,
                'test_loss': test_loss,
                'test_acc': test_acc,
                'checkpoint': checkpoint
            }
    
    logger.log("\n" + "="*60)
    logger.log("COMPARISON SUMMARY")
    logger.log("="*60)
    logger.log(f"\n{'Model':<20} {'Dev Acc':<15} {'Test Acc':<15} {'Dev Loss':<15}")
    logger.log("-"*65)
    
    for model_name, metrics in results.items():
        logger.log(f"{model_name:<20} {metrics['dev_acc']:.4f}%{'':<8} {metrics['test_acc']:.4f}%{'':<8} {metrics['dev_loss']:.6f}")
    
    best_model = max(results.items(), key=lambda x: x[1]['test_acc'])
    logger.log(f"\nBest Model by Test Accuracy: {best_model[0]} ({best_model[1]['test_acc']:.4f}%)")
    
    return results


def predict(text, model, text_field, label_field, args):
    model.eval()
    text = text_field.preprocess(text)
    text = [[text_field.vocab.stoi[x] for x in text]]
    x = torch.tensor(text)
    x = autograd.Variable(x)
    
    if args.cuda:
        x = x.cuda()
    
    output = model(x)
    _, predicted = torch.max(output, 1)
    return label_field.vocab.itos[predicted.data[0] + 1]


def test_eval(data_iter, model, args, use_batch_first=False):
    model.eval()
    corrects, avg_loss = 0, 0.0
    total = 0
    for batch in data_iter:
        feature, target = batch.text, batch.label
        
        if use_batch_first:
            feature = feature.t().contiguous()
        
        target = target - 1
        
        if args.cuda:
            feature, target = feature.cuda(), target.cuda()

        logit = model(feature)
        loss = F.cross_entropy(logit, target)

        batch_size = batch.batch_size
        avg_loss += loss.item() * batch_size
        corrects += (torch.max(logit, 1)[1].view(target.size()) == target).sum().item()
        total += batch_size

    size = len(data_iter.dataset)
    avg_loss = avg_loss / total if total > 0 else 0.0
    accuracy = 100.0 * float(corrects) / size if size > 0 else 0.0
    model.train()
    print(' Evaluation - loss: {:.6f}  acc: {:.4f}%({}/{}) '.format(avg_loss, accuracy, corrects, size))
