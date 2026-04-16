# coding=utf-8

import os
import sys
import torch
import torch.nn.functional as F
import torch.nn.utils as utils
from typing import Dict, Any, Optional, Tuple

from utils.train_utils import (
    get_device,
    move_to_device,
    MetricsTracker,
    EarlyStopping,
    ModelCheckpoint,
    AverageMeter,
    calculate_accuracy
)


def train(train_iter, dev_iter, test_iter, model, args, device: Optional[torch.device] = None):
    if device is None:
        device = get_device(use_cuda=args.cuda, device_id=args.device if args.device >= 0 else None)
    
    model = model.to(device)

    if args.Adam is True:
        print("Adam Training......")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)
    elif args.SGD is True:
        print("SGD Training.......")
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay,
                                    momentum=args.momentum_value)
    elif args.Adadelta is True:
        print("Adadelta Training.......")
        optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr, weight_decay=args.init_weight_decay)

    steps = 0
    epoch_step = 0
    model_count = 0
    best_accuracy = Best_Result()
    
    metrics_tracker = MetricsTracker()
    early_stopping = EarlyStopping(
        patience=args.early_stopping_patience,
        mode=args.early_stopping_mode
    )
    checkpoint = ModelCheckpoint(
        save_dir=args.save_dir,
        monitor=args.checkpoint_monitor,
        mode=args.checkpoint_mode,
        save_best_only=args.save_best_only,
        save_last=args.save_last,
        max_saves=args.max_checkpoints
    )

    model.train()
    for epoch in range(1, args.epochs + 1):
        steps = 0
        print("\n## The {} Epoch, All {} Epochs ! ##".format(epoch, args.epochs))
        
        train_loss_meter = AverageMeter()
        train_acc_meter = AverageMeter()
        
        for batch in train_iter:
            feature, target = batch.text, batch.label
            feature = feature.t().contiguous()
            target = target - 1
            
            feature, target = move_to_device((feature, target), device)

            optimizer.zero_grad()

            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            loss.backward()
            
            if args.init_clip_max_norm is not None:
                utils.clip_grad_norm_(model.parameters(), max_norm=args.init_clip_max_norm)
            optimizer.step()

            batch_acc = calculate_accuracy(logit, target)
            train_loss_meter.update(loss.item(), batch.batch_size)
            train_acc_meter.update(batch_acc, batch.batch_size)

            steps += 1
            if steps % args.log_interval == 0:
                train_size = len(train_iter.dataset)
                sys.stdout.write(
                    '\rBatch[{}/{}] - loss: {:.6f}  acc: {:.4f}%'.format(steps,
                                                                            train_size,
                                                                             loss.item(),
                                                                             batch_acc * 100.0))
            if steps % args.test_interval == 0:
                print("\nDev  Accuracy: ", end="")
                dev_loss, dev_acc = eval(dev_iter, model, args, device, best_accuracy, epoch, test=False)
                print("Test Accuracy: ", end="")
                test_loss, test_acc = eval(test_iter, model, args, device, best_accuracy, epoch, test=True)
                
                metrics_tracker.update('train_loss', train_loss_meter.avg, epoch)
                metrics_tracker.update('train_accuracy', train_acc_meter.avg, epoch)
                metrics_tracker.update('dev_loss', dev_loss, epoch)
                metrics_tracker.update('dev_accuracy', dev_acc, epoch)
                metrics_tracker.update('test_loss', test_loss, epoch)
                metrics_tracker.update('test_accuracy', test_acc, epoch)
                
                current_metrics = {
                    'train_loss': train_loss_meter.avg,
                    'train_accuracy': train_acc_meter.avg,
                    'dev_loss': dev_loss,
                    'dev_accuracy': dev_acc,
                    'test_loss': test_loss,
                    'test_accuracy': test_acc
                }
                
                checkpoint.save_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    metrics=current_metrics
                )
                
                if early_stopping(dev_acc):
                    print(f"\nEarly stopping triggered at epoch {epoch}. Best dev accuracy: {early_stopping.best_score:.4f}")
                    metrics_path = os.path.join(args.save_dir, 'metrics.json')
                    metrics_tracker.save(metrics_path)
                    return model_count

            if steps % args.save_interval == 0:
                if not os.path.isdir(args.save_dir):
                    os.makedirs(args.save_dir)
                save_prefix = os.path.join(args.save_dir, 'snapshot')
                save_path = '{}_steps{}.pt'.format(save_prefix, steps)
                torch.save(model.state_dict(), save_path)
                if os.path.isfile(save_path) and args.rm_model is True:
                    os.remove(save_path)
                model_count += 1
    
    metrics_path = os.path.join(args.save_dir, 'metrics.json')
    metrics_tracker.save(metrics_path)
    return model_count


def eval(data_iter, model, args, device: torch.device, best_accuracy, epoch, test=False):
    model.eval()
    corrects, avg_loss = 0, 0
    loss_meter = AverageMeter()
    
    with torch.no_grad():
        for batch in data_iter:
            feature, target = batch.text, batch.label
            feature = feature.t().contiguous()
            target = target - 1
            
            feature, target = move_to_device((feature, target), device)

            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            
            loss_meter.update(loss.item(), batch.batch_size)
            preds = torch.argmax(logit, dim=1)
            corrects += (preds == target).sum().item()

    size = len(data_iter.dataset)
    avg_loss = loss_meter.avg
    accuracy = 100.0 * float(corrects) / size
    model.train()
    print(' Evaluation - loss: {:.6f}  acc: {:.4f}%({}/{})'.format(avg_loss, accuracy, corrects, size))
    
    if test is False:
        if accuracy >= best_accuracy.best_dev_accuracy:
            best_accuracy.best_dev_accuracy = accuracy
            best_accuracy.best_epoch = epoch
            best_accuracy.best_test = True
    if test is True and best_accuracy.best_test is True:
        best_accuracy.accuracy = accuracy

    if test is True:
        print("The Current Best Dev Accuracy: {:.4f}, and Test Accuracy is :{:.4f}, locate on {} epoch.\n".format(
            best_accuracy.best_dev_accuracy, best_accuracy.accuracy, best_accuracy.best_epoch))
    if test is True:
        best_accuracy.best_test = False
    
    return avg_loss, accuracy


def test_eval(data_iter, model, args, device: Optional[torch.device] = None):
    if device is None:
        device = get_device(use_cuda=args.cuda, device_id=args.device if args.device >= 0 else None)
    
    model = model.to(device)
    model.eval()
    corrects, avg_loss = 0, 0
    loss_meter = AverageMeter()
    
    with torch.no_grad():
        for batch in data_iter:
            feature, target = batch.text, batch.label
            feature = feature.t().contiguous()
            target = target - 1
            
            feature, target = move_to_device((feature, target), device)

            logit = model(feature)
            loss = F.cross_entropy(logit, target)
            
            loss_meter.update(loss.item(), batch.batch_size)
            preds = torch.argmax(logit, dim=1)
            corrects += (preds == target).sum().item()

    size = len(data_iter.dataset)
    avg_loss = loss_meter.avg
    accuracy = 100.0 * float(corrects) / size
    print(' Evaluation - loss: {:.6f}  acc: {:.4f}%({}/{})'.format(avg_loss, accuracy, corrects, size))
    return avg_loss, accuracy


def predict(text, model, text_field, label_field, device: Optional[torch.device] = None):
    if device is None:
        device = get_device(use_cuda=torch.cuda.is_available())
    
    model = model.to(device)
    model.eval()
    
    text = text_field.preprocess(text)
    text = [[text_field.vocab.stoi[x] for x in text]]
    x = torch.tensor(text, dtype=torch.long)
    x = x.to(device)
    
    with torch.no_grad():
        output = model(x)
        _, predicted = torch.max(output, 1)
        return label_field.vocab.itos[predicted.item() + 1]


class Best_Result:
    def __init__(self):
        self.best_dev_accuracy = -1
        self.best_accuracy = -1
        self.best_epoch = 1
        self.best_test = False
        self.accuracy = -1
