# coding=utf-8

import os
import random
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple
from collections import defaultdict
import json
from datetime import datetime


def set_seed(seed: int, cuda_deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if cuda_deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(use_cuda: bool = True, device_id: Optional[int] = None) -> torch.device:
    if use_cuda and torch.cuda.is_available():
        if device_id is not None and device_id >= 0:
            device = torch.device(f"cuda:{device_id}")
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device("cpu")
    return device


def move_to_device(obj, device: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    elif isinstance(obj, tuple):
        return tuple(move_to_device(v, device) for v in obj)
    return obj


class MetricsTracker:
    def __init__(self):
        self.metrics = defaultdict(list)
        self.best_metrics = {}
    
    def update(self, metric_name: str, value: float, epoch: int = None):
        self.metrics[metric_name].append({
            'value': value,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_latest(self, metric_name: str) -> Optional[float]:
        if metric_name in self.metrics and len(self.metrics[metric_name]) > 0:
            return self.metrics[metric_name][-1]['value']
        return None
    
    def get_best(self, metric_name: str, mode: str = 'max') -> Tuple[Optional[float], Optional[int]]:
        if metric_name not in self.metrics or len(self.metrics[metric_name]) == 0:
            return None, None
        
        values = [m['value'] for m in self.metrics[metric_name]]
        epochs = [m['epoch'] for m in self.metrics[metric_name]]
        
        if mode == 'max':
            best_idx = np.argmax(values)
        elif mode == 'min':
            best_idx = np.argmin(values)
        else:
            raise ValueError(f"Mode must be 'max' or 'min', got {mode}")
        
        return values[best_idx], epochs[best_idx]
    
    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dict(self.metrics), f, indent=2, default=str)
    
    def load(self, filepath: str):
        with open(filepath, 'r', encoding='utf-8') as f:
            self.metrics = defaultdict(list, json.load(f))


class EarlyStopping:
    def __init__(self, patience: int = 10, mode: str = 'max', min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best + min_delta
        elif mode == 'min':
            self.is_better = lambda score, best: score < best - min_delta
        else:
            raise ValueError(f"Mode must be 'max' or 'min', got {mode}")
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def reset(self):
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class ModelCheckpoint:
    def __init__(
        self,
        save_dir: str,
        monitor: str = 'dev_accuracy',
        mode: str = 'max',
        save_best_only: bool = True,
        save_last: bool = True,
        max_saves: int = 5
    ):
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_last = save_last
        self.max_saves = max_saves
        
        self.best_score = None
        self.saved_checkpoints = []
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best if best is not None else True
        elif mode == 'min':
            self.is_better = lambda score, best: score < best if best is not None else True
        else:
            raise ValueError(f"Mode must be 'max' or 'min', got {mode}")
        
        os.makedirs(self.save_dir, exist_ok=True)
    
    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, Any],
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        filename_prefix: str = 'checkpoint'
    ) -> Optional[str]:
        current_score = metrics.get(self.monitor)
        if current_score is None:
            raise ValueError(f"Metric '{self.monitor}' not found in metrics")
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'timestamp': datetime.now().isoformat()
        }
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        saved_paths = []
        
        if self.save_last:
            last_path = os.path.join(self.save_dir, f'{filename_prefix}_last.pt')
            torch.save(checkpoint, last_path)
            saved_paths.append(last_path)
        
        if self.is_better(current_score, self.best_score):
            self.best_score = current_score
            
            if self.save_best_only:
                best_path = os.path.join(self.save_dir, f'{filename_prefix}_best.pt')
                torch.save(checkpoint, best_path)
                saved_paths.append(best_path)
            else:
                epoch_path = os.path.join(self.save_dir, f'{filename_prefix}_epoch_{epoch}.pt')
                torch.save(checkpoint, epoch_path)
                saved_paths.append(epoch_path)
                
                self.saved_checkpoints.append({
                    'path': epoch_path,
                    'score': current_score,
                    'epoch': epoch
                })
                
                self._cleanup_old_checkpoints()
        
        return saved_paths[0] if saved_paths else None
    
    def _cleanup_old_checkpoints(self):
        if self.max_saves is None or self.max_saves <= 0:
            return
        
        if len(self.saved_checkpoints) > self.max_saves:
            self.saved_checkpoints.sort(key=lambda x: x['score'], reverse=(self.mode == 'max'))
            to_remove = self.saved_checkpoints[self.max_saves:]
            
            for ckpt in to_remove:
                if os.path.exists(ckpt['path']):
                    os.remove(ckpt['path'])
            
            self.saved_checkpoints = self.saved_checkpoints[:self.max_saves]
    
    @staticmethod
    def load_checkpoint(
        filepath: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: torch.device = torch.device('cpu')
    ) -> Dict[str, Any]:
        checkpoint = torch.load(filepath, map_location=device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint


class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def calculate_accuracy(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    with torch.no_grad():
        preds = torch.argmax(outputs, dim=1)
        correct = (preds == targets).sum().item()
        total = targets.size(0)
        return correct / total if total > 0 else 0.0


def calculate_topk_accuracy(outputs: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> Dict[int, float]:
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)
        
        _, pred = outputs.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        
        res = {}
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True).item()
            res[k] = correct_k / batch_size
        return res
