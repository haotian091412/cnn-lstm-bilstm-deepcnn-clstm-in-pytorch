#!/usr/bin/env python3
# coding=utf-8
"""
快速测试脚本：验证重构后的代码是否正常工作
测试CNN和LSTM模型，使用少量epoch进行快速验证
"""
import os
import sys
import argparse
import datetime
import shutil
import torch
import torchtext.data as data
import numpy as np
import random

sys.path.insert(0, '.')

from models.model_CNN import CNN_Text
from models.model_LSTM import LSTM
import trainer
from DataLoader.mydatasets import load_data_splits
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
from DataUtils.Common import seed_num, pad, unk
import Config.config as configurable

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)


def create_test_config(model_name='CNN'):
    """创建测试配置 - 直接修改内部config对象"""
    config = configurable.Configurable(config_file="./Config/config.cfg")
    
    config._config.set('Train', 'epochs', '2')
    config._config.set('Train', 'test_interval', '50')
    config._config.set('Train', 'log_interval', '10')
    config._config.set('Train', 'batch_size', '16')
    config._config.set('Train', 'cuda', 'False')
    config._config.set('Save', 'rm_model', 'False')
    
    config._config.set('Model', 'CNN', 'True' if model_name == 'CNN' else 'False')
    config._config.set('Model', 'LSTM', 'True' if model_name == 'LSTM' else 'False')
    config._config.set('Model', 'BiGRU', 'False')
    
    config.lr = config.learning_rate
    config.init_weight_decay = config.weight_decay
    config.init_clip_max_norm = config.clip_max_norm
    
    mulu = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + f'_{model_name}_test'
    config.mulu = mulu
    config.save_dir = os.path.join("snapshot", config.mulu)
    
    if not os.path.isdir(config.save_dir):
        os.makedirs(config.save_dir)
    
    return config


def load_test_data(config):
    """加载测试数据"""
    print("\n" + "="*60)
    print(f"Loading data for {'5' if config.FIVE_CLASS_TASK else '2'}-class classification...")
    print("="*60)
    
    config.text_field = data.Field(lower=True)
    config.label_field = data.Field(sequential=False)
    config.static_text_field = data.Field(lower=True)
    config.static_label_field = data.Field(sequential=False)
    
    num_classes = 5 if config.FIVE_CLASS_TASK else 2
    
    train_data, dev_data, test_data = load_data_splits(
        path=config.datafile_path,
        train_file=config.name_trainfile,
        dev_file=config.name_devfile,
        test_file=config.name_testfile,
        char_data=config.char_data,
        text_field=config.text_field,
        label_field=config.label_field,
        num_classes=num_classes,
        shuffle=config.shuffle
    )
    
    print(f"Train samples: {len(train_data)}")
    print(f"Dev samples: {len(dev_data)}")
    print(f"Test samples: {len(test_data)}")
    
    config.text_field.build_vocab(train_data.text, min_freq=config.min_freq)
    config.label_field.build_vocab(train_data.label)
    
    print(f"Vocabulary size: {len(config.text_field.vocab)}")
    print(f"Number of classes: {len(config.label_field.vocab) - 1}")
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    config.embed_num = len(config.text_field.vocab)
    config.class_num = len(config.label_field.vocab) - 1
    config.paddingId = config.text_field.vocab.stoi[pad]
    config.unkId = config.text_field.vocab.stoi[unk]
    
    if config.word_Embedding:
        print(f"\nLoading pretrained embeddings from {config.word_Embedding_Path}...")
        pretrain_embed = load_pretrained_emb_avg(
            path=config.word_Embedding_Path,
            text_field_words_dict=config.text_field.vocab.itos,
            pad=pad
        )
        config.pretrained_weight = pretrain_embed
        print("Pretrained embeddings loaded!")
    
    return train_iter, dev_iter, test_iter


def test_model(model_name='CNN'):
    """测试指定模型"""
    print("\n" + "#"*60)
    print(f"# Testing {model_name} Model")
    print("#"*60)
    
    config = create_test_config(model_name)
    
    print(f"\nConfiguration:")
    print(f"  Model: {model_name}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Learning Rate: {config.lr}")
    print(f"  Save Directory: {config.save_dir}")
    
    train_iter, dev_iter, test_iter = load_test_data(config)
    
    print(f"\nLoading {model_name} model...")
    if model_name == 'CNN':
        model = CNN_Text(config)
    elif model_name == 'LSTM':
        model = LSTM(config)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    print(f"\nModel Architecture:")
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total_params:,}")
    
    print(f"\nStarting training for {config.epochs} epoch(s)...")
    print("-"*60)
    
    try:
        metrics_history = trainer.train(
            train_iter, dev_iter, test_iter, model, config, model_name
        )
        
        print(f"\n{'*'*60}")
        print(f"{model_name} Model Test PASSED!")
        print(f"{'*'*60}")
        
        print(f"\nTraining Metrics History:")
        if metrics_history['train_loss']:
            print(f"  Final Train Loss: {metrics_history['train_loss'][-1]:.6f}")
            print(f"  Final Train Acc:  {metrics_history['train_acc'][-1]:.4f}%")
        
        best_model_path = os.path.join(config.save_dir, f'best_model_{model_name}.pt')
        if os.path.exists(best_model_path):
            print(f"\nBest model saved to: {best_model_path}")
            
            print(f"\nVerifying model loading...")
            if model_name == 'CNN':
                loaded_model = CNN_Text(config)
            else:
                loaded_model = LSTM(config)
            
            loaded_model, checkpoint = trainer.load_best_model(
                loaded_model, best_model_path, config
            )
            print(f"  Loaded checkpoint info:")
            print(f"    Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"    Dev Accuracy: {checkpoint.get('dev_accuracy', 'N/A')}")
            print(f"    Test Accuracy: {checkpoint.get('test_accuracy', 'N/A')}")
            print(f"  Model loading: SUCCESS")
        
        return True, metrics_history, config.save_dir
        
    except Exception as e:
        print(f"\n{'!'*60}")
        print(f"{model_name} Model Test FAILED!")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print(f"{'!'*60}")
        return False, None, None


def main():
    """主测试函数"""
    print("\n" + "="*60)
    print("Testing Refactored Code")
    print("Models: CNN, LSTM")
    print("="*60)
    
    results = {}
    
    for model_name in ['CNN', 'LSTM']:
        success, metrics, save_dir = test_model(model_name)
        results[model_name] = {
            'success': success,
            'metrics': metrics,
            'save_dir': save_dir
        }
    
    print("\n" + "#"*60)
    print("# Test Summary")
    print("#"*60)
    
    all_passed = True
    for model_name, result in results.items():
        status = "PASSED" if result['success'] else "FAILED"
        print(f"  {model_name}: {status}")
        if not result['success']:
            all_passed = False
    
    if all_passed:
        print("\n✅ All tests passed! Refactored code is working correctly.")
        
        print("\n" + "-"*60)
        print("Saved Model Locations:")
        print("-"*60)
        for model_name, result in results.items():
            if result['save_dir']:
                best_model = os.path.join(result['save_dir'], f'best_model_{model_name}.pt')
                if os.path.exists(best_model):
                    print(f"  {model_name}: {best_model}")
        
        print("\nYou can use these saved models for comparison using trainer.compare_models()")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
    
    return all_passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test refactored models")
    parser.add_argument('--model', type=str, default='all', choices=['all', 'CNN', 'LSTM'])
    args = parser.parse_args()
    
    if args.model == 'all':
        success = main()
    else:
        success, _, _ = test_model(args.model)
    
    sys.exit(0 if success else 1)
