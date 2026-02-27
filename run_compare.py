# coding=utf-8
import os
import sys
import argparse
import torch
import torchtext.data as data
import numpy as np
import random
import shutil
import datetime
import multiprocessing as mu

from DataUtils.Common import seed_num, pad, unk
from Config import config as configurable
from DataLoader import mydatasets_self_two, mydatasets_self_five
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg

from models.model_BiLSTM import BiLSTM
from models.model_Transformer import Transformer_Text
from models.model_CNN_Transformer import CNN_Transformer
from train_compare import train_model, compare_results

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
        self.learning_rate = config.learning_rate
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
    
    if args.FIVE_CLASS_TASK:
        print("Executing 5 Classification Task...")
        train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
            args.datafile_path, args.name_trainfile, args.name_devfile, 
            args.name_testfile, args.char_data, text_field, label_field)
    else:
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


def main():
    argparser = argparse.ArgumentParser(description='Transformer Comparison')
    argparser.add_argument('--config_file', default='./Config/config.cfg', type=str, help='config file')
    argparser.add_argument('--epochs', default=15, type=int, help='training epochs')
    argparser.add_argument('--cuda', default=True, type=lambda x: (str(x).lower() == 'true'), help='use cuda')
    argparser.add_argument('--batch_size', default=32, type=int, help='batch size')
    args_cmd = argparser.parse_args()
    
    print("="*60)
    print("Starting Comparison Experiment: BiLSTM vs Transformer vs CNN+Transformer")
    print("="*60)
    
    config = configurable.Configurable(config_file=args_cmd.config_file)
    args = Args(config, args_cmd)
    
    print(f"Device: {'CUDA' if args.cuda else 'CPU'}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    
    train_iter, dev_iter, test_iter = load_data(args)
    load_embedding(args)
    
    results = {}
    
    print("\n" + "="*60)
    print("Training BiLSTM...")
    print("="*60)
    bilstm_model = BiLSTM(args)
    bilstm_result = train_model(train_iter, dev_iter, test_iter, bilstm_model, args, "BiLSTM")
    results["BiLSTM"] = bilstm_result
    del bilstm_model
    torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("Training Transformer...")
    print("="*60)
    transformer_model = Transformer_Text(args)
    transformer_result = train_model(train_iter, dev_iter, test_iter, transformer_model, args, "Transformer")
    results["Transformer"] = transformer_result
    del transformer_model
    torch.cuda.empty_cache()
    
    print("\n" + "="*60)
    print("Training CNN+Transformer...")
    print("="*60)
    cnn_transformer_model = CNN_Transformer(args)
    cnn_transformer_result = train_model(train_iter, dev_iter, test_iter, cnn_transformer_model, args, "CNN+Transformer")
    results["CNN+Transformer"] = cnn_transformer_result
    del cnn_transformer_model
    torch.cuda.empty_cache()
    
    compare_results(results)

if __name__ == "__main__":
    main()
