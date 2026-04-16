# -*- coding: utf-8 -*-
"""
测试数据加载和基本模型
"""

import os
import sys
import torch
import torch.nn.functional as F
from torchtext import data
from torch.autograd import Variable

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from DataLoader import mydatasets_self_five
from Config import config

config = config.Config()

def test_data_loading():
    print("Testing data loading...")
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
        path="",
        train="./Data/raw.clean.train",
        dev="./Data/raw.clean.dev",
        test="./Data/raw.clean.test",
        char_data=config.char_data,
        text_field=text_field,
        label_field=label_field
    )
    
    print(f"Train samples: {len(train_data)}")
    print(f"Dev samples: {len(dev_data)}")
    print(f"Test samples: {len(test_data)}")
    
    text_field.build_vocab(train_data, min_freq=config.min_freq)
    label_field.build_vocab(train_data)
    
    print(f"Vocab size: {len(text_field.vocab)}")
    print(f"Number of classes: {len(label_field.vocab)}")
    print(f"Label vocab: {label_field.vocab.itos}")
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(4, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    print("\nChecking batch shape...")
    for batch in train_iter:
        feature, target = batch.text, batch.label
        print(f"Feature shape: {feature.shape}")
        print(f"Target shape: {target.shape}")
        print(f"Feature (seq_length, batch_size): {feature.shape}")
        print(f"Feature transposed (batch_size, seq_length): {feature.t().shape}")
        break
    
    return train_iter, dev_iter, test_iter, text_field, label_field

def test_cnn_model(text_field):
    print("\nTesting CNN model...")
    from models.model_CNN import CNN_Text
    
    class Args:
        embed_num = len(text_field.vocab)
        embed_dim = 100
        class_num = 5
        kernel_num = 100
        kernel_sizes = [3, 4, 5]
        dropout = 0.5
        dropout_embed = 0.2
        max_norm = None
        batch_normalizations = False
        paddingId = text_field.vocab.stoi['<pad>']
        word_Embedding = False
    
    args = Args()
    model = CNN_Text(args)
    print(f"CNN model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    test_input = Variable(torch.LongTensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]).t()  # (5, 2) -> (seq_length, batch_size)
    print(f"Input shape (seq_first): {test_input.shape}")
    
    test_input_transposed = test_input.t()  # (2, 5) -> (batch_size, seq_length)
    print(f"Input shape (batch_first): {test_input_transposed.shape}")
    
    try:
        output = model(test_input_transposed)
        print(f"CNN output shape: {output.shape}")
        print(f"CNN model works!")
    except Exception as e:
        print(f"CNN model error: {e}")
        import traceback
        traceback.print_exc()
    
    return model

def test_lstm_model(text_field):
    print("\nTesting LSTM model...")
    from models.model_LSTM import LSTM_Text
    
    class Args:
        embed_num = len(text_field.vocab)
        embed_dim = 100
        class_num = 5
        lstm_hidden_dim = 100
        lstm_num_layers = 1
        bidirectional = False
        dropout = 0.5
        dropout_embed = 0.2
        linear_hidden_size = 100
        paddingId = text_field.vocab.stoi['<pad>']
        word_Embedding = False
    
    args = Args()
    model = LSTM_Text(args)
    print(f"LSTM model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    test_input = Variable(torch.LongTensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]).t()  # (5, 2) -> (seq_length, batch_size)
    print(f"Input shape (seq_first): {test_input.shape}")
    
    try:
        output = model(test_input)
        print(f"LSTM output shape: {output.shape}")
        print(f"LSTM model works!")
    except Exception as e:
        print(f"LSTM model error: {e}")
        import traceback
        traceback.print_exc()
    
    return model

def test_parallel_model(text_field, model_name):
    print(f"\nTesting {model_name} model...")
    
    if model_name == 'CNN_LSTM':
        from models.model_CNN_LSTM import CNN_LSTM
        ModelClass = CNN_LSTM
    elif model_name == 'CNN_BiLSTM':
        from models.model_CNN_BiLSTM import CNN_BiLSTM
        ModelClass = CNN_BiLSTM
    else:
        print(f"Unknown model: {model_name}")
        return None
    
    class Args:
        embed_num = len(text_field.vocab)
        embed_dim = 100
        class_num = 5
        lstm_hidden_dim = 100
        lstm_num_layers = 1
        bidirectional = True if 'Bi' in model_name else False
        kernel_num = 100
        kernel_sizes = [3, 4, 5]
        dropout = 0.5
        dropout_embed = 0.2
        linear_hidden_size = 100
        paddingId = text_field.vocab.stoi['<pad>']
        word_Embedding = False
    
    args = Args()
    model = ModelClass(args)
    print(f"{model_name} model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    test_input = Variable(torch.LongTensor([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]]).t()
    print(f"Input shape (seq_first): {test_input.shape}")
    
    try:
        output = model(test_input)
        print(f"{model_name} output shape: {output.shape}")
        print(f"{model_name} model works!")
    except Exception as e:
        print(f"{model_name} model error: {e}")
        import traceback
        traceback.print_exc()
    
    return model

def test_serial_model(text_field, model_name):
    print(f"\nTesting {model_name} model...")
    
    if model_name == 'CNN_LSTM_Serial':
        from models.model_CNN_LSTM_Serial import CNN_LSTM_Serial
        ModelClass = CNN_LSTM_Serial
    elif model_name == 'LSTM_CNN_Serial':
        from models.model_LSTM_CNN_Serial import LSTM_CNN_Serial
        ModelClass = LSTM_CNN_Serial
    elif model_name == 'CNN_BiLSTM_Serial':
        from models.model_CNN_BiLSTM_Serial import CNN_BiLSTM_Serial
        ModelClass = CNN_BiLSTM_Serial
    elif model_name == 'BiLSTM_CNN_Serial':
        from models.model_BiLSTM_CNN_Serial import BiLSTM_CNN_Serial
        ModelClass = BiLSTM_CNN_Serial
    else:
        print(f"Unknown model: {model_name}")
        return None
    
    class Args:
        embed_num = len(text_field.vocab)
        embed_dim = 100
        class_num = 5
        lstm_hidden_dim = 100
        lstm_num_layers = 1
        bidirectional = True if 'Bi' in model_name else False
        kernel_num = 100
        kernel_sizes = [3, 4, 5]
        dropout = 0.5
        dropout_embed = 0.2
        linear_hidden_size = 100
        paddingId = text_field.vocab.stoi['<pad>']
        word_Embedding = False
    
    args = Args()
    try:
        model = ModelClass(args)
        print(f"{model_name} model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        
        test_input = Variable(torch.LongTensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 
                                [11, 12, 13, 14, 15, 16, 17, 18, 19, 20]]).t()
        print(f"Input shape (seq_first): {test_input.shape}")
        
        output = model(test_input)
        print(f"{model_name} output shape: {output.shape}")
        print(f"{model_name} model works!")
    except Exception as e:
        print(f"{model_name} model error: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    return model

if __name__ == "__main__":
    print("="*60)
    print("Testing Data Loading and Models")
    print("="*60)
    
    train_iter, dev_iter, test_iter, text_field, label_field = test_data_loading()
    
    test_cnn_model(text_field)
    test_lstm_model(text_field)
    
    test_parallel_model(text_field, 'CNN_LSTM')
    test_parallel_model(text_field, 'CNN_BiLSTM')
    
    test_serial_model(text_field, 'CNN_LSTM_Serial')
    test_serial_model(text_field, 'LSTM_CNN_Serial')
    test_serial_model(text_field, 'CNN_BiLSTM_Serial')
    test_serial_model(text_field, 'BiLSTM_CNN_Serial')
    
    print("\n" + "="*60)
    print("All tests completed!")
    print("="*60)
