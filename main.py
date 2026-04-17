# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : main.py
# @Last Modify Time : 2026/04/16
# @Contact : bamtercelboo@{gmail.com, 163.com}

import os
import argparse
import datetime
import Config.config as configurable
import torch
import torchtext.data as data
from models.model_CNN import CNN_Text
from models.model_HighWay_CNN import HighWay_CNN
from models.model_DeepCNN import DEEP_CNN
from models.model_LSTM import LSTM
from models.model_BiLSTM import BiLSTM
from models.model_CNN_LSTM import CNN_LSTM
from models.model_CLSTM import CLSTM
from models.model_GRU import GRU
from models.model_CBiLSTM import CBiLSTM
from models.model_CGRU import CGRU
from models.model_CNN_BiLSTM import CNN_BiLSTM
from models.model_BiGRU import BiGRU
from models.model_CNN_BiGRU import CNN_BiGRU
from models.model_CNN_MUI import CNN_MUI
from models.model_DeepCNN_MUI import DEEP_CNN_MUI
from models.model_BiLSTM_1 import BiLSTM_1
from models.model_HighWay_BiLSTM_1 import HighWay_BiLSTM_1
import trainer
from DataLoader.mydatasets import MR, load_data_splits
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
import multiprocessing as mu
import shutil
import numpy as np
import random

from DataUtils.Common import seed_num, pad, unk

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed_num)
    torch.cuda.manual_seed_all(seed_num)


MODEL_REGISTRY = {
    'CNN': CNN_Text,
    'HighWay_CNN': HighWay_CNN,
    'DEEP_CNN': DEEP_CNN,
    'DEEP_CNN_MUI': DEEP_CNN_MUI,
    'LSTM': LSTM,
    'GRU': GRU,
    'BiLSTM': BiLSTM,
    'BiLSTM_1': BiLSTM_1,
    'HighWay_BiLSTM_1': HighWay_BiLSTM_1,
    'CNN_LSTM': CNN_LSTM,
    'CLSTM': CLSTM,
    'CBiLSTM': CBiLSTM,
    'CGRU': CGRU,
    'CNN_BiLSTM': CNN_BiLSTM,
    'BiGRU': BiGRU,
    'CNN_BiGRU': CNN_BiGRU,
    'CNN_MUI': CNN_MUI,
}

MODEL_FILES = {
    'CNN': './models/model_CNN.py',
    'HighWay_CNN': './models/model_HighWay_CNN.py',
    'DEEP_CNN': './models/model_DeepCNN.py',
    'DEEP_CNN_MUI': './models/model_DeepCNN_MUI.py',
    'LSTM': './models/model_LSTM.py',
    'GRU': './models/model_GRU.py',
    'BiLSTM': './models/model_BiLSTM.py',
    'BiLSTM_1': './models/model_BiLSTM_1.py',
    'HighWay_BiLSTM_1': './models/model_HighWay_BiLSTM_1.py',
    'CNN_LSTM': './models/model_CNN_LSTM.py',
    'CLSTM': './models/model_CLSTM.py',
    'CBiLSTM': './models/model_CBiLSTM.py',
    'CGRU': './models/model_CGRU.py',
    'CNN_BiLSTM': './models/model_CNN_BiLSTM.py',
    'BiGRU': './models/model_BiGRU.py',
    'CNN_BiGRU': './models/model_CNN_BiGRU.py',
    'CNN_MUI': './models/model_CNN_MUI.py',
}


def get_active_model_name(config):
    model_flags = [
        ('CNN', config.CNN),
        ('HighWay_CNN', config.HighWay_CNN),
        ('DEEP_CNN', config.DEEP_CNN),
        ('DEEP_CNN_MUI', config.DEEP_CNN_MUI),
        ('LSTM', config.LSTM),
        ('GRU', config.GRU),
        ('BiLSTM', config.BiLSTM),
        ('BiLSTM_1', config.BiLSTM_1),
        ('HighWay_BiLSTM_1', config.HighWay_BiLSTM_1),
        ('CNN_LSTM', config.CNN_LSTM),
        ('CLSTM', config.CLSTM),
        ('CBiLSTM', config.CBiLSTM),
        ('CGRU', config.CGRU),
        ('CNN_BiLSTM', config.CNN_BiLSTM),
        ('BiGRU', config.BiGRU),
        ('CNN_BiGRU', config.CNN_BiGRU),
        ('CNN_MUI', config.CNN_MUI),
    ]
    
    for name, flag in model_flags:
        if flag:
            return name
    return None


def load_data(config, text_field, label_field, static_text_field=None, static_label_field=None):
    num_classes = 5 if config.FIVE_CLASS_TASK else 2
    
    if config.CNN_MUI or config.DEEP_CNN_MUI:
        if static_text_field is None or static_label_field is None:
            raise ValueError("Static fields required for MUI models")
        
        train_data, dev_data, test_data = load_data_splits(
            path=config.datafile_path,
            train_file=config.name_trainfile,
            dev_file=config.name_devfile,
            test_file=config.name_testfile,
            char_data=config.char_data,
            text_field=text_field,
            label_field=label_field,
            num_classes=num_classes,
            shuffle=config.shuffle
        )
        
        static_train_data, static_dev_data, static_test_data = load_data_splits(
            path=config.datafile_path,
            train_file=config.name_trainfile,
            dev_file=config.name_devfile,
            test_file=config.name_testfile,
            char_data=config.char_data,
            text_field=static_text_field,
            label_field=static_label_field,
            num_classes=num_classes,
            shuffle=config.shuffle
        )
        
        print(f"len(train_data) {len(train_data)}")
        print(f"len(static_train_data) {len(static_train_data)}")
        
        text_field.build_vocab(train_data, min_freq=config.min_freq)
        label_field.build_vocab(train_data)
        static_text_field.build_vocab(static_train_data, static_dev_data, static_test_data, min_freq=config.min_freq)
        static_label_field.build_vocab(static_train_data, static_dev_data, static_test_data)
    else:
        train_data, dev_data, test_data = load_data_splits(
            path=config.datafile_path,
            train_file=config.name_trainfile,
            dev_file=config.name_devfile,
            test_file=config.name_testfile,
            char_data=config.char_data,
            text_field=text_field,
            label_field=label_field,
            num_classes=num_classes,
            shuffle=config.shuffle
        )
        
        print(f"len(train_data) {len(train_data)}")
        text_field.build_vocab(train_data.text, min_freq=config.min_freq)
        label_field.build_vocab(train_data.label)
    
    train_iter, dev_iter, test_iter = data.Iterator.splits(
        (train_data, dev_data, test_data),
        batch_sizes=(config.batch_size, len(dev_data), len(test_data)),
        device=-1,
        repeat=False,
        shuffle=config.epochs_shuffle,
        sort=False
    )
    
    return train_iter, dev_iter, test_iter


def load_preEmbedding(config):
    static_pretrain_embed = None
    pretrain_embed = None
    
    if config.word_Embedding:
        print(f"word_Embedding_Path {config.word_Embedding_Path}")
        print("loading pretrain embedding...")
        
        paddingkey = pad
        pretrain_embed = load_pretrained_emb_avg(
            path=config.word_Embedding_Path,
            text_field_words_dict=config.text_field.vocab.itos,
            pad=paddingkey
        )
        
        if config.CNN_MUI or config.DEEP_CNN_MUI:
            static_pretrain_embed = load_pretrained_emb_avg(
                path=config.word_Embedding_Path,
                text_field_words_dict=config.static_text_field.vocab.itos,
                pad=paddingkey
            )
        
        config.pretrained_weight = pretrain_embed
        if config.CNN_MUI or config.DEEP_CNN_MUI:
            config.pretrained_weight_static = static_pretrain_embed
        
        print("pretrain embedding load finished!")


def define_dict(config):
    print("use torchtext to define word dict...")
    config.text_field = data.Field(lower=True)
    config.label_field = data.Field(sequential=False)
    config.static_text_field = data.Field(lower=True)
    config.static_label_field = data.Field(sequential=False)
    print("use torchtext to define word dict finished.")


def save_arguments(config):
    shutil.copytree("./Config", f"./snapshot/{config.mulu}/Config")


def update_arguments(config):
    config.lr = config.learning_rate
    config.init_weight_decay = config.weight_decay
    config.init_clip_max_norm = config.clip_max_norm
    config.embed_num = len(config.text_field.vocab)
    config.class_num = len(config.label_field.vocab) - 1
    config.paddingId = config.text_field.vocab.stoi[pad]
    config.unkId = config.text_field.vocab.stoi[unk]
    
    if config.CNN_MUI or config.DEEP_CNN_MUI:
        config.embed_num_mui = len(config.static_text_field.vocab)
        config.paddingId_mui = config.static_text_field.vocab.stoi[pad]
        config.unkId_mui = config.static_text_field.vocab.stoi[unk]
    
    print(config.kernel_sizes)
    
    mulu = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    config.mulu = mulu
    config.save_dir = os.path.join(config.save_dir, config.mulu)
    
    if not os.path.isdir(config.save_dir):
        os.makedirs(config.save_dir)


def load_model(config):
    model_name = get_active_model_name(config)
    
    if model_name is None:
        raise ValueError("No model specified in config!")
    
    if config.snapshot is None:
        print(f"Loading {model_name} model...")
        model_class = MODEL_REGISTRY[model_name]
        model = model_class(config)
        
        model_file = MODEL_FILES.get(model_name)
        if model_file and os.path.exists(model_file):
            shutil.copy(model_file, f"./snapshot/{config.mulu}")
        
        print(model)
    else:
        print(f'\nLoading model from [{config.snapshot}]...')
        try:
            checkpoint = torch.load(config.snapshot)
            if 'model_state_dict' in checkpoint:
                model_class = MODEL_REGISTRY.get(model_name)
                if model_class:
                    model = model_class(config)
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model = checkpoint
            else:
                model = checkpoint
        except Exception as e:
            print(f"Sorry, This snapshot doesn't exist. Error: {e}")
            exit()
    
    if config.cuda:
        model = model.cuda()
    
    return model, model_name


def start_train(model, model_name, train_iter, dev_iter, test_iter, config):
    if config.predict is not None:
        label = trainer.predict(config.predict, model, config.text_field, config.label_field, config)
        print(f'\n[Text]  {config.predict}[Label] {label}\n')
    elif config.test:
        try:
            print(test_iter)
            trainer.test_eval(test_iter, model, config)
        except Exception as e:
            print(f"\nSorry. The test dataset doesn't exist. Error: {e}\n")
    else:
        print(f"\n cpu_count \n{mu.cpu_count()}")
        torch.set_num_threads(config.num_threads)
        
        if os.path.exists("./Test_Result.txt"):
            os.remove("./Test_Result.txt")
        
        print(f"{model_name} training start...")
        metrics_history = trainer.train(
            train_iter, dev_iter, test_iter, model, config, model_name
        )
        
        resultlist = []
        if os.path.exists("./Test_Result.txt"):
            with open("./Test_Result.txt", 'r') as f:
                for line in f.readlines():
                    if line[:10] == "Evaluation":
                        resultlist.append(float(line[34:41]))
            
            if resultlist:
                result = sorted(resultlist)
                with open("./Test_Result.txt", "a") as f:
                    f.write(f"\nThe Best Result is : {result[len(result) - 1]}")
                    f.write("\n")
                
                shutil.copy("./Test_Result.txt", f"./snapshot/{config.mulu}/Test_Result.txt")
        
        return metrics_history


def main():
    define_dict(config)
    
    print(f"Executing {5 if config.FIVE_CLASS_TASK else 2} Classification Task...")
    
    train_iter, dev_iter, test_iter = load_data(
        config,
        config.text_field,
        config.label_field,
        config.static_text_field,
        config.static_label_field
    )
    
    load_preEmbedding(config)
    
    update_arguments(config)
    save_arguments(config)
    
    model, model_name = load_model(config)
    
    start_train(model, model_name, train_iter, dev_iter, test_iter, config)


if __name__ == "__main__":
    print(f"Process ID {os.getpid()}, Process Parent ID {os.getppid()}")
    
    parser = argparse.ArgumentParser(description="Neural Networks")
    parser.add_argument('--config_file', default="./Config/config.cfg")
    args = parser.parse_args()
    
    config = configurable.Configurable(config_file=args.config_file)
    
    if config.cuda:
        print("Using GPU To Train...")
        torch.backends.cudnn.deterministic = True
        print(f"torch.cuda.initial_seed {torch.cuda.initial_seed()}")
    
    main()
