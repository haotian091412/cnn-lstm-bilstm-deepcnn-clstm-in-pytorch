# coding=utf-8
# @Author : bamtercelboo
# @Datetime : 2018/07/19 22:35
# @File : mydatasets.py
# @Last Modify Time : 2026/04/16
# @Contact : bamtercelboo@{gmail.com, 163.com}

import re
import os
from torchtext import data
import random
import torch
from DataUtils.Common import seed_num

torch.manual_seed(seed_num)
random.seed(seed_num)


def clean_str(string):
    """
    Tokenization/string cleaning for all datasets except for SST.
    Original taken from https://github.com/yoonkim/CNN_sentence/blob/master/process_data.py
    """
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
    string = re.sub(r"\'s", " \'s", string)
    string = re.sub(r"\'ve", " \'ve", string)
    string = re.sub(r"n\'t", " n\'t", string)
    string = re.sub(r"\'re", " \'re", string)
    string = re.sub(r"\'d", " \'d", string)
    string = re.sub(r"\'ll", " \'ll", string)
    string = re.sub(r",", " , ", string)
    string = re.sub(r"!", " ! ", string)
    string = re.sub(r"\(", " ( ", string)
    string = re.sub(r"\)", " ) ", string)
    string = re.sub(r"\?", " ? ", string)
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip()


class LabelMapper:
    TWO_CLASS = {
        '0': 'negative',
        '1': 'negative',
        '3': 'positive',
        '4': 'positive'
    }
    
    FIVE_CLASS = {
        '0': 'very negative',
        '1': 'negative',
        '2': 'neutral',
        '3': 'positive',
        '4': 'very positive'
    }
    
    @staticmethod
    def get_label(flag, num_classes=2):
        if num_classes == 2:
            return LabelMapper.TWO_CLASS.get(flag, 'negative')
        else:
            return LabelMapper.FIVE_CLASS.get(flag, 'neutral')


class MR(data.Dataset):
    @staticmethod
    def sort_key(ex):
        return len(ex.text)

    def __init__(self, text_field, label_field, path=None, file=None, examples=None, 
                 char_data=None, num_classes=2, **kwargs):
        """
        Create an MR dataset instance given a path and fields.
        
        Arguments:
            text_field: The field that will be used for text data.
            label_field: The field that will be used for label data.
            path: Path to the data directory.
            file: Name of the data file.
            examples: The examples contain all the data.
            char_data: Whether to use character level data.
            num_classes: Number of classes (2 for binary, 5 for fine-grained).
            Remaining keyword arguments: Passed to the constructor of data.Dataset.
        """
        text_field.preprocessing = data.Pipeline(clean_str)
        fields = [('text', text_field), ('label', label_field)]

        if examples is None:
            file_path = None if os.path.join(path, file) is None else os.path.join(path, file)
            examples = []
            
            if num_classes == 2:
                count_negative, count_positive = 0, 0
            else:
                counts = {'0': 0, '1': 0, '2': 0, '3': 0, '4': 0}
            
            with open(file_path, encoding='utf-8') as f:
                for line in f:
                    sentence, flag = line.strip().split(' ||| ')
                    
                    if char_data:
                        sentence = sentence.split(" ")
                        sentence = self.char_data(sentence)
                    
                    sentence = clean_str(sentence)
                    label = LabelMapper.get_label(flag, num_classes)
                    
                    if num_classes == 2:
                        if label == 'negative':
                            count_negative += 1
                        else:
                            count_positive += 1
                    else:
                        counts[flag] += 1
                    
                    examples += [data.Example.fromlist([sentence, label], fields=fields)]
            
            if num_classes == 2:
                print(f"negative: {count_negative}, positive: {count_positive}")
            else:
                print(f"very negative: {counts['0']}, negative: {counts['1']}, "
                      f"neutral: {counts['2']}, positive: {counts['3']}, very positive: {counts['4']}")
        
        super(MR, self).__init__(examples, fields, **kwargs)

    def char_data(self, word_list):
        chars = []
        for word in word_list:
            for char in word:
                chars.append(char)
        return chars

    @classmethod
    def splits(cls, path, train, dev, test, char_data, text_field, label_field, 
               num_classes=2, dev_ratio=.1, shuffle=True, root='.', **kwargs):
        """
        Create dataset objects for splits of the MR dataset.
        
        Arguments:
            path: Path to the data directory.
            train: Filename of the train data.
            dev: Filename of the dev data.
            test: Filename of the test data.
            char_data: Whether to use character level data.
            text_field: The field that will be used for the sentence.
            label_field: The field that will be used for label data.
            num_classes: Number of classes (2 or 5).
            dev_ratio: The ratio that will be used to get split validation dataset.
            shuffle: Whether to shuffle the data before split.
            root: The root directory.
            Remaining keyword arguments: Passed to the splits method of Dataset.
        """
        print(f"Loading data from:")
        print(f"  Train: {path}{train}")
        print(f"  Dev:   {path}{dev}")
        print(f"  Test:  {path}{test}")
        
        examples_train = cls(text_field, label_field, path=path, file=train, 
                              char_data=char_data, num_classes=num_classes, **kwargs).examples
        examples_dev = cls(text_field, label_field, path=path, file=dev, 
                            char_data=char_data, num_classes=num_classes, **kwargs).examples
        examples_test = cls(text_field, label_field, path=path, file=test, 
                             char_data=char_data, num_classes=num_classes, **kwargs).examples
        
        if shuffle:
            print("Shuffling data examples...")
            random.shuffle(examples_train)
            random.shuffle(examples_dev)
            random.shuffle(examples_test)

        return (cls(text_field, label_field, examples=examples_train),
                cls(text_field, label_field, examples=examples_dev),
                cls(text_field, label_field, examples=examples_test))


def load_data_splits(path, train_file, dev_file, test_file, char_data, 
                      text_field, label_field, num_classes=2, shuffle=True, **kwargs):
    """
    Unified function to load data splits for either 2-class or 5-class classification.
    
    Args:
        path: Data directory path
        train_file: Training data filename
        dev_file: Development data filename
        test_file: Test data filename
        char_data: Boolean for character-level data
        text_field: Torchtext Field for text
        label_field: Torchtext Field for labels
        num_classes: 2 for binary, 5 for fine-grained
        shuffle: Whether to shuffle data
        **kwargs: Additional arguments
    
    Returns:
        train_data, dev_data, test_data: Dataset splits
    """
    return MR.splits(
        path=path,
        train=train_file,
        dev=dev_file,
        test=test_file,
        char_data=char_data,
        text_field=text_field,
        label_field=label_field,
        num_classes=num_classes,
        shuffle=shuffle,
        **kwargs
    )
