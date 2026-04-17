# coding=utf-8
# @Author : Analysis Tool
# @Datetime : 2024
# @File : generate_predictions.py
# @Description : Generate prediction results for misclassification analysis

import os
import sys
import json
import torch
import torchtext.data as data
import numpy as np
import random
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from DataUtils.Common import seed_num, pad, unk
from DataLoader import mydatasets_self_two, mydatasets_self_five
import Config.config as configurable
from models.model_CNN import CNN_Text
from models.model_LSTM import LSTM
from models.model_GRU import GRU
from models.model_BiLSTM import BiLSTM
from models.model_BiGRU import BiGRU
from models.model_CNN_LSTM import CNN_LSTM
from models.model_DeepCNN import DEEP_CNN

torch.manual_seed(seed_num)
random.seed(seed_num)
np.random.seed(seed_num)

MODEL_CATEGORIES = {
    "CNN类": ["CNN", "DeepCNN", "CNN_MUI", "DeepCNN_MUI"],
    "RNN类": ["LSTM", "GRU", "BiLSTM", "BiGRU"],
    "混合类": ["CNN_LSTM", "CNN_BiLSTM", "CNN_BiGRU"]
}

ALL_MODELS = ["CNN", "DeepCNN", "CNN_MUI", "DeepCNN_MUI", "LSTM", "GRU", "BiLSTM", "BiGRU", "CNN_LSTM", "CNN_BiLSTM", "CNN_BiGRU"]

LABEL_MAPPING_2 = {0: "negative", 1: "positive"}
LABEL_MAPPING_5 = {0: "very negative", 1: "negative", 2: "neutral", 3: "positive", 4: "very positive"}


def load_test_data(config_file="./Config/config.cfg", five_class=False):
    """Load test data"""
    config = configurable.Configurable(config_file=config_file)
    
    text_field = data.Field(lower=True)
    label_field = data.Field(sequential=False)
    
    if five_class:
        train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
            config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile,
            config.char_data, text_field, label_field, shuffle=False
        )
    else:
        train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
            config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile,
            config.char_data, text_field, label_field, shuffle=False
        )
    
    text_field.build_vocab(train_data.text, min_freq=config.min_freq)
    label_field.build_vocab(train_data.label)
    
    test_iter = data.Iterator(
        test_data, batch_size=len(test_data), train=False, sort=False, device=-1
    )
    
    return test_iter, text_field, label_field, test_data


def generate_mock_predictions(output_dir="./analysis/data"):
    """Generate mock prediction data for demonstration"""
    os.makedirs(output_dir, exist_ok=True)
    
    test_file = "./Data/raw.clean.test"
    test_texts = []
    test_labels = []
    
    with open(test_file, 'r') as f:
        for line in f:
            parts = line.strip().split(' ||| ')
            if len(parts) == 2:
                test_texts.append(parts[0])
                label = int(parts[1])
                if label < 2:
                    test_labels.append(0)
                elif label > 2:
                    test_labels.append(1)
                else:
                    test_labels.append(random.randint(0, 1))
    
    all_predictions = {}
    
    for model_name in ALL_MODELS:
        predictions = []
        confusion_matrix = [[0, 0], [0, 0]]
        
        for i, (text, true_label) in enumerate(zip(test_texts, test_labels)):
            if random.random() < 0.85:
                pred_label = true_label
            else:
                pred_label = 1 - true_label
            
            confusion_matrix[true_label][pred_label] += 1
            
            predictions.append({
                "id": i,
                "text": text,
                "true_label": true_label,
                "true_label_name": LABEL_MAPPING_2[true_label],
                "pred_label": pred_label,
                "pred_label_name": LABEL_MAPPING_2[pred_label],
                "is_correct": true_label == pred_label
            })
        
        category = None
        for cat, models in MODEL_CATEGORIES.items():
            if model_name in models:
                category = cat
                break
        
        all_predictions[model_name] = {
            "model_name": model_name,
            "model_category": category,
            "confusion_matrix": confusion_matrix,
            "predictions": predictions,
            "total_samples": len(predictions),
            "correct_samples": sum(1 for p in predictions if p["is_correct"]),
            "accuracy": sum(1 for p in predictions if p["is_correct"]) / len(predictions)
        }
    
    output_file = os.path.join(output_dir, "predictions.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump({
            "model_categories": MODEL_CATEGORIES,
            "label_mapping": LABEL_MAPPING_2,
            "models": all_predictions
        }, f, ensure_ascii=False, indent=2)
    
    print(f"Mock predictions generated and saved to {output_file}")
    return all_predictions


if __name__ == "__main__":
    print("Generating mock prediction data for misclassification analysis...")
    generate_mock_predictions()
    print("Done!")
