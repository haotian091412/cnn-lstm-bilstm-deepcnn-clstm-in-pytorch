# coding=utf-8
# @Author : Model Interpretability API
# @File : api_server.py
# @Description : Flask API for model interpretability with gradient-based explanations

import os
import re
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from flask import Flask, request, jsonify
from flask_cors import CORS
import configparser
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Config.config import Configurable
from models.model_CNN import CNN_Text
from models.model_BiLSTM import BiLSTM
from models.model_BiGRU import BiGRU
from models.model_LSTM import LSTM
from models.model_GRU import GRU
from DataUtils.Common import seed_num, pad, unk

torch.manual_seed(seed_num)
np.random.seed(seed_num)

app = Flask(__name__)
CORS(app)

class ModelInterpreter:
    def __init__(self, config_path="./Config/config.cfg"):
        self.config = Configurable(config_file=config_path)
        self.models = {}
        self.text_field = None
        self.label_field = None
        self.word2idx = None
        self.idx2word = None
        self.device = torch.device('cuda' if torch.cuda.is_available() and self.config.cuda else 'cpu')
        
    def clean_str(self, string):
        string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)
        string = re.sub(r"\'s", " \'s", string)
        string = re.sub(r"\'ve", " \'ve", string)
        string = re.sub(r"n\'t", " n\'t", string)
        string = re.sub(r"\'re", " \'re", string)
        string = re.sub(r"\'d", " \'d", string)
        string = re.sub(r"\'ll", " \'ll", string)
        string = re.sub(r",", " , ", string)
        string = re.sub(r"!", " ! ", string)
        string = re.sub(r"\(", " \( ", string)
        string = re.sub(r"\)", " \) ", string)
        string = re.sub(r"\?", " \? ", string)
        string = re.sub(r"\s{2,}", " ", string)
        return string.strip().lower()
    
    def build_vocab_from_data(self):
        from torchtext import data
        from DataLoader import mydatasets_self_two
        
        text_field = data.Field(lower=True)
        label_field = data.Field(sequential=False)
        
        train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
            self.config.datafile_path, 
            self.config.name_trainfile, 
            self.config.name_devfile, 
            self.config.name_testfile, 
            self.config.char_data, 
            text_field, 
            label_field
        )
        
        text_field.build_vocab(train_data.text, min_freq=self.config.min_freq)
        label_field.build_vocab(train_data.label)
        
        self.text_field = text_field
        self.label_field = label_field
        self.word2idx = text_field.vocab.stoi
        self.idx2word = text_field.vocab.itos
        
        self.config.embed_num = len(text_field.vocab)
        self.config.class_num = len(label_field.vocab) - 1
        self.config.paddingId = text_field.vocab.stoi[pad]
        self.config.unkId = text_field.vocab.stoi[unk]
        
        return text_field, label_field
    
    def load_pretrained_embedding(self):
        from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
        
        if self.config.word_Embedding:
            path = self.config.word_Embedding_Path
            paddingkey = pad
            pretrain_embed = load_pretrained_emb_avg(
                path=path, 
                text_field_words_dict=self.text_field.vocab.itos,
                pad=paddingkey
            )
            self.config.pretrained_weight = pretrain_embed
    
    def load_model(self, model_name, model_path=None):
        if model_name == 'CNN':
            self.config.CNN = True
            self.config.BiLSTM = False
            self.config.BiGRU = False
            model = CNN_Text(self.config)
        elif model_name == 'BiLSTM':
            self.config.CNN = False
            self.config.BiLSTM = True
            self.config.BiGRU = False
            model = BiLSTM(self.config)
        elif model_name == 'BiGRU':
            self.config.CNN = False
            self.config.BiLSTM = False
            self.config.BiGRU = True
            model = BiGRU(self.config)
        elif model_name == 'LSTM':
            self.config.LSTM = True
            model = LSTM(self.config)
        elif model_name == 'GRU':
            self.config.GRU = True
            model = GRU(self.config)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        if model_path and os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=self.device))
        
        model = model.to(self.device)
        model.eval()
        self.models[model_name] = model
        return model
    
    def text_to_tensor(self, text):
        words = self.clean_str(text).split()
        indices = [self.word2idx.get(w, self.config.unkId) for w in words]
        tensor = torch.LongTensor(indices).unsqueeze(1).to(self.device)
        return tensor, words
    
    def predict(self, model_name, text):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not loaded")
        
        model = self.models[model_name]
        tensor, words = self.text_to_tensor(text)
        
        with torch.no_grad():
            logit = model(tensor)
            probs = F.softmax(logit, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()
        
        label_map = {0: 'negative', 1: 'positive'} if self.config.TWO_CLASS_TASK else \
                    {0: 'very negative', 1: 'negative', 2: 'neutral', 3: 'positive', 4: 'very positive'}
        
        return {
            'prediction': pred,
            'prediction_label': label_map.get(pred, str(pred)),
            'confidence': confidence,
            'probabilities': probs[0].cpu().numpy().tolist(),
            'words': words
        }
    
    def gradient_explanation(self, model_name, text, target_class=None):
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not loaded")
        
        model = self.models[model_name]
        tensor, words = self.text_to_tensor(text)
        
        model.eval()
        tensor_var = Variable(tensor, requires_grad=True)
        
        logit = model(tensor_var)
        
        if target_class is None:
            target_class = torch.argmax(logit, dim=1).item()
        
        target = logit[0, target_class]
        model.zero_grad()
        target.backward(retain_graph=True)
        
        if hasattr(model, 'embed'):
            embed_grad = model.embed.weight.grad[tensor_var.squeeze(1)]
            importance = torch.norm(embed_grad, dim=1).cpu().detach().numpy()
        else:
            importance = np.ones(len(words))
        
        importance = importance / (importance.sum() + 1e-10)
        
        probs = F.softmax(logit, dim=1)
        confidence = probs[0][target_class].item()
        
        label_map = {0: 'negative', 1: 'positive'} if self.config.TWO_CLASS_TASK else \
                    {0: 'very negative', 1: 'negative', 2: 'neutral', 3: 'positive', 4: 'very positive'}
        
        word_importances = []
        for word, imp in zip(words, importance):
            word_importances.append({
                'word': word,
                'importance': float(imp),
                'normalized_importance': float(imp)
            })
        
        return {
            'model': model_name,
            'text': text,
            'words': words,
            'prediction': target_class,
            'prediction_label': label_map.get(target_class, str(target_class)),
            'confidence': confidence,
            'word_importances': word_importances,
            'max_importance': float(importance.max()) if len(importance) > 0 else 0,
            'min_importance': float(importance.min()) if len(importance) > 0 else 0
        }
    
    def compare_models(self, text, model_names=None):
        if model_names is None:
            model_names = list(self.models.keys())
        
        results = []
        for model_name in model_names:
            if model_name in self.models:
                exp = self.gradient_explanation(model_name, text)
                results.append(exp)
        
        return results


interpreter = None

def init_interpreter():
    global interpreter
    interpreter = ModelInterpreter()
    interpreter.build_vocab_from_data()
    interpreter.load_pretrained_embedding()
    
    for model_name in ['CNN', 'BiLSTM', 'BiGRU']:
        try:
            interpreter.load_model(model_name)
            print(f"Loaded model: {model_name}")
        except Exception as e:
            print(f"Warning: Could not load model {model_name}: {e}")

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'models_loaded': list(interpreter.models.keys()) if interpreter else []})

@app.route('/api/models', methods=['GET'])
def get_models():
    available_models = ['CNN', 'BiLSTM', 'BiGRU', 'LSTM', 'GRU']
    loaded_models = list(interpreter.models.keys()) if interpreter else []
    
    return jsonify({
        'available_models': available_models,
        'loaded_models': loaded_models
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    model_name = data.get('model', 'CNN')
    
    if not text:
        return jsonify({'error': 'Text is required'}), 400
    
    try:
        result = interpreter.predict(model_name, text)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/explain', methods=['POST'])
def explain():
    data = request.json
    text = data.get('text', '')
    model_name = data.get('model', 'CNN')
    target_class = data.get('target_class', None)
    
    if not text:
        return jsonify({'error': 'Text is required'}), 400
    
    try:
        result = interpreter.gradient_explanation(model_name, text, target_class)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/compare', methods=['POST'])
def compare():
    data = request.json
    text = data.get('text', '')
    model_names = data.get('models', None)
    
    if not text:
        return jsonify({'error': 'Text is required'}), 400
    
    try:
        results = interpreter.compare_models(text, model_names)
        return jsonify({'comparisons': results})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sample-texts', methods=['GET'])
def sample_texts():
    samples = [
        {
            'text': "This movie is absolutely wonderful with amazing performances and a great storyline.",
            'expected': 'positive'
        },
        {
            'text': "I found this film to be quite boring and the acting was terrible.",
            'expected': 'negative'
        },
        {
            'text': "The special effects were stunning but the plot was confusing at times.",
            'expected': 'neutral'
        },
        {
            'text': "A masterpiece of modern cinema with breathtaking visuals and emotional depth.",
            'expected': 'positive'
        },
        {
            'text': "Unfortunately, this sequel fails to live up to the original in every way.",
            'expected': 'negative'
        }
    ]
    return jsonify({'samples': samples})

if __name__ == '__main__':
    print("Initializing model interpreter...")
    init_interpreter()
    print("Starting Flask server on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)
