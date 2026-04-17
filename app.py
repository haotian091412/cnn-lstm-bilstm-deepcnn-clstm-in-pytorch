# coding=utf-8
# @Author : Visualization System
# @Datetime : 2026/04/17
# @File : app.py
# @Description : Flask后端服务，提供Embedding可视化API

import os
import json
import torch
import numpy as np
from flask import Flask, render_template, jsonify, request, send_from_directory
from flask_cors import CORS
import torchtext.data as data
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import Config.config as configurable
from DataLoader import mydatasets_self_five, mydatasets_self_two
from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
from DataUtils.Common import pad, unk, seed_num

torch.manual_seed(seed_num)
np.random.seed(seed_num)

app = Flask(__name__)
CORS(app)

app.config['SECRET_KEY'] = 'embedding-visualization-secret-key'
app.config['STATIC_FOLDER'] = 'static'
app.config['TEMPLATES_FOLDER'] = 'templates'

MODEL_INFO = {
    'CNN': {
        'name': 'CNN',
        'description': 'Convolutional Neural Network for Text Classification',
        'config_flag': 'CNN'
    },
    'LSTM': {
        'name': 'LSTM',
        'description': 'Long Short-Term Memory Network',
        'config_flag': 'LSTM'
    },
    'BiLSTM': {
        'name': 'BiLSTM',
        'description': 'Bidirectional Long Short-Term Memory Network',
        'config_flag': 'BiLSTM'
    },
    'GRU': {
        'name': 'GRU',
        'description': 'Gated Recurrent Unit',
        'config_flag': 'GRU'
    },
    'BiGRU': {
        'name': 'BiGRU',
        'description': 'Bidirectional Gated Recurrent Unit',
        'config_flag': 'BiGRU'
    }
}

class EmbeddingVisualizer:
    def __init__(self):
        self.models = {}
        self.text_field = None
        self.label_field = None
        self.config = None
        self.train_data = None
        self.dev_data = None
        self.test_data = None
        
    def load_config(self, config_file='./Config/config.cfg'):
        import argparse
        parser = argparse.ArgumentParser(description="Neural Networks")
        parser.add_argument('--config_file', default=config_file)
        args = parser.parse_args()
        
        self.config = configurable.Configurable(config_file=args.config_file)
        if self.config.cuda and torch.cuda.is_available():
            self.device = torch.device('cuda')
            torch.cuda.manual_seed(seed_num)
            self.use_cuda = True
        else:
            self.device = torch.device('cpu')
            self.use_cuda = False
        
        return self.config
    
    def load_data(self):
        print("Loading data...")
        self.text_field = data.Field(lower=True)
        self.label_field = data.Field(sequential=False)
        
        if self.config.FIVE_CLASS_TASK:
            print("Loading 5-classification data...")
            self.train_data, self.dev_data, self.test_data = mydatasets_self_five.MR.splits(
                self.config.datafile_path, 
                self.config.name_trainfile, 
                self.config.name_devfile, 
                self.config.name_testfile,
                self.config.char_data,
                self.text_field, 
                self.label_field
            )
        else:
            print("Loading 2-classification data...")
            self.train_data, self.dev_data, self.test_data = mydatasets_self_two.MR.splits(
                self.config.datafile_path, 
                self.config.name_trainfile, 
                self.config.name_devfile, 
                self.config.name_testfile,
                self.config.char_data,
                self.text_field, 
                self.label_field
            )
        
        self.text_field.build_vocab(self.train_data.text, min_freq=self.config.min_freq)
        self.label_field.build_vocab(self.train_data.label)
        
        print(f"Vocabulary size: {len(self.text_field.vocab)}")
        print(f"Number of classes: {len(self.label_field.vocab) - 1}")
        
        self.config.embed_num = len(self.text_field.vocab)
        self.config.class_num = len(self.label_field.vocab) - 1
        self.config.paddingId = self.text_field.vocab.stoi[pad]
        self.config.unkId = self.text_field.vocab.stoi[unk]
        
        if self.config.word_Embedding:
            print("Loading pretrained embedding...")
            pretrain_embed = load_pretrained_emb_avg(
                path=self.config.word_Embedding_Path,
                text_field_words_dict=self.text_field.vocab.itos,
                pad=pad
            )
            self.config.pretrained_weight = pretrain_embed
        
        return self.train_data, self.dev_data, self.test_data
    
    def load_model(self, model_type='CNN', snapshot_path=None):
        print(f"Loading {model_type} model...")
        
        original_flags = {
            'CNN': self.config.CNN,
            'LSTM': self.config.LSTM,
            'BiLSTM': self.config.BiLSTM,
            'GRU': self.config.GRU,
            'BiGRU': self.config.BiGRU
        }
        
        for flag in original_flags:
            setattr(self.config._config, flag, False)
        
        model_info = MODEL_INFO.get(model_type, MODEL_INFO['CNN'])
        config_flag = model_info['config_flag']
        
        if hasattr(self.config, config_flag):
            setattr(self.config._config, config_flag, True)
        
        model = None
        try:
            if model_type == 'CNN':
                from models.model_CNN import CNN_Text
                model = CNN_Text(self.config)
            elif model_type == 'LSTM':
                from models.model_LSTM import LSTM
                model = LSTM(self.config)
            elif model_type == 'BiLSTM':
                from models.model_BiLSTM import BiLSTM
                model = BiLSTM(self.config)
            elif model_type == 'GRU':
                from models.model_GRU import GRU
                model = GRU(self.config)
            elif model_type == 'BiGRU':
                from models.model_BiGRU import BiGRU
                model = BiGRU(self.config)
            else:
                from models.model_CNN import CNN_Text
                model = CNN_Text(self.config)
            
            if snapshot_path and os.path.exists(snapshot_path):
                model.load_state_dict(torch.load(snapshot_path, map_location=self.device))
            
            model = model.to(self.device)
            model.eval()
            
            self.models[model_type] = model
            print(f"Successfully loaded {model_type} model")
            
        except Exception as e:
            print(f"Error loading {model_type} model: {e}")
            import traceback
            traceback.print_exc()
        
        for flag, value in original_flags.items():
            setattr(self.config._config, flag, value)
        
        return model
    
    def get_embedding(self, model_type, text, return_intermediate=True):
        if model_type not in self.models:
            model = self.load_model(model_type)
            if model is None:
                return None
        else:
            model = self.models[model_type]
        
        model.eval()
        
        tokens = self.text_field.preprocess(text)
        indices = [self.text_field.vocab.stoi.get(token, self.config.unkId) for token in tokens]
        tensor = torch.LongTensor(indices).unsqueeze(0).t().to(self.device)
        
        with torch.no_grad():
            if hasattr(model, 'embed'):
                embed = model.embed(tensor)
                if return_intermediate:
                    if hasattr(model, 'fc1'):
                        x = embed.unsqueeze(1)
                        conv_outs = []
                        for conv in model.convs1:
                            conv_out = torch.relu(conv(x)).squeeze(3)
                            pooled = torch.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
                            conv_outs.append(pooled)
                        if conv_outs:
                            features = torch.cat(conv_outs, 1)
                            return features.cpu().numpy()[0]
                    elif hasattr(model, 'hidden2label'):
                        embed = model.dropout_embed(embed)
                        x = embed.view(len(tensor), embed.size(1), -1)
                        if hasattr(model, 'lstm'):
                            lstm_out, _ = model.lstm(x)
                            lstm_out = lstm_out.transpose(0, 1).transpose(1, 2)
                            lstm_out = torch.tanh(lstm_out)
                            pooled = torch.max_pool1d(lstm_out, lstm_out.size(2)).squeeze(2)
                            return pooled.cpu().numpy()[0]
                        elif hasattr(model, 'gru'):
                            gru_out, _ = model.gru(x)
                            gru_out = gru_out.transpose(0, 1).transpose(1, 2)
                            gru_out = torch.tanh(gru_out)
                            pooled = torch.max_pool1d(gru_out, gru_out.size(2)).squeeze(2)
                            return pooled.cpu().numpy()[0]
                
                return embed.mean(dim=0).cpu().numpy()[0]
        
        return None
    
    def get_batch_embeddings(self, model_type, dataset='test', max_samples=500):
        if model_type not in self.models:
            model = self.load_model(model_type)
            if model is None:
                return None, None, None
        else:
            model = self.models[model_type]
        
        model.eval()
        
        if dataset == 'train':
            data = self.train_data
        elif dataset == 'dev':
            data = self.dev_data
        else:
            data = self.test_data
        
        if data is None:
            return None, None, None
        
        embeddings = []
        labels = []
        texts = []
        
        examples = data.examples[:max_samples] if max_samples else data.examples
        
        for example in examples:
            text = ' '.join(example.text) if isinstance(example.text, list) else example.text
            label = example.label
            
            embedding = self.get_embedding(model_type, text)
            if embedding is not None:
                embeddings.append(embedding)
                labels.append(label)
                texts.append(text)
        
        embeddings = np.array(embeddings)
        
        return embeddings, labels, texts
    
    def reduce_dimensions(self, embeddings, method='tsne', n_components=2, perplexity=30, random_state=42):
        if method == 'tsne':
            tsne = TSNE(
                n_components=n_components,
                perplexity=min(perplexity, len(embeddings) - 1),
                random_state=random_state,
                n_iter=1000,
                verbose=0
            )
            reduced = tsne.fit_transform(embeddings)
        elif method == 'pca':
            pca = PCA(n_components=n_components, random_state=random_state)
            reduced = pca.fit_transform(embeddings)
        else:
            pca = PCA(n_components=n_components, random_state=random_state)
            reduced = pca.fit_transform(embeddings)
        
        return reduced


visualizer = EmbeddingVisualizer()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(app.config['STATIC_FOLDER'], filename)

@app.route('/api/models', methods=['GET'])
def get_available_models():
    return jsonify({
        'success': True,
        'models': list(MODEL_INFO.keys()),
        'model_info': MODEL_INFO
    })

@app.route('/api/datasets', methods=['GET'])
def get_available_datasets():
    datasets = {
        'train': {'name': 'Train Set', 'size': len(visualizer.train_data) if visualizer.train_data else 0},
        'dev': {'name': 'Development Set', 'size': len(visualizer.dev_data) if visualizer.dev_data else 0},
        'test': {'name': 'Test Set', 'size': len(visualizer.test_data) if visualizer.test_data else 0}
    }
    return jsonify({
        'success': True,
        'datasets': datasets,
        'classification_type': '5-class' if visualizer.config and visualizer.config.FIVE_CLASS_TASK else '2-class'
    })

@app.route('/api/reduction-methods', methods=['GET'])
def get_reduction_methods():
    methods = {
        'tsne': {
            'name': 't-SNE',
            'description': 't-Distributed Stochastic Neighbor Embedding - Good for preserving local structure',
            'parameters': ['perplexity', 'n_iter']
        },
        'pca': {
            'name': 'PCA',
            'description': 'Principal Component Analysis - Good for preserving global structure and faster',
            'parameters': []
        }
    }
    return jsonify({
        'success': True,
        'methods': methods
    })

@app.route('/api/embeddings/visualize', methods=['POST'])
def get_visualization_data():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        model_type = data.get('model', 'CNN')
        dataset = data.get('dataset', 'test')
        reduction_method = data.get('reduction_method', 'tsne')
        max_samples = data.get('max_samples', 500)
        perplexity = data.get('perplexity', 30)
        
        if model_type not in visualizer.models:
            model = visualizer.load_model(model_type)
            if model is None:
                return jsonify({
                    'success': False,
                    'error': f'Failed to load model: {model_type}'
                }), 500
        
        embeddings, labels, texts = visualizer.get_batch_embeddings(
            model_type=model_type,
            dataset=dataset,
            max_samples=max_samples
        )
        
        if embeddings is None:
            return jsonify({
                'success': False,
                'error': 'Failed to extract embeddings'
            }), 500
        
        reduced = visualizer.reduce_dimensions(
            embeddings,
            method=reduction_method,
            perplexity=perplexity
        )
        
        unique_labels = list(set(labels))
        color_map = {}
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                  '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        for i, label in enumerate(unique_labels):
            color_map[label] = colors[i % len(colors)]
        
        points = []
        for i, (coord, label, text) in enumerate(zip(reduced, labels, texts)):
            points.append({
                'id': i,
                'x': float(coord[0]),
                'y': float(coord[1]),
                'label': label,
                'text': text,
                'color': color_map[label]
            })
        
        label_stats = {}
        for label in labels:
            if label not in label_stats:
                label_stats[label] = {'count': 0, 'color': color_map[label]}
            label_stats[label]['count'] += 1
        
        return jsonify({
            'success': True,
            'model': model_type,
            'dataset': dataset,
            'reduction_method': reduction_method,
            'total_samples': len(points),
            'unique_labels': unique_labels,
            'label_stats': label_stats,
            'points': points,
            'embedding_dim': embeddings.shape[1]
        })
        
    except Exception as e:
        print(f"Error in visualization: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/embeddings/compare', methods=['POST'])
def compare_models():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        models = data.get('models', ['CNN', 'LSTM'])
        dataset = data.get('dataset', 'test')
        reduction_method = data.get('reduction_method', 'tsne')
        max_samples = data.get('max_samples', 300)
        perplexity = data.get('perplexity', 30)
        
        all_embeddings = []
        all_labels = []
        all_texts = []
        model_indices = []
        
        for model_type in models:
            if model_type not in visualizer.models:
                model = visualizer.load_model(model_type)
                if model is None:
                    continue
            
            embeddings, labels, texts = visualizer.get_batch_embeddings(
                model_type=model_type,
                dataset=dataset,
                max_samples=max_samples
            )
            
            if embeddings is not None:
                all_embeddings.append(embeddings)
                all_labels.extend(labels)
                all_texts.extend(texts)
                model_indices.extend([model_type] * len(embeddings))
        
        if len(all_embeddings) == 0:
            return jsonify({
                'success': False,
                'error': 'No valid embeddings extracted'
            }), 500
        
        combined_embeddings = np.concatenate(all_embeddings, axis=0)
        
        reduced = visualizer.reduce_dimensions(
            combined_embeddings,
            method=reduction_method,
            perplexity=perplexity
        )
        
        unique_labels = list(set(all_labels))
        color_map = {}
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        for i, label in enumerate(unique_labels):
            color_map[label] = colors[i % len(colors)]
        
        model_color_map = {}
        model_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00']
        for i, model_type in enumerate(models):
            model_color_map[model_type] = model_colors[i % len(model_colors)]
        
        points = []
        for i, (coord, label, text, model_type) in enumerate(zip(reduced, all_labels, all_texts, model_indices)):
            points.append({
                'id': i,
                'x': float(coord[0]),
                'y': float(coord[1]),
                'label': label,
                'text': text,
                'model': model_type,
                'label_color': color_map[label],
                'model_color': model_color_map[model_type]
            })
        
        return jsonify({
            'success': True,
            'models': models,
            'dataset': dataset,
            'reduction_method': reduction_method,
            'total_samples': len(points),
            'unique_labels': unique_labels,
            'label_color_map': color_map,
            'model_color_map': model_color_map,
            'points': points
        })
        
    except Exception as e:
        print(f"Error in comparison: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/text/embedding', methods=['POST'])
def get_single_embedding():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'error': 'No data provided'}), 400
        
        text = data.get('text', '')
        model_type = data.get('model', 'CNN')
        
        if not text:
            return jsonify({'success': False, 'error': 'No text provided'}), 400
        
        embedding = visualizer.get_embedding(model_type, text)
        
        if embedding is None:
            return jsonify({
                'success': False,
                'error': 'Failed to extract embedding'
            }), 500
        
        return jsonify({
            'success': True,
            'model': model_type,
            'text': text,
            'embedding': embedding.tolist(),
            'embedding_dim': len(embedding)
        })
        
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'success': True,
        'status': 'healthy',
        'models_loaded': list(visualizer.models.keys()),
        'data_loaded': visualizer.train_data is not None
    })


def initialize_visualizer():
    print("Initializing Embedding Visualizer...")
    
    visualizer.load_config()
    
    visualizer.load_data()
    
    for model_type in ['CNN', 'LSTM']:
        visualizer.load_model(model_type)
    
    print("Visualizer initialization complete!")
    print(f"Loaded models: {list(visualizer.models.keys())}")


if __name__ == '__main__':
    initialize_visualizer()
    
    print("\n" + "="*60)
    print("Embedding Visualization Server")
    print("="*60)
    print(f"Server running at: http://localhost:8080")
    print(f"API documentation available at various endpoints")
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=8080, threaded=True)
