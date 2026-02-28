# coding=utf-8
import os
import sys
import json
import threading
import time
from datetime import datetime
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# 可用的模型列表
AVAILABLE_MODELS = [
    {"id": "CNN", "name": "CNN", "description": "卷积神经网络"},
    {"id": "HighWay_CNN", "name": "HighWay CNN", "description": "带HighWay连接的CNN"},
    {"id": "CNN_MUI", "name": "CNN MUI", "description": "多输入CNN"},
    {"id": "DEEP_CNN", "name": "Deep CNN", "description": "深层CNN"},
    {"id": "DEEP_CNN_MUI", "name": "Deep CNN MUI", "description": "深层多输入CNN"},
    {"id": "LSTM", "name": "LSTM", "description": "长短期记忆网络"},
    {"id": "GRU", "name": "GRU", "description": "门控循环单元"},
    {"id": "BiLSTM", "name": "BiLSTM", "description": "双向LSTM"},
    {"id": "BiLSTM_1", "name": "BiLSTM-1", "description": "简化版双向LSTM"},
    {"id": "HighWay_BiLSTM_1", "name": "HighWay BiLSTM", "description": "带HighWay连接的BiLSTM"},
    {"id": "CNN_LSTM", "name": "CNN-LSTM", "description": "CNN+LSTM混合模型"},
    {"id": "CNN_BiLSTM", "name": "CNN-BiLSTM", "description": "CNN+BiLSTM混合模型"},
    {"id": "CLSTM", "name": "CLSTM", "description": "卷积LSTM"},
    {"id": "CBiLSTM", "name": "CBiLSTM", "description": "卷积双向LSTM"},
    {"id": "CGRU", "name": "CGRU", "description": "卷积GRU"},
    {"id": "BiGRU", "name": "BiGRU", "description": "双向GRU"},
    {"id": "CNN_BiGRU", "name": "CNN-BiGRU", "description": "CNN+BiGRU混合模型"}
]

# 超参数配置（含建议范围）- 基于项目实际配置
HYPERPARAMETERS = {
    "learning_rate": {
        "name": "学习率",
        "type": "float",
        "default": 0.001,
        "min": 0.0001,
        "max": 0.01,
        "step": 0.0001,
        "description": "建议范围: 0.0001 - 0.01，常用 0.001"
    },
    "epochs": {
        "name": "训练轮数",
        "type": "int",
        "default": 500,
        "min": 50,
        "max": 1000,
        "step": 50,
        "description": "建议范围: 50 - 1000，默认 500"
    },
    "batch_size": {
        "name": "批次大小",
        "type": "int",
        "default": 16,
        "min": 8,
        "max": 128,
        "step": 8,
        "description": "建议范围: 8 - 128，常用 16, 32, 64"
    },
    "dropout": {
        "name": "Dropout率",
        "type": "float",
        "default": 0.75,
        "min": 0.1,
        "max": 0.9,
        "step": 0.05,
        "description": "建议范围: 0.1 - 0.9，默认 0.75"
    },
    "dropout_embed": {
        "name": "词嵌入Dropout率",
        "type": "float",
        "default": 0.75,
        "min": 0.1,
        "max": 0.9,
        "step": 0.05,
        "description": "建议范围: 0.1 - 0.9，默认 0.75"
    },
    "weight_decay": {
        "name": "权重衰减",
        "type": "float",
        "default": 1e-8,
        "min": 1e-10,
        "max": 1e-4,
        "step": 1e-10,
        "description": "建议范围: 1e-10 - 1e-4，默认 1e-8"
    },
    "clip_max_norm": {
        "name": "梯度裁剪最大值",
        "type": "float",
        "default": 10,
        "min": 1,
        "max": 50,
        "step": 1,
        "description": "建议范围: 1 - 50，默认 10"
    },
    "min_freq": {
        "name": "最小词频",
        "type": "int",
        "default": 1,
        "min": 1,
        "max": 10,
        "step": 1,
        "description": "建议范围: 1 - 10，默认 1"
    },
    "log_interval": {
        "name": "日志间隔",
        "type": "int",
        "default": 10,
        "min": 1,
        "max": 100,
        "step": 5,
        "description": "建议范围: 1 - 100，默认 10"
    },
    "test_interval": {
        "name": "测试间隔",
        "type": "int",
        "default": 200,
        "min": 50,
        "max": 500,
        "step": 50,
        "description": "建议范围: 50 - 500，默认 200"
    }
}

# 存储实验结果
experiments = {}
experiment_status = {}


@app.route('/')
def index():
    return render_template('index.html', models=AVAILABLE_MODELS, hyperparameters=HYPERPARAMETERS)


@app.route('/api/models')
def get_models():
    return jsonify(AVAILABLE_MODELS)


@app.route('/api/hyperparameters')
def get_hyperparameters():
    return jsonify(HYPERPARAMETERS)


@app.route('/api/start_experiment', methods=['POST'])
def start_experiment():
    data = request.json
    model1 = data.get('model1')
    model2 = data.get('model2')
    hyperparams = data.get('hyperparameters', {})
    
    exp_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    experiments[exp_id] = {
        'id': exp_id,
        'model1': model1,
        'model2': model2,
        'hyperparameters': hyperparams,
        'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'status': 'running'
    }
    
    experiment_status[exp_id] = {
        'model1_progress': 0,
        'model2_progress': 0,
        'model1_results': None,
        'model2_results': None
    }
    
    # 启动训练线程（模拟）
    thread = threading.Thread(target=run_training, args=(exp_id, model1, model2, hyperparams))
    thread.daemon = True
    thread.start()
    
    return jsonify({'success': True, 'experiment_id': exp_id})


def run_training(exp_id, model1, model2, hyperparams):
    """模拟训练过程"""
    import random
    
    # 模拟模型1训练
    for i in range(101):
        time.sleep(0.05)  # 模拟训练时间
        experiment_status[exp_id]['model1_progress'] = i
    
    # 模拟模型1结果
    experiment_status[exp_id]['model1_results'] = generate_mock_results(model1)
    
    # 模拟模型2训练
    for i in range(101):
        time.sleep(0.05)  # 模拟训练时间
        experiment_status[exp_id]['model2_progress'] = i
    
    # 模拟模型2结果
    experiment_status[exp_id]['model2_results'] = generate_mock_results(model2)
    
    experiments[exp_id]['status'] = 'completed'
    experiments[exp_id]['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def generate_mock_results(model_name):
    """生成模拟训练结果"""
    import random
    base_acc = random.uniform(75, 90)
    return {
        'train_accuracy': base_acc + random.uniform(-5, 0),
        'dev_accuracy': base_acc,
        'test_accuracy': base_acc + random.uniform(-2, 2),
        'train_loss': random.uniform(0.2, 0.5),
        'dev_loss': random.uniform(0.25, 0.55),
        'test_loss': random.uniform(0.3, 0.6),
        'precision': base_acc * random.uniform(0.95, 1.0) / 100,
        'recall': base_acc * random.uniform(0.95, 1.0) / 100,
        'f1_score': base_acc * random.uniform(0.95, 1.0) / 100,
        'training_time': random.uniform(30, 120),
        'convergence_epoch': random.randint(20, 80),
        'per_epoch_time': random.uniform(0.5, 2.0),
        'model_params': random.randint(100000, 5000000),
        'history': {
            'epochs': list(range(1, 101)),
            'train_acc': [random.uniform(50 + i*0.3, 60 + i*0.3) for i in range(100)],
            'dev_acc': [random.uniform(55 + i*0.25, 65 + i*0.25) for i in range(100)],
            'train_loss': [random.uniform(1.0 - i*0.008, 1.2 - i*0.008) for i in range(100)],
            'dev_loss': [random.uniform(1.1 - i*0.007, 1.3 - i*0.007) for i in range(100)]
        }
    }


@app.route('/api/experiment_status/<exp_id>')
def get_experiment_status(exp_id):
    if exp_id in experiment_status:
        return jsonify(experiment_status[exp_id])
    return jsonify({'error': 'Experiment not found'}), 404


@app.route('/api/experiment_results/<exp_id>')
def get_experiment_results(exp_id):
    if exp_id in experiments:
        exp = experiments[exp_id].copy()
        if exp_id in experiment_status:
            exp['results'] = {
                'model1': experiment_status[exp_id]['model1_results'],
                'model2': experiment_status[exp_id]['model2_results']
            }
        return jsonify(exp)
    return jsonify({'error': 'Experiment not found'}), 404


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)
