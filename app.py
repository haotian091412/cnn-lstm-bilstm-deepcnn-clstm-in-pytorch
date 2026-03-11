from flask import Flask, render_template, request, jsonify
import configparser
import os
import sys
import torch
import threading
import queue
import json
from datetime import datetime
import uuid

app = Flask(__name__)

# 可用模型列表
AVAILABLE_MODELS = [
    'CNN', 'HighWay_CNN', 'CNN_MUI', 'DEEP_CNN', 'DEEP_CNN_MUI',
    'LSTM', 'GRU', 'BiLSTM', 'BiLSTM_1', 'HighWay_BiLSTM_1',
    'CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CBiLSTM', 'CGRU',
    'BiGRU', 'CNN_BiGRU'
]

# 超参数配置及建议范围
HYPERPARAMS = {
    'learning_rate': {'type': 'float', 'min': 0.0001, 'max': 0.1, 'default': 0.001, 'suggestion': '0.0001-0.01'},
    'batch_size': {'type': 'int', 'min': 8, 'max': 128, 'default': 16, 'suggestion': '8-64'},
    'epochs': {'type': 'int', 'min': 1, 'max': 500, 'default': 50, 'suggestion': '10-200'},
    'embed_dim': {'type': 'int', 'min': 100, 'max': 500, 'default': 300, 'suggestion': '100-400'},
    'lstm_hidden_dim': {'type': 'int', 'min': 50, 'max': 500, 'default': 300, 'suggestion': '100-400'},
    'lstm_num_layers': {'type': 'int', 'min': 1, 'max': 5, 'default': 1, 'suggestion': '1-3'},
    'kernel_num': {'type': 'int', 'min': 50, 'max': 500, 'default': 300, 'suggestion': '100-400'},
    'dropout': {'type': 'float', 'min': 0.1, 'max': 0.9, 'default': 0.75, 'suggestion': '0.3-0.8'},
    'weight_decay': {'type': 'float', 'min': 1e-8, 'max': 1e-3, 'default': 1e-8, 'suggestion': '1e-8-1e-4'},
    'clip_max_norm': {'type': 'int', 'min': 1, 'max': 50, 'default': 10, 'suggestion': '5-20'}
}

# 训练任务队列
training_queue = queue.Queue()
training_results = {}

class TrainingTask:
    def __init__(self, task_id, model1_name, model2_name, hyperparams):
        self.task_id = task_id
        self.model1_name = model1_name
        self.model2_name = model2_name
        self.hyperparams = hyperparams
        self.status = 'pending'
        self.results = {}
        self.created_at = datetime.now()

def create_config(model_name, hyperparams, config_path):
    config = configparser.ConfigParser()
    config.read('./Config/config.cfg')
    
    # 重置所有模型为False
    for model in AVAILABLE_MODELS:
        config.set('Model', model, 'False')
    
    # 设置选择的模型
    config.set('Model', model_name, 'True')
    
    # 设置超参数
    config.set('Optimizer', 'learning_rate', str(hyperparams['learning_rate']))
    config.set('Train', 'batch_size', str(hyperparams['batch_size']))
    config.set('Train', 'epochs', str(hyperparams['epochs']))
    config.set('Model', 'embed_dim', str(hyperparams['embed_dim']))
    config.set('Model', 'lstm_hidden_dim', str(hyperparams['lstm_hidden_dim']))
    config.set('Model', 'lstm_num_layers', str(hyperparams['lstm_num_layers']))
    config.set('Model', 'kernel_num', str(hyperparams['kernel_num']))
    config.set('Model', 'dropout', str(hyperparams['dropout']))
    config.set('Optimizer', 'weight_decay', str(hyperparams['weight_decay']))
    config.set('Model', 'clip_max_norm', str(hyperparams['clip_max_norm']))
    
    # 强制使用CPU（如果CUDA不可用）
    config.set('Train', 'cuda', 'False')
    
    # 保存配置
    with open(config_path, 'w') as f:
        config.write(f)

def run_training(model_name, hyperparams, task_id, model_idx):
    """运行单个模型的训练"""
    config_path = f'./Config/config_{task_id}_{model_idx}.cfg'
    create_config(model_name, hyperparams, config_path)
    
    # 添加项目路径
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    
    # 捕获输出
    import io
    import contextlib
    
    output_capture = io.StringIO()
    
    try:
        with contextlib.redirect_stdout(output_capture), contextlib.redirect_stderr(output_capture):
            # 导入需要的模块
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
            import train_ALL_CNN
            import train_ALL_LSTM
            from DataLoader import mydatasets_self_five
            from DataLoader import mydatasets_self_two
            from DataUtils.Load_Pretrained_Embed import load_pretrained_emb_avg
            from DataUtils.Common import seed_num, pad, unk
            import numpy as np
            import random
            import shutil
            
            # 加载配置
            config = configurable.Configurable(config_file=config_path)
            
            # 设置随机种子
            torch.manual_seed(seed_num)
            random.seed(seed_num)
            np.random.seed(seed_num)
            
            # 设置设备
            cuda_available = config.cuda and torch.cuda.is_available()
            device = torch.device("cuda" if cuda_available else "cpu")
            if cuda_available:
                torch.cuda.manual_seed(seed_num)
            
            # 定义字典
            config.text_field = data.Field(lower=True)
            config.label_field = data.Field(sequential=False)
            config.static_text_field = data.Field(lower=True)
            config.static_label_field = data.Field(sequential=False)
            
            # 加载数据
            train_iter, dev_iter, test_iter = None, None, None
            is_mui_model = config.CNN_MUI is True or config.DEEP_CNN_MUI is True
            
            if config.FIVE_CLASS_TASK:
                if is_mui_model:
                    # MUI模型需要加载两次数据，一次用于fine-tune，一次用于static
                    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.text_field, config.label_field)
                    static_train_data, static_dev_data, static_test_data = mydatasets_self_five.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.static_text_field, config.static_label_field)
                    
                    # 构建vocab
                    config.text_field.build_vocab(train_data, min_freq=config.min_freq)
                    config.label_field.build_vocab(train_data)
                    config.static_text_field.build_vocab(static_train_data, static_dev_data, static_test_data, min_freq=config.min_freq)
                    config.static_label_field.build_vocab(static_train_data, static_dev_data, static_test_data)
                    
                    train_iter, dev_iter, test_iter = data.Iterator.splits(
                        (train_data, dev_data, test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)), 
                        device=-1, repeat=False, shuffle=config.epochs_shuffle, sort=False)
                else:
                    train_data, dev_data, test_data = mydatasets_self_five.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.text_field, config.label_field)
                    config.text_field.build_vocab(train_data, min_freq=config.min_freq)
                    config.label_field.build_vocab(train_data)
                    train_iter, dev_iter, test_iter = data.Iterator.splits(
                        (train_data, dev_data, test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)), 
                        device=-1, repeat=False, shuffle=config.epochs_shuffle, sort=False)
            elif config.TWO_CLASS_TASK:
                if is_mui_model:
                    # MUI模型需要加载两次数据，一次用于fine-tune，一次用于static
                    train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.text_field, config.label_field)
                    static_train_data, static_dev_data, static_test_data = mydatasets_self_two.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.static_text_field, config.static_label_field)
                    
                    # 构建vocab
                    config.text_field.build_vocab(train_data.text, min_freq=config.min_freq)
                    config.label_field.build_vocab(train_data.label)
                    config.static_text_field.build_vocab(static_train_data.text, static_dev_data.text, static_test_data.text, min_freq=config.min_freq)
                    config.static_label_field.build_vocab(static_train_data.label, static_dev_data.label, static_test_data.label)
                    
                    train_iter, dev_iter, test_iter = data.Iterator.splits(
                        (train_data, dev_data, test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)), 
                        device=-1, repeat=False, shuffle=config.epochs_shuffle, sort=False)
                else:
                    train_data, dev_data, test_data = mydatasets_self_two.MR.splits(
                        config.datafile_path, config.name_trainfile, config.name_devfile, config.name_testfile, 
                        config.char_data, config.text_field, config.label_field)
                    config.text_field.build_vocab(train_data.text, min_freq=config.min_freq)
                    config.label_field.build_vocab(train_data.label)
                    train_iter, dev_iter, test_iter = data.Iterator.splits(
                        (train_data, dev_data, test_data), batch_sizes=(config.batch_size, len(dev_data), len(test_data)), 
                        device=-1, repeat=False, shuffle=config.epochs_shuffle, sort=False)
            
            # 加载预训练嵌入
            if config.word_Embedding:
                path = config.word_Embedding_Path
                paddingkey = pad
                pretrain_embed = load_pretrained_emb_avg(path=path, text_field_words_dict=config.text_field.vocab.itos, pad=paddingkey)
                config.pretrained_weight = pretrain_embed
                
                # MUI模型需要加载静态预训练嵌入
                if is_mui_model:
                    static_pretrain_embed = load_pretrained_emb_avg(path=path, text_field_words_dict=config.static_text_field.vocab.itos, pad=paddingkey)
                    config.pretrained_weight_static = static_pretrain_embed
            
            # 更新配置
            config.lr = config.learning_rate
            config.init_weight_decay = config.weight_decay
            config.init_clip_max_norm = config.clip_max_norm
            config.embed_num = len(config.text_field.vocab)
            config.class_num = len(config.label_field.vocab) - 1
            config.paddingId = config.text_field.vocab.stoi[pad]
            config.unkId = config.text_field.vocab.stoi[unk]
            
            # MUI模型额外配置
            if is_mui_model:
                config.embed_num_mui = len(config.static_text_field.vocab)
                config.paddingId_mui = config.static_text_field.vocab.stoi[pad]
                config.unkId_mui = config.static_text_field.vocab.stoi[unk]
            
            mulu = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
            config.mulu = f"{model_name}_{task_id}_{mulu}"
            config.save_dir = os.path.join("snapshot", config.mulu)
            if not os.path.isdir(config.save_dir):
                os.makedirs(config.save_dir)
            
            # 加载模型
            model = None
            if config.CNN:
                model = CNN_Text(config)
            elif config.DEEP_CNN:
                model = DEEP_CNN(config)
            elif config.DEEP_CNN_MUI:
                model = DEEP_CNN_MUI(config)
            elif config.LSTM:
                model = LSTM(config)
            elif config.GRU:
                model = GRU(config)
            elif config.BiLSTM:
                model = BiLSTM(config)
            elif config.BiLSTM_1:
                model = BiLSTM_1(config)
            elif config.CNN_LSTM:
                model = CNN_LSTM(config)
            elif config.CLSTM:
                model = CLSTM(config)
            elif config.CBiLSTM:
                model = CBiLSTM(config)
            elif config.CGRU:
                model = CGRU(config)
            elif config.CNN_BiLSTM:
                model = CNN_BiLSTM(config)
            elif config.BiGRU:
                model = BiGRU(config)
            elif config.CNN_BiGRU:
                model = CNN_BiGRU(config)
            elif config.CNN_MUI:
                model = CNN_MUI(config)
            elif config.HighWay_CNN:
                model = HighWay_CNN(config)
            elif config.HighWay_BiLSTM_1:
                model = HighWay_BiLSTM_1(config)
            
            if cuda_available:
                model = model.to(device)
            
            # 开始训练
            best_accuracy = train_ALL_CNN.Best_Result()
            
            if config.Adam:
                optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.init_weight_decay)
            elif config.SGD:
                optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, weight_decay=config.init_weight_decay,
                                            momentum=config.momentum_value)
            elif config.Adadelta:
                optimizer = torch.optim.Adadelta(model.parameters(), lr=config.lr, weight_decay=config.init_weight_decay)
            
            model.train()
            training_metrics = {
                'train_loss': [],
                'train_acc': [],
                'dev_loss': [],
                'dev_acc': [],
                'test_loss': [],
                'test_acc': []
            }
            
            for epoch in range(1, config.epochs + 1):
                total_loss = 0
                total_correct = 0
                total_count = 0
                
                for batch in train_iter:
                    feature, target = batch.text, batch.label
                    feature.data.t_(), target.data.sub_(1)
                    if cuda_available:
                        feature, target = feature.to(device), target.to(device)
                    
                    optimizer.zero_grad()
                    logit = model(feature)
                    loss = torch.nn.functional.cross_entropy(logit, target)
                    loss.backward()
                    
                    if config.init_clip_max_norm is not None:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.init_clip_max_norm)
                    optimizer.step()
                    
                    total_loss += loss.item()
                    corrects = (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
                    total_correct += corrects
                    total_count += batch.batch_size
                
                avg_train_loss = total_loss / len(train_iter)
                avg_train_acc = float(total_correct) / total_count * 100
                training_metrics['train_loss'].append(avg_train_loss)
                training_metrics['train_acc'].append(avg_train_acc)
                
                # 评估
                def eval(data_iter):
                    model.eval()
                    corrects, avg_loss = 0, 0
                    total = 0
                    with torch.no_grad():
                        for batch in data_iter:
                            feature, target = batch.text, batch.label
                            feature.data.t_(), target.data.sub_(1)
                            if cuda_available:
                                feature, target = feature.to(device), target.to(device)
                            logit = model(feature)
                            loss = torch.nn.functional.cross_entropy(logit, target)
                            avg_loss += loss.item()
                            corrects += (torch.max(logit, 1)[1].view(target.size()).data == target.data).sum()
                            total += batch.batch_size
                    avg_loss = avg_loss / len(data_iter)
                    accuracy = 100.0 * float(corrects) / total
                    model.train()
                    return avg_loss, accuracy
                
                dev_loss, dev_acc = eval(dev_iter)
                test_loss, test_acc = eval(test_iter)
                
                training_metrics['dev_loss'].append(dev_loss)
                training_metrics['dev_acc'].append(dev_acc)
                training_metrics['test_loss'].append(test_loss)
                training_metrics['test_acc'].append(test_acc)
                
                if dev_acc > best_accuracy.best_dev_accuracy:
                    best_accuracy.best_dev_accuracy = dev_acc
                    best_accuracy.best_test = test_acc
                    best_accuracy.best_epoch = epoch
            
            result = {
                'model_name': model_name,
                'best_dev_acc': best_accuracy.best_dev_accuracy,
                'best_test_acc': best_accuracy.best_test,
                'best_epoch': best_accuracy.best_epoch,
                'metrics': training_metrics,
                'status': 'completed'
            }
            
            # 清理临时文件
            if os.path.exists(config_path):
                os.remove(config_path)
            
            return result
            
    except Exception as e:
        import traceback
        error_msg = f"Error training {model_name}: {str(e)}\n{traceback.format_exc()}\nOutput: {output_capture.getvalue()}"
        print(error_msg)
        return {
            'model_name': model_name,
            'status': 'failed',
            'error': error_msg
        }

def training_worker():
    """后台训练线程"""
    while True:
        task = training_queue.get()
        if task is None:
            break
        
        task.status = 'training'
        training_results[task.task_id] = task
        
        try:
            # 训练第一个模型
            result1 = run_training(task.model1_name, task.hyperparams, task.task_id, 1)
            # 训练第二个模型
            result2 = run_training(task.model2_name, task.hyperparams, task.task_id, 2)
            
            task.results = {
                'model1': result1,
                'model2': result2
            }
            task.status = 'completed'
        except Exception as e:
            task.status = 'failed'
            task.error = str(e)
        
        training_results[task.task_id] = task
        training_queue.task_done()

# 启动后台训练线程
threading.Thread(target=training_worker, daemon=True).start()

@app.route('/')
def index():
    return render_template('index.html', 
                         models=AVAILABLE_MODELS, 
                         hyperparams=HYPERPARAMS)

@app.route('/api/start_compare', methods=['POST'])
def start_compare():
    data = request.json
    model1 = data.get('model1')
    model2 = data.get('model2')
    hyperparams = data.get('hyperparams', {})
    
    if not model1 or not model2:
        return jsonify({'error': '请选择两个模型进行对比'}), 400
    
    if model1 == model2:
        return jsonify({'error': '请选择不同的模型进行对比'}), 400
    
    # 验证超参数
    validated_params = {}
    for key, config in HYPERPARAMS.items():
        value = hyperparams.get(key, config['default'])
        if config['type'] == 'int':
            value = int(value)
        elif config['type'] == 'float':
            value = float(value)
        validated_params[key] = value
    
    task_id = str(uuid.uuid4())
    task = TrainingTask(task_id, model1, model2, validated_params)
    training_queue.put(task)
    training_results[task_id] = task
    
    return jsonify({'task_id': task_id, 'status': 'pending'})

@app.route('/api/task_status/<task_id>')
def task_status(task_id):
    task = training_results.get(task_id)
    if not task:
        return jsonify({'error': '任务不存在'}), 404
    
    return jsonify({
        'task_id': task_id,
        'status': task.status,
        'model1': task.model1_name,
        'model2': task.model2_name,
        'results': task.results if task.status == 'completed' else None,
        'error': task.error if hasattr(task, 'error') else None
    })

@app.route('/api/models')
def get_models():
    return jsonify({'models': AVAILABLE_MODELS})

@app.route('/api/hyperparams')
def get_hyperparams():
    return jsonify({'hyperparams': HYPERPARAMS})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
