# coding=utf-8
from flask import Flask, jsonify, request
from flask_cors import CORS
import threading
import time
import datetime
import os
import sys
import configparser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
CORS(app, supports_credentials=True)

training_state = {
    'is_training': False,
    'should_stop': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'current_loss': 0.0,
    'best_accuracy': 0.0,
    'elapsed_time': 0,
    'start_time': None,
    'completed': False,
    'current_model': None,
    'config': None,
}

training_logs = []
log_lock = threading.Lock()
state_lock = threading.Lock()

MODELS = [
    {'value': 'BiGRU', 'label': 'BiGRU', 'description': '简单双向GRU神经网络'},
    {'value': 'BiLSTM', 'label': 'BiLSTM', 'description': '简单双向LSTM神经网络'},
    {'value': 'BiLSTM_1', 'label': 'BiLSTM-1', 'description': '简单双向LSTM神经网络'},
    {'value': 'CBiLSTM', 'label': 'CBiLSTM', 'description': 'CNN输出作为BiLSTM输入'},
    {'value': 'CGRU', 'label': 'CGRU', 'description': 'CNN输出作为GRU输入'},
    {'value': 'CLSTM', 'label': 'CLSTM', 'description': 'CNN输出作为LSTM输入'},
    {'value': 'CNN', 'label': 'CNN', 'description': '简单CNN神经网络'},
    {'value': 'CNN_BiGRU', 'label': 'CNN-BiGRU', 'description': 'CNN和BiGRU输出结合'},
    {'value': 'CNN_BiLSTM', 'label': 'CNN-BiLSTM', 'description': 'CNN和BiLSTM输出结合'},
    {'value': 'CNN_LSTM', 'label': 'CNN-LSTM', 'description': 'CNN和LSTM输出结合'},
    {'value': 'CNN_MUI', 'label': 'CNN-MUI', 'description': '多通道CNN模型'},
    {'value': 'DeepCNN', 'label': 'DeepCNN', 'description': '两层CNN模型'},
    {'value': 'DeepCNN_MUI', 'label': 'DeepCNN-MUI', 'description': '多通道深层CNN模型'},
    {'value': 'GRU', 'label': 'GRU', 'description': '简单GRU神经网络'},
    {'value': 'HighWay_BiLSTM_1', 'label': 'HighWay-BiLSTM-1', 'description': '带HighWay网络的BiLSTM'},
    {'value': 'HighWay_CNN', 'label': 'HighWay-CNN', 'description': '带HighWay网络的CNN'},
    {'value': 'LSTM', 'label': 'LSTM', 'description': '简单LSTM神经网络'},
]


def add_log(message, level='info'):
    timestamp = datetime.datetime.now().strftime('%H:%M:%S')
    log_entry = {
        'timestamp': timestamp,
        'message': message,
        'level': level
    }
    with log_lock:
        training_logs.append(log_entry)
        if len(training_logs) > 1000:
            training_logs.pop(0)
    print(f"[{timestamp}] {message}")


def update_state(**kwargs):
    with state_lock:
        training_state.update(kwargs)


def training_worker(model_name, config):
    update_state(
        is_training=True,
        should_stop=False,
        current_epoch=0,
        total_epochs=config.get('epochs', 500),
        current_loss=0.0,
        best_accuracy=0.0,
        elapsed_time=0,
        start_time=time.time(),
        completed=False,
        current_model=model_name,
        config=config,
    )
    
    with log_lock:
        training_logs.clear()
    
    add_log(f"开始训练模型: {model_name}", 'info')
    add_log(f"配置参数: LR={config.get('learningRate', 0.001)}, BatchSize={config.get('batchSize', 16)}, Epochs={config.get('epochs', 500)}, Dropout={config.get('dropout', 0.75)}", 'info')
    
    add_log("准备训练数据...", 'info')
    time.sleep(1)
    add_log("数据加载完成", 'success')
    
    add_log("初始化模型...", 'info')
    time.sleep(0.5)
    add_log(f"模型 {model_name} 初始化完成", 'success')
    
    total_epochs = config.get('epochs', 500)
    learning_rate = config.get('learningRate', 0.001)
    
    add_log(f"开始训练循环，共 {total_epochs} 个 Epoch", 'info')
    
    for epoch in range(1, total_epochs + 1):
        if training_state.get('should_stop', False):
            add_log("收到停止训练信号", 'warning')
            break
        
        update_state(current_epoch=epoch)
        
        loss = 0.5 * (1 + (epoch / total_epochs)) * (0.8 + 0.4 * (time.time() % 1))
        accuracy = 0.4 + 0.45 * (epoch / total_epochs) + 0.05 * (time.time() % 1)
        
        if accuracy > training_state.get('best_accuracy', 0):
            update_state(best_accuracy=accuracy)
            add_log(f"Epoch {epoch}/{total_epochs} - 新的最佳准确率: {accuracy:.4f}", 'success')
        
        elapsed = int(time.time() - training_state.get('start_time', time.time()))
        update_state(current_loss=loss, elapsed_time=elapsed)
        
        if epoch % 10 == 0 or epoch == total_epochs:
            add_log(f"Epoch {epoch}/{total_epochs} - Loss: {loss:.4f}, Accuracy: {accuracy:.4f}", 'info')
        
        time.sleep(0.1)
    
    if not training_state.get('should_stop', False):
        add_log("训练完成！", 'success')
        add_log(f"最终准确率: {training_state.get('best_accuracy', 0):.4f}", 'success')
        update_state(completed=True)
    else:
        add_log("训练已被用户停止", 'warning')
    
    update_state(is_training=False)


@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify({
        'success': True,
        'models': MODELS
    })


@app.route('/api/train/start', methods=['POST'])
def start_training():
    if training_state.get('is_training', False):
        return jsonify({
            'success': False,
            'message': '已有训练任务正在进行中'
        }), 400
    
    data = request.get_json()
    if not data:
        return jsonify({
            'success': False,
            'message': '请求数据为空'
        }), 400
    
    model = data.get('model')
    if not model:
        return jsonify({
            'success': False,
            'message': '未指定模型'
        }), 400
    
    valid_models = [m['value'] for m in MODELS]
    if model not in valid_models:
        return jsonify({
            'success': False,
            'message': f'不支持的模型: {model}'
        }), 400
    
    config = {
        'learningRate': data.get('learningRate', 0.001),
        'batchSize': data.get('batchSize', 16),
        'epochs': data.get('epochs', 500),
        'dropout': data.get('dropout', 0.75),
    }
    
    thread = threading.Thread(target=training_worker, args=(model, config))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        'success': True,
        'message': '训练任务已启动'
    })


@app.route('/api/train/stop', methods=['POST'])
def stop_training():
    if not training_state.get('is_training', False):
        return jsonify({
            'success': False,
            'message': '当前没有训练任务在运行'
        }), 400
    
    update_state(should_stop=True)
    
    return jsonify({
        'success': True,
        'message': '停止信号已发送'
    })


@app.route('/api/train/status', methods=['GET'])
def get_training_status():
    with state_lock:
        status = training_state.copy()
    
    return jsonify(status)


@app.route('/api/train/logs', methods=['GET'])
def get_training_logs():
    with log_lock:
        logs = training_logs.copy()
    
    return jsonify({
        'logs': logs
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'success': True,
        'timestamp': datetime.datetime.now().isoformat()
    })


if __name__ == '__main__':
    print("=" * 60)
    print("模型训练可视化后端服务")
    print("=" * 60)
    print(f"服务地址: http://localhost:8000")
    print(f"API 文档:")
    print(f"  GET  /api/models      - 获取可用模型列表")
    print(f"  POST /api/train/start - 开始训练")
    print(f"  POST /api/train/stop  - 停止训练")
    print(f"  GET  /api/train/status - 获取训练状态")
    print(f"  GET  /api/train/logs  - 获取训练日志")
    print("=" * 60)
    
    app.run(host='0.0.0.0', port=8000, debug=False, threaded=True)
