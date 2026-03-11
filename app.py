from flask import Flask, render_template, request, jsonify
import random
import time

app = Flask(__name__)

# 模型列表
MODELS = [
    "CNN", "DEEP_CNN", "LSTM", "GRU", "BiLSTM", 
    "CNN_LSTM", "CLSTM", "CBiLSTM", "CGRU", 
    "CNN_BiLSTM", "BiGRU", "CNN_BiGRU"
]

# 超参数配置
HYPERPARAMS = {
    "learning_rate": {"type": "float", "min": 0.0001, "max": 0.1, "default": 0.001, "suggestion": "建议范围: 0.0001-0.01"},
    "batch_size": {"type": "int", "min": 8, "max": 128, "default": 32, "suggestion": "建议范围: 16-64"},
    "epochs": {"type": "int", "min": 1, "max": 100, "default": 10, "suggestion": "建议范围: 5-30"},
    "embed_dim": {"type": "int", "min": 50, "max": 300, "default": 100, "suggestion": "建议范围: 100-200"},
    "dropout": {"type": "float", "min": 0.0, "max": 0.8, "default": 0.5, "suggestion": "建议范围: 0.3-0.7"},
    "lstm_hidden_dim": {"type": "int", "min": 32, "max": 512, "default": 128, "suggestion": "建议范围: 64-256"},
    "lstm_num_layers": {"type": "int", "min": 1, "max": 5, "default": 2, "suggestion": "建议范围: 1-3"},
    "kernel_num": {"type": "int", "min": 32, "max": 256, "default": 100, "suggestion": "建议范围: 64-128"}
}

def generate_mock_results(model1, model2, params):
    """生成模拟的训练结果"""
    base_acc = {
        "CNN": 82.5, "DEEP_CNN": 84.2, "LSTM": 80.1, "GRU": 81.3,
        "BiLSTM": 83.5, "CNN_LSTM": 84.8, "CLSTM": 83.9, "CBiLSTM": 85.1,
        "CGRU": 84.5, "CNN_BiLSTM": 85.5, "BiGRU": 82.8, "CNN_BiGRU": 85.0
    }
    
    lr_factor = 1 + (params["learning_rate"] - 0.001) * 10
    batch_factor = 1 - (params["batch_size"] - 32) * 0.001
    epoch_factor = 1 + (params["epochs"] - 10) * 0.005
    
    results = {
        "model1": {
            "name": model1,
            "accuracy": round(base_acc[model1] * lr_factor * batch_factor * epoch_factor + random.uniform(-2, 2), 2),
            "precision": round(base_acc[model1] * 0.98 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "recall": round(base_acc[model1] * 0.97 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "f1_score": round(base_acc[model1] * 0.975 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "train_time": round(random.uniform(120, 300) * (params["epochs"] / 10), 2),
            "loss_history": [round(2.0 - i * 0.15 + random.uniform(-0.1, 0.1), 4) for i in range(params["epochs"])],
            "acc_history": [round(base_acc[model1] * (0.5 + i * 0.05) + random.uniform(-1, 1), 2) for i in range(params["epochs"])]
        },
        "model2": {
            "name": model2,
            "accuracy": round(base_acc[model2] * lr_factor * batch_factor * epoch_factor + random.uniform(-2, 2), 2),
            "precision": round(base_acc[model2] * 0.98 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "recall": round(base_acc[model2] * 0.97 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "f1_score": round(base_acc[model2] * 0.975 * lr_factor * batch_factor + random.uniform(-1.5, 1.5), 2),
            "train_time": round(random.uniform(150, 350) * (params["epochs"] / 10), 2),
            "loss_history": [round(2.1 - i * 0.14 + random.uniform(-0.1, 0.1), 4) for i in range(params["epochs"])],
            "acc_history": [round(base_acc[model2] * (0.48 + i * 0.052) + random.uniform(-1, 1), 2) for i in range(params["epochs"])]
        },
        "params": params
    }
    
    return results

@app.route('/')
def index():
    return render_template('index.html', models=MODELS, hyperparams=HYPERPARAMS)

@app.route('/compare', methods=['POST'])
def compare():
    data = request.json
    model1 = data.get('model1')
    model2 = data.get('model2')
    params = data.get('params', {})
    
    if not model1 or not model2:
        return jsonify({"error": "请选择两个模型进行对比"}), 400
    
    if model1 == model2:
        return jsonify({"error": "请选择不同的模型进行对比"}), 400
    
    # 模拟训练延迟
    time.sleep(2)
    
    results = generate_mock_results(model1, model2, params)
    return jsonify(results)

if __name__ == '__main__':
    app.run(debug=True)
