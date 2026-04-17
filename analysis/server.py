# coding=utf-8
from flask import Flask, jsonify, request
from flask_cors import CORS
import json
import os

app = Flask(__name__)
CORS(app)

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
ALL_DATA = None

MODEL_CATEGORIES = {
    'cnn': ['CNN', 'DeepCNN', 'Highway_CNN', 'CNN_MUI', 'DeepCNN_MUI'],
    'rnn': ['LSTM', 'GRU', 'BiLSTM', 'BiGRU', 'BiLSTM_1', 'Highway_BiLSTM_1'],
    'hybrid': ['CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CNN_BiGRU', 'CBiLSTM', 'CGRU']
}

ALL_MODELS = [
    'CNN', 'DeepCNN', 'Highway_CNN', 'CNN_MUI', 'DeepCNN_MUI',
    'LSTM', 'GRU', 'BiLSTM', 'BiGRU', 'BiLSTM_1', 'Highway_BiLSTM_1',
    'CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CNN_BiGRU', 'CBiLSTM', 'CGRU'
]


def load_all_data():
    global ALL_DATA
    if ALL_DATA is None:
        data_path = os.path.join(DATA_DIR, 'analysis_data.json')
        if os.path.exists(data_path):
            with open(data_path, 'r', encoding='utf-8') as f:
                ALL_DATA = json.load(f)
    return ALL_DATA


def get_model_category(model_name):
    for category, models in MODEL_CATEGORIES.items():
        if model_name in models:
            return category
    return 'other'


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})


@app.route('/api/models', methods=['GET'])
def get_models():
    category = request.args.get('category')
    
    if category and category in MODEL_CATEGORIES:
        models = MODEL_CATEGORIES[category]
    else:
        models = ALL_MODELS
    
    result = []
    for model_name in models:
        result.append({
            "name": model_name,
            "category": get_model_category(model_name)
        })
    
    return jsonify({
        "models": result,
        "categories": MODEL_CATEGORIES
    })


@app.route('/api/models/<model_name>/<task_type>', methods=['GET'])
def get_model_data(model_name, task_type):
    if model_name not in ALL_MODELS:
        return jsonify({"error": "Model not found"}), 404
    
    if task_type not in ['five', 'two']:
        return jsonify({"error": "Invalid task type. Use 'five' or 'two'"}), 400
    
    data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
    
    if not os.path.exists(data_path):
        return jsonify({"error": "Data not found"}), 404
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return jsonify(data)


@app.route('/api/models/<model_name>/<task_type>/confusion_matrix', methods=['GET'])
def get_confusion_matrix(model_name, task_type):
    data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
    
    if not os.path.exists(data_path):
        return jsonify({"error": "Data not found"}), 404
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return jsonify({
        "labels": data["labels"],
        "confusion_matrix": data["confusion_matrix"],
        "total_samples": data["total_samples"],
        "correct_predictions": data["correct_predictions"],
        "accuracy": data["accuracy"]
    })


@app.route('/api/models/<model_name>/<task_type>/error_samples', methods=['GET'])
def get_error_samples(model_name, task_type):
    true_label = request.args.get('true_label')
    pred_label = request.args.get('pred_label')
    
    data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
    
    if not os.path.exists(data_path):
        return jsonify({"error": "Data not found"}), 404
    
    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    error_samples = data["error_samples"]
    
    if true_label is not None:
        try:
            true_idx = int(true_label)
            error_samples = [s for s in error_samples if s["true_label_idx"] == true_idx]
        except ValueError:
            pass
    
    if pred_label is not None:
        try:
            pred_idx = int(pred_label)
            error_samples = [s for s in error_samples if s["pred_label_idx"] == pred_idx]
        except ValueError:
            pass
    
    return jsonify({
        "total_error_samples": len(error_samples),
        "error_samples": error_samples
    })


@app.route('/api/comparison', methods=['GET'])
def get_comparison():
    categories = request.args.getlist('category')
    models = request.args.getlist('model')
    task_type = request.args.get('task_type', 'five')
    
    result = []
    
    if categories:
        for cat in categories:
            if cat in MODEL_CATEGORIES:
                for model_name in MODEL_CATEGORIES[cat]:
                    data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
                    if os.path.exists(data_path):
                        with open(data_path, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        result.append({
                            "model_name": model_name,
                            "category": cat,
                            "accuracy": data["accuracy"],
                            "total_samples": data["total_samples"],
                            "correct_predictions": data["correct_predictions"]
                        })
    elif models:
        for model_name in models:
            if model_name in ALL_MODELS:
                data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
                if os.path.exists(data_path):
                    with open(data_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    result.append({
                        "model_name": model_name,
                        "category": get_model_category(model_name),
                        "accuracy": data["accuracy"],
                        "total_samples": data["total_samples"],
                        "correct_predictions": data["correct_predictions"]
                    })
    else:
        for model_name in ALL_MODELS:
            data_path = os.path.join(DATA_DIR, 'models', model_name, f'{task_type}_class.json')
            if os.path.exists(data_path):
                with open(data_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                result.append({
                    "model_name": model_name,
                    "category": get_model_category(model_name),
                    "accuracy": data["accuracy"],
                    "total_samples": data["total_samples"],
                    "correct_predictions": data["correct_predictions"]
                })
    
    return jsonify({
        "task_type": task_type,
        "comparisons": result
    })


if __name__ == '__main__':
    load_all_data()
    print("Starting Flask server on http://localhost:8000")
    app.run(debug=True, host='0.0.0.0', port=8000)
