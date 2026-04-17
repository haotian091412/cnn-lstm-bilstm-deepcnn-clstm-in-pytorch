from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import json
import os

app = Flask(__name__)
CORS(app)

DATA_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'model_data.json')

def load_model_data():
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def filter_models(data, model_name):
    if model_name:
        return [item for item in data if model_name.lower() in item['model_name'].lower()]
    return data

def sort_models(data, sort_by, sort_order):
    if sort_by:
        reverse = (sort_order == 'desc')
        try:
            return sorted(data, key=lambda x: x[sort_by], reverse=reverse)
        except KeyError:
            pass
    return data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/models', methods=['GET'])
def get_models():
    model_name = request.args.get('model_name', '')
    sort_by = request.args.get('sort_by', '')
    sort_order = request.args.get('sort_order', 'asc')
    
    data = load_model_data()
    filtered_data = filter_models(data, model_name)
    sorted_data = sort_models(filtered_data, sort_by, sort_order)
    
    return jsonify({
        'success': True,
        'data': sorted_data,
        'count': len(sorted_data)
    })

@app.route('/api/models/<int:model_id>', methods=['GET'])
def get_model_by_id(model_id):
    data = load_model_data()
    for item in data:
        if item['id'] == model_id:
            return jsonify({
                'success': True,
                'data': item
            })
    
    return jsonify({
        'success': False,
        'message': 'Model not found'
    }), 404

@app.route('/api/models/names', methods=['GET'])
def get_unique_model_names():
    data = load_model_data()
    names = sorted(list(set([item['model_name'] for item in data])))
    return jsonify({
        'success': True,
        'data': names
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
