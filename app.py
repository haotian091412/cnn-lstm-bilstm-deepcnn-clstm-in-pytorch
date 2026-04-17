# coding=utf-8
from flask import Flask, render_template, request, jsonify
import os
import sys
import numpy as np
from model_explainer.explainer import ModelExplainer

app = Flask(__name__)
app.secret_key = 'model_interpretability_demo'

explainer = ModelExplainer()

@app.route('/')
def index():
    available_models = explainer.get_available_models()
    return render_template('index.html', models=available_models)

@app.route('/explain', methods=['POST'])
def explain():
    text = request.form.get('text', '')
    model_name = request.form.get('model', 'CNN')
    
    if not text.strip():
        return jsonify({'error': 'Please provide some text to analyze'})
    
    try:
        result = explainer.explain_text(text, model_name)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/compare', methods=['POST'])
def compare():
    text = request.form.get('text', '')
    models = request.form.getlist('models[]')
    
    if not text.strip():
        return jsonify({'error': 'Please provide some text to analyze'})
    
    if len(models) < 2:
        return jsonify({'error': 'Please select at least 2 models to compare'})
    
    try:
        results = explainer.compare_models(text, models)
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/api/models')
def get_models():
    models = explainer.get_available_models()
    return jsonify({'models': models})

if __name__ == '__main__':
    print("Starting Model Interpretability Web App...")
    print("Available models:", explainer.get_available_models())
    app.run(debug=True, host='0.0.0.0', port=8080)
