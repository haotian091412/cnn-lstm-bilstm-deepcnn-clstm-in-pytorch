#!/bin/bash

echo "=========================================="
echo "Embedding Visualization System"
echo "=========================================="

echo ""
echo "Checking Python dependencies..."
pip install -q flask flask-cors scikit-learn

echo ""
echo "Starting the visualization server..."
echo "Server will be available at: http://localhost:5000"
echo ""

python app.py
