# coding=utf-8
# @File : train_models.py
# @Description : Script to train multiple models for interpretability

import os
import sys
import shutil

def train_model(config_path, model_name):
    """
    Train a single model with given config
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name} model...")
    print(f"{'='*60}\n")
    
    # Create snapshot directory
    snapshot_dir = f"trained_models/{model_name.lower()}"
    if not os.path.exists(snapshot_dir):
        os.makedirs(snapshot_dir)
    
    # Copy config to snapshot dir
    shutil.copy(config_path, os.path.join(snapshot_dir, 'config.cfg'))
    
    # Run training
    import subprocess
    result = subprocess.run([
        sys.executable, 'main.py',
        '--config_file', config_path
    ])
    
    return result.returncode

def main():
    """
    Train all configured models
    """
    models_to_train = [
        ('Config/config_cnn.cfg', 'CNN'),
        ('Config/config_bilstm.cfg', 'BiLSTM'),
        ('Config/config_bigru.cfg', 'BiGRU'),
    ]
    
    print("Model Interpretability - Training Script")
    print("====================================")
    print("This script will train multiple models for interpretability visualization.")
    print(f"Models to train: CNN, BiLSTM, BiGRU")
    print(f"Estimated time: ~30-60 minutes depending on hardware\n")
    
    # Create trained_models directory
    if not os.path.exists('trained_models'):
        os.makedirs('trained_models')
    
    results = []
    
    for config_path, model_name in models_to_train:
        if os.path.exists(config_path):
            try:
                code = train_model(config_path, model_name)
                results.append((model_name, code))
            except Exception as e:
                print(f"Error training {model_name}: {e}")
                results.append((model_name, -1))
        else:
            print(f"Config file not found: {config_path}")
            results.append((model_name, -1))
    
    # Summary
    print("\n" + '='*60)
    print("Training Summary")
    print('='*60)
    for model_name, code in results:
        status = "SUCCESS" if code == 0 else "FAILED"
        print(f"{model_name}: {status}")

if __name__ == '__main__':
    main()
