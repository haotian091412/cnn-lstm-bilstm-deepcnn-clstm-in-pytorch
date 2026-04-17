import React from 'react';

const modelDescriptions = {
  'CNN': 'Convolutional Neural Network - Uses kernel filters to capture local patterns',
  'BiLSTM': 'Bidirectional LSTM - Captures context from both directions',
  'BiGRU': 'Bidirectional GRU - Similar to LSTM but with simplified architecture',
  'LSTM': 'Long Short-Term Memory - Captures sequential dependencies',
  'GRU': 'Gated Recurrent Unit - Lightweight alternative to LSTM'
};

const ModelSelector = ({ availableModels, selectedModels, onModelToggle, multiSelect }) => {
  return (
    <div className="model-selector-container">
      <h3 style={{ marginBottom: '1rem', color: '#2d3748' }}>
        {multiSelect ? 'Select Models to Compare' : 'Select Model'}
      </h3>
      <div className="model-selector">
        {availableModels.map((model) => (
          <label
            key={model}
            className={`model-option ${selectedModels.includes(model) ? 'selected' : ''}`}
          >
            <input
              type={multiSelect ? 'checkbox' : 'radio'}
              name="model"
              value={model}
              checked={selectedModels.includes(model)}
              onChange={() => onModelToggle(model)}
            />
            <div>
              <div className="model-label">{model}</div>
              <div className="model-desc">{modelDescriptions[model] || model}</div>
            </div>
          </label>
        ))}
      </div>
    </div>
  );
};

export default ModelSelector;
