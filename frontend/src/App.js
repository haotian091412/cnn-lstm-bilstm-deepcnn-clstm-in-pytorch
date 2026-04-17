import React, { useState, useEffect } from 'react';
import axios from 'axios';
import TextInput from './components/TextInput';
import ModelSelector from './components/ModelSelector';
import ClassificationResult from './components/ClassificationResult';
import AttentionHeatmap from './components/AttentionHeatmap';
import ModelComparison from './components/ModelComparison';
import SampleTexts from './components/SampleTexts';
import './App.css';

const API_BASE_URL = 'http://localhost:5000/api';

function App() {
  const [text, setText] = useState('');
  const [selectedModels, setSelectedModels] = useState(['CNN']);
  const [availableModels, setAvailableModels] = useState([]);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [comparisonMode, setComparisonMode] = useState(false);
  const [error, setError] = useState(null);
  const [sampleTexts, setSampleTexts] = useState([]);
  const [useMockData, setUseMockData] = useState(true);

  useEffect(() => {
    fetchModels();
    fetchSampleTexts();
  }, []);

  const fetchModels = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/models`);
      setAvailableModels(response.data.available_models || ['CNN', 'BiLSTM', 'BiGRU']);
    } catch (err) {
      console.log('Using default models list');
      setAvailableModels(['CNN', 'BiLSTM', 'BiGRU', 'LSTM', 'GRU']);
    }
  };

  const fetchSampleTexts = async () => {
    try {
      const response = await axios.get(`${API_BASE_URL}/sample-texts`);
      setSampleTexts(response.data.samples || []);
    } catch (err) {
      setSampleTexts([
        { text: "This movie is absolutely wonderful with amazing performances.", expected: 'positive' },
        { text: "I found this film to be quite boring and disappointing.", expected: 'negative' }
      ]);
    }
  };

  const generateMockExplanation = (inputText, modelName) => {
    const words = inputText.split(/\s+/).filter(w => w.length > 0);
    const importance = words.map(() => Math.random());
    const sum = importance.reduce((a, b) => a + b, 0);
    const normalized = importance.map(i => i / sum);
    
    const isPositive = inputText.toLowerCase().includes('good') || 
                       inputText.toLowerCase().includes('great') ||
                       inputText.toLowerCase().includes('wonderful') ||
                       inputText.toLowerCase().includes('amazing') ||
                       inputText.toLowerCase().includes('excellent');
    
    const prediction = isPositive ? 1 : 0;
    const confidence = 0.7 + Math.random() * 0.25;
    
    const wordImportances = words.map((word, idx) => ({
      word: word,
      importance: normalized[idx],
      normalized_importance: normalized[idx]
    }));

    return {
      model: modelName,
      text: inputText,
      words: words,
      prediction: prediction,
      prediction_label: prediction === 1 ? 'positive' : 'negative',
      confidence: confidence,
      word_importances: wordImportances,
      max_importance: Math.max(...normalized),
      min_importance: Math.min(...normalized)
    };
  };

  const handleExplain = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyze');
      return;
    }

    setLoading(true);
    setError(null);
    setResults(null);

    try {
      if (useMockData) {
        const mockResults = selectedModels.map(model => 
          generateMockExplanation(text, model)
        );
        setResults({
          single: mockResults[0],
          comparisons: mockResults
        });
      } else if (comparisonMode && selectedModels.length > 1) {
        const response = await axios.post(`${API_BASE_URL}/compare`, {
          text: text,
          models: selectedModels
        });
        setResults({
          comparisons: response.data.comparisons,
          single: response.data.comparisons[0]
        });
      } else {
        const response = await axios.post(`${API_BASE_URL}/explain`, {
          text: text,
          model: selectedModels[0]
        });
        setResults({
          single: response.data,
          comparisons: [response.data]
        });
      }
    } catch (err) {
      setError('Failed to get explanation. Using mock data instead.');
      const mockResults = selectedModels.map(model => 
        generateMockExplanation(text, model)
      );
      setResults({
        single: mockResults[0],
        comparisons: mockResults
      });
    } finally {
      setLoading(false);
    }
  };

  const handleSampleSelect = (sampleText) => {
    setText(sampleText);
  };

  const handleModelToggle = (model) => {
    if (selectedModels.includes(model)) {
      if (selectedModels.length > 1) {
        setSelectedModels(selectedModels.filter(m => m !== model));
      }
    } else {
      setSelectedModels([...selectedModels, model]);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>Model Interpretability Visualization</h1>
        <p className="subtitle">Text Classification - Word Importance Analysis</p>
      </header>

      <main className="main-content">
        <div className="control-panel">
          <div className="mode-toggle">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={useMockData}
                onChange={(e) => setUseMockData(e.target.checked)}
              />
              <span className="toggle-text">Use Mock Data (Demo Mode)</span>
            </label>
            {availableModels.length > 1 && (
              <label className="toggle-label">
                <input
                  type="checkbox"
                  checked={comparisonMode}
                  onChange={(e) => setComparisonMode(e.target.checked)}
                />
                <span className="toggle-text">Compare Multiple Models</span>
              </label>
            )}
          </div>

          <ModelSelector
            availableModels={availableModels}
            selectedModels={selectedModels}
            onModelToggle={handleModelToggle}
            multiSelect={comparisonMode}
          />
        </div>

        <SampleTexts
          samples={sampleTexts}
          onSampleSelect={handleSampleSelect}
        />

        <TextInput
          text={text}
          onTextChange={setText}
          onSubmit={handleExplain}
          loading={loading}
        />

        {error && (
          <div className="error-message">
            {error}
          </div>
        )}

        {results && (
          <div className="results-section">
            {comparisonMode && results.comparisons.length > 1 ? (
              <ModelComparison comparisons={results.comparisons} />
            ) : (
              <div className="single-result">
                <ClassificationResult result={results.single} />
                <AttentionHeatmap explanation={results.single} />
              </div>
            )}
          </div>
        )}

        <div className="info-section">
          <h2>About This Tool</h2>
          <div className="info-cards">
            <div className="info-card">
              <h3>Gradient-Based Explanation</h3>
              <p>
                This tool uses gradient-based methods to determine which words 
                contribute most to the model's classification decision. The 
                gradients of the output with respect to the input embeddings 
                are used to calculate word importance.
              </p>
            </div>
            <div className="info-card">
              <h3>Attention Heatmap</h3>
              <p>
                The heatmap visualization shows word importance using color 
                intensity. Warmer colors (red/orange) indicate higher importance, 
                while cooler colors (blue/green) indicate lower importance.
              </p>
            </div>
            <div className="info-card">
              <h3>Model Comparison</h3>
              <p>
                Enable comparison mode to see how different models (CNN, BiLSTM, 
                BiGRU, etc.) interpret the same text differently. This helps 
                understand model behavior and identify strengths/weaknesses.
              </p>
            </div>
          </div>
        </div>
      </main>

      <footer className="App-footer">
        <p>Model Interpretability Visualization Tool for Text Classification</p>
      </footer>
    </div>
  );
}

export default App;
