import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, Legend } from 'recharts';
import AttentionHeatmap from './AttentionHeatmap';
import ClassificationResult from './ClassificationResult';

const ModelComparison = ({ comparisons }) => {
  if (!comparisons || comparisons.length === 0) return null;

  const comparisonChartData = comparisons.map((comp, idx) => {
    const isPositive = comp.prediction_label === 'positive' || 
                        comp.prediction_label === 'very positive';
    return {
      model: comp.model,
      confidence: (comp.confidence * 100),
      prediction: comp.prediction_label,
      isPositive
    };
  });

  const getWordImportanceComparison = () => {
    if (comparisons.length === 0) return [];
    
    const firstModel = comparisons[0];
    const words = firstModel.words;
    
    return words.map((word, wordIdx) => {
      const dataPoint = { word };
      comparisons.forEach((comp) => {
        const wordImp = comp.word_importances[wordIdx];
        dataPoint[comp.model] = wordImp ? wordImp.importance * 100 : 0;
      });
      return dataPoint;
    });
  };

  const modelColors = {
    'CNN': '#667eea',
    'BiLSTM': '#764ba2',
    'BiGRU': '#48bb78',
    'LSTM': '#ed8936',
    'GRU': '#e53e3e'
  };

  return (
    <div className="model-comparison">
      <div className="comparison-header">
        <h2>Model Comparison</h2>
        <p>Comparing {comparisons.length} models on the same input text</p>
      </div>

      <div style={{ 
        background: 'white', 
        borderRadius: '12px', 
        padding: '1.5rem', 
        marginBottom: '2rem',
        boxShadow: '0 4px 6px rgba(0, 0, 0, 0.1)'
      }}>
        <h3 style={{ marginBottom: '1rem', color: '#2d3748' }}>Confidence Comparison</h3>
        <ResponsiveContainer width="100%" height={250}>
          <BarChart data={comparisonChartData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="model" />
            <YAxis domain={[0, 100]} unit="%" />
            <Tooltip 
              formatter={(value, name) => {
                if (name === 'confidence') {
                  return [`${value.toFixed(1)}%`, 'Confidence'];
                }
                return [value, name];
              }}
              content={({ active, payload }) => {
                if (active && payload && payload.length) {
                  const data = payload[0].payload;
                  return (
                    <div style={{ 
                      background: 'white', 
                      padding: '0.75rem', 
                      borderRadius: '8px',
                      border: '1px solid #e2e8f0',
                      boxShadow: '0 2px 4px rgba(0,0,0,0.1)'
                    }}>
                      <p style={{ fontWeight: '600', marginBottom: '0.5rem' }}>
                        {data.model}
                      </p>
                      <p>Prediction: <span style={{ 
                        color: data.isPositive ? '#38a169' : '#e53e3e',
                        fontWeight: '600'
                      }}>{data.prediction}</span></p>
                      <p>Confidence: <span style={{ fontWeight: '600' }}>
                        {data.confidence.toFixed(1)}%
                      </span></p>
                    </div>
                  );
                }
                return null;
              }}
            />
            <Bar dataKey="confidence" radius={[4, 4, 0, 0]}>
              {comparisonChartData.map((entry, index) => (
                <Cell 
                  key={`cell-${index}`} 
                  fill={modelColors[entry.model] || '#667eea'} 
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      {comparisons.length >= 2 && (
        <div style={{ 
          background: 'white', 
          borderRadius: '12px', 
          padding: '1.5rem', 
          marginBottom: '2rem',
          boxShadow: '0 4px 6px rgba(0, 0, 0, 0.1)'
        }}>
          <h3 style={{ marginBottom: '1rem', color: '#2d3748' }}>Word Importance Comparison (per Word)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={getWordImportanceComparison()}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="word" />
              <YAxis unit="%" />
              <Tooltip 
                formatter={(value) => [`${value.toFixed(2)}%`, 'Importance']}
              />
              <Legend />
              {comparisons.map((comp, idx) => (
                <Bar 
                  key={comp.model}
                  dataKey={comp.model} 
                  fill={modelColors[comp.model] || '#667eea'}
                />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      <div className="comparison-models">
        {comparisons.map((comp, index) => {
          const isPositive = comp.prediction_label === 'positive' || 
                            comp.prediction_label === 'very positive';
          
          return (
            <div key={index} className="comparison-card">
              <div className="model-name">
                <h3>{comp.model}</h3>
                <span className={`model-prediction ${isPositive ? 'positive' : 'negative'}`}>
                  {comp.prediction_label}
                </span>
              </div>
              
              <div className="comparison-summary">
                <div className="comparison-summary-item">
                  <div className="label">Confidence</div>
                  <div className="value">
                    {(comp.confidence * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="comparison-summary-item">
                  <div className="label">Words</div>
                  <div className="value">
                    {comp.words?.length || 0}
                  </div>
                </div>
              </div>

              <div style={{ marginTop: '1rem' }}>
                <h4 style={{ marginBottom: '0.75rem', color: '#2d3748' }}>
                  Word Importance Heatmap
                </h4>
                <div className="heatmap-text" style={{ 
                  padding: '0.75rem',
                  fontSize: '0.9rem',
                  lineHeight: '1.8'
                }}>
                  {comp.word_importances?.map((item, wordIdx) => {
                    const maxImp = comp.max_importance || 1;
                    const minImp = comp.min_importance || 0;
                    const normalized = maxImp === minImp ? 0.5 : 
                      (item.importance - minImp) / (maxImp - minImp);
                    
                    let bgColor = normalized > 0.75 ? 
                      `rgba(220, 38, 38, ${0.3 + normalized * 0.5})` :
                      normalized > 0.5 ? 
                      `rgba(237, 137, 54, ${0.2 + normalized * 0.4})` :
                      normalized > 0.25 ?
                      `rgba(99, 179, 237, ${0.15 + normalized * 0.3})` :
                      `rgba(160, 174, 192, ${0.1 + normalized * 0.2})`;

                    return (
                      <span
                        key={wordIdx}
                        style={{
                          display: 'inline-flex',
                          padding: '0.15rem 0.35rem',
                          margin: '0.1rem',
                          borderRadius: '3px',
                          backgroundColor: bgColor,
                          cursor: 'help',
                          position: 'relative'
                        }}
                      >
                        {item.word}
                      </span>
                    );
                  })}
                </div>
              </div>
            </div>
          );
        })}
      </div>

      <div style={{ 
        background: 'white', 
        borderRadius: '12px', 
        padding: '1.5rem',
        marginTop: '2rem',
        boxShadow: '0 4px 6px rgba(0, 0, 0, 0.1)'
      }}>
        <h3 style={{ marginBottom: '1rem', color: '#2d3748' }}>Prediction Summary</h3>
        <div style={{ 
          display: 'grid', 
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '1rem'
        }}>
          {comparisons.map((comp, index) => {
            const isPositive = comp.prediction_label === 'positive' || 
                              comp.prediction_label === 'very positive';
            
            return (
              <div key={index} style={{
                padding: '1rem',
                borderRadius: '8px',
                textAlign: 'center',
                background: isPositive ? '#f0fff4' : '#fff5f5'
              }}>
                <div style={{ 
                  fontWeight: '600', 
                  marginBottom: '0.5rem',
                  color: '#2d3748'
                }}>
                  {comp.model}
                </div>
                <div style={{ 
                  fontSize: '1.2rem', 
                  fontWeight: '700',
                  color: isPositive ? '#38a169' : '#e53e3e'
                }}>
                  {comp.prediction_label}
                </div>
                <div style={{ 
                  fontSize: '0.9rem', 
                  marginTop: '0.25rem',
                  color: '#4a5568'
                }}>
                  {(comp.confidence * 100).toFixed(1)}% confidence
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export default ModelComparison;
