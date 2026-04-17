import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell } from 'recharts';

const ClassificationResult = ({ result }) => {
  if (!result) return null;

  const { prediction_label, confidence, probabilities, model } = result;
  const isPositive = prediction_label === 'positive' || prediction_label === 'very positive';

  const chartData = probabilities ? probabilities.map((prob, idx) => ({
    name: idx === 0 ? 'Negative' : idx === 1 ? 'Positive' : `Class ${idx}`,
    probability: prob * 100
  })) : [];

  const barColors = ['#fc8181', '#68d391', '#f6ad55', '#63b3ed', '#b794f4'];

  return (
    <div className="classification-result">
      <h2>Classification Result {model ? `- ${model}` : ''}</h2>
      
      <div className="result-summary">
        <div className="result-item">
          <div className="label">Prediction</div>
          <div className={`value ${isPositive ? 'positive' : 'negative'}`}>
            {prediction_label}
          </div>
        </div>
        
        <div className="result-item">
          <div className="label">Confidence</div>
          <div className={`value ${isPositive ? 'positive' : 'negative'}`}>
            {(confidence * 100).toFixed(1)}%
          </div>
          <div className="confidence-bar">
            <div className="bar-container">
              <div 
                className={`bar-fill ${isPositive ? 'positive' : 'negative'}`}
                style={{ width: `${confidence * 100}%` }}
              />
            </div>
          </div>
        </div>
      </div>

      {chartData.length > 0 && (
        <div className="probabilities-chart">
          <h3>Class Probabilities</h3>
          <ResponsiveContainer width="100%" height={200}>
            <BarChart data={chartData} layout="vertical">
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis type="number" domain={[0, 100]} unit="%" />
              <YAxis type="category" dataKey="name" width={80} />
              <Tooltip 
                formatter={(value) => [`${value.toFixed(2)}%`, 'Probability']}
              />
              <Bar dataKey="probability" radius={[0, 4, 4, 0]}>
                {chartData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={barColors[index % barColors.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
};

export default ClassificationResult;
