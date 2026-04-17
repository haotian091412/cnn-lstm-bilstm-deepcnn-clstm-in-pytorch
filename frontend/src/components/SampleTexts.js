import React from 'react';

const SampleTexts = ({ samples, onSampleSelect }) => {
  if (!samples || samples.length === 0) return null;

  const getExpectedClass = (expected) => {
    const lower = expected?.toLowerCase() || '';
    if (lower.includes('positive')) return 'positive';
    if (lower.includes('negative')) return 'negative';
    return 'neutral';
  };

  return (
    <div className="sample-texts-section">
      <h2>Sample Texts (Click to use)</h2>
      <div className="sample-texts-grid">
        {samples.map((sample, index) => (
          <div
            key={index}
            className="sample-card"
            onClick={() => onSampleSelect(sample.text)}
          >
            <div className="sample-text">{sample.text}</div>
            <span className={`sample-expected ${getExpectedClass(sample.expected)}`}>
              Expected: {sample.expected}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};

export default SampleTexts;
