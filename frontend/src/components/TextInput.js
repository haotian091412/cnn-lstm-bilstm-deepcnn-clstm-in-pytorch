import React from 'react';

const TextInput = ({ text, onTextChange, onSubmit, loading }) => {
  const handleKeyPress = (e) => {
    if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
      onSubmit();
    }
  };

  return (
    <div className="text-input-section">
      <h2>Enter Text to Analyze</h2>
      <textarea
        className="text-input-area"
        value={text}
        onChange={(e) => onTextChange(e.target.value)}
        onKeyPress={handleKeyPress}
        placeholder="Enter a movie review or any text to analyze the model's decision...\n\nExample: 'This movie is absolutely wonderful with amazing performances and a great storyline.'"
        rows={4}
      />
      <div className="input-actions">
        <span className="char-count">
          {text.length} characters | {text.split(/\s+/).filter(w => w.length > 0).length} words
        </span>
        <button
          className="analyze-btn"
          onClick={onSubmit}
          disabled={loading || !text.trim()}
        >
          {loading ? 'Analyzing...' : 'Analyze Text'}
        </button>
      </div>
    </div>
  );
};

export default TextInput;
