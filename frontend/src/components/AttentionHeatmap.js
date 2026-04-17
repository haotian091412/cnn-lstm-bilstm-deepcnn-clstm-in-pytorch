import React, { useMemo } from 'react';

const AttentionHeatmap = ({ explanation }) => {
  if (!explanation || !explanation.word_importances) return null;

  const { word_importances, max_importance, min_importance } = explanation;

  const getColorForImportance = (importance, max, min) => {
    if (max === min) {
      return 'rgba(160, 174, 192, 0.3)';
    }
    
    const normalized = (importance - min) / (max - min);
    
    if (normalized > 0.75) {
      const intensity = Math.floor(150 + (normalized - 0.75) * 105 * 4);
      return `rgba(220, 38, 38, ${0.3 + normalized * 0.5})`;
    } else if (normalized > 0.5) {
      const intensity = Math.floor((normalized - 0.5) * 510);
      return `rgba(237, 137, 54, ${0.2 + normalized * 0.4})`;
    } else if (normalized > 0.25) {
      return `rgba(99, 179, 237, ${0.15 + normalized * 0.3})`;
    } else {
      return `rgba(160, 174, 192, ${0.1 + normalized * 0.2})`;
    }
  };

  const getTextColor = (backgroundColor) => {
    return '#2d3748';
  };

  const heatmapWords = useMemo(() => {
    return word_importances.map((item, index) => {
      const backgroundColor = getColorForImportance(
        item.importance, 
        max_importance, 
        min_importance
      );
      
      return {
        ...item,
        backgroundColor,
        textColor: getTextColor(backgroundColor),
        percentage: (item.importance * 100).toFixed(2)
      };
    });
  }, [word_importances, max_importance, min_importance]);

  return (
    <div className="heatmap-section">
      <h2>Word Importance Heatmap</h2>
      
      <div className="heatmap-legend">
        <span className="legend-label">Low Importance</span>
        <div 
          className="legend-gradient"
          style={{
            background: 'linear-gradient(to right, #ebf8ff, #bee3f8, #90cdf4, #63b3ed, #4299e1, #ed8936, #f6ad55, #fc8181, #f56565, #e53e3e)'
          }}
        />
        <span className="legend-label">High Importance</span>
      </div>

      <div className="heatmap-text">
        {heatmapWords.map((word, index) => (
          <span
            key={index}
            className="heatmap-word"
            style={{
              backgroundColor: word.backgroundColor,
              color: word.textColor,
              fontWeight: word.importance > max_importance * 0.5 ? '600' : '400'
            }}
          >
            {word.word}
            <span className="tooltip">
              Importance: {word.percentage}%
            </span>
          </span>
        ))}
      </div>

      <div style={{ marginTop: '1.5rem', paddingTop: '1rem', borderTop: '1px solid #e2e8f0' }}>
        <h3 style={{ marginBottom: '1rem', color: '#2d3748' }}>Top Important Words</h3>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
          {[...heatmapWords]
            .sort((a, b) => b.importance - a.importance)
            .slice(0, 5)
            .map((word, index) => (
              <div
                key={index}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  padding: '0.5rem 1rem',
                  backgroundColor: word.backgroundColor,
                  borderRadius: '20px',
                  fontSize: '0.9rem'
                }}
              >
                <span style={{ fontWeight: '600' }}>{index + 1}.</span>
                <span style={{ fontWeight: '500' }}>{word.word}</span>
                <span style={{ 
                  fontSize: '0.8rem', 
                  opacity: 0.8,
                  marginLeft: '0.25rem'
                }}>
                  ({word.percentage}%)
                </span>
              </div>
            ))}
        </div>
      </div>
    </div>
  );
};

export default AttentionHeatmap;
