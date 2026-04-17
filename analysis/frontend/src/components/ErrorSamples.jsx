import React from 'react';
import PropTypes from 'prop-types';
import { Empty, Tag } from 'antd';

const ErrorSamples = ({ samples, selectedCell, loading }) => {
  if (loading) {
    return (
      <div className="loading-container">
        <p>Loading error samples...</p>
      </div>
    );
  }

  if (!samples || samples.length === 0) {
    return (
      <div>
        {selectedCell ? (
          <div className="empty-state">
            <Empty
              description={
                <span>
                  No misclassification samples found for<br />
                  <strong>{selectedCell.trueLabel}</strong> → <strong>{selectedCell.predLabel}</strong>
                </span>
              }
            />
          </div>
        ) : (
          <div className="empty-state">
            <Empty
              description={
                <span>
                  Click on a cell in the confusion matrix<br />
                  to view misclassification samples
                </span>
              }
            />
          </div>
        )}
      </div>
    );
  }

  return (
    <div>
      {selectedCell && (
        <div className="highlight-info">
          <strong>Selected:</strong> True label <Tag color="blue">{selectedCell.trueLabel}</Tag> 
          {' '}→ Predicted label <Tag color="red">{selectedCell.predLabel}</Tag>
          {' '}({selectedCell.count} samples)
        </div>
      )}
      
      <div style={{ marginBottom: 12, color: '#666', fontSize: 13 }}>
        Showing <strong>{samples.length}</strong> samples
      </div>

      {samples.map((sample, index) => (
        <div key={sample.id || index} className="sample-item">
          <div className="sample-text">"{sample.text}"</div>
          <div className="sample-labels">
            <div className="label-item">
              <span className="label-name">True:</span>
              <span className="label-value true-label">{sample.true_label}</span>
            </div>
            <div className="label-item">
              <span className="label-name">Predicted:</span>
              <span className="label-value pred-label">{sample.pred_label}</span>
            </div>
            {sample.confidence !== undefined && (
              <div className="label-item">
                <span className="label-name">Confidence:</span>
                <span className="label-value confidence">
                  {(sample.confidence * 100).toFixed(1)}%
                </span>
              </div>
            )}
          </div>
        </div>
      ))}
    </div>
  );
};

ErrorSamples.propTypes = {
  samples: PropTypes.arrayOf(
    PropTypes.shape({
      id: PropTypes.oneOfType([PropTypes.string, PropTypes.number]),
      text: PropTypes.string,
      true_label: PropTypes.string,
      true_label_idx: PropTypes.number,
      pred_label: PropTypes.string,
      pred_label_idx: PropTypes.number,
      confidence: PropTypes.number
    })
  ),
  selectedCell: PropTypes.shape({
    true: PropTypes.number,
    trueLabel: PropTypes.string,
    pred: PropTypes.number,
    predLabel: PropTypes.string,
    count: PropTypes.number
  }),
  loading: PropTypes.bool
};

ErrorSamples.defaultProps = {
  samples: [],
  loading: false
};

export default ErrorSamples;
