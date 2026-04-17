import React from 'react';
import { Card, Row, Col, Tag, Empty } from 'antd';
import {
  CheckCircleOutlined,
  RobotOutlined,
  ApiOutlined,
  ThunderboltOutlined,
} from '@ant-design/icons';
import './ModelSelector.css';

const ModelSelector = ({ models, selectedModel, onChange, disabled }) => {
  if (models.length === 0) {
    return <Empty description="暂无可用模型" />;
  }

  const getModelIcon = (value) => {
    if (value.includes('CNN')) return <ApiOutlined />;
    if (value.includes('LSTM') || value.includes('GRU')) return <ThunderboltOutlined />;
    return <RobotOutlined />;
  };

  const getModelCategory = (value) => {
    if (value.includes('CNN') && !value.includes('LSTM') && !value.includes('GRU')) {
      return 'CNN';
    }
    if (value.includes('LSTM')) return 'LSTM';
    if (value.includes('GRU')) return 'GRU';
    return 'Other';
  };

  const getCategoryColor = (category) => {
    switch (category) {
      case 'CNN':
        return 'blue';
      case 'LSTM':
        return 'green';
      case 'GRU':
        return 'purple';
      default:
        return 'default';
    }
  };

  return (
    <div className="model-selector">
      <Row gutter={[12, 12]}>
        {models.map((model) => {
          const isSelected = selectedModel === model.value;
          const category = getModelCategory(model.value);
          
          return (
            <Col xs={12} sm={8} lg={6} key={model.value}>
              <Card
                className={`model-card ${isSelected ? 'selected' : ''} ${disabled ? 'disabled' : ''}`}
                hoverable={!disabled}
                onClick={() => !disabled && onChange(model.value)}
                size="small"
              >
                <div className="model-card-content">
                  <div className="model-header">
                    <div className="model-icon">
                      {getModelIcon(model.value)}
                    </div>
                    {isSelected && (
                      <CheckCircleOutlined className="selected-icon" />
                    )}
                  </div>
                  
                  <div className="model-info">
                    <h4 className="model-name">{model.label}</h4>
                    <Tag color={getCategoryColor(category)} className="model-tag">
                      {category}
                    </Tag>
                  </div>
                  
                  <p className="model-description">{model.description}</p>
                </div>
              </Card>
            </Col>
          );
        })}
      </Row>
      
      {selectedModel && (
        <div className="selected-summary">
          <span className="selected-label">当前选择:</span>
          <span className="selected-model-name">{selectedModel}</span>
        </div>
      )}
    </div>
  );
};

export default ModelSelector;
