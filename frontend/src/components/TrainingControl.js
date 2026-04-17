import React from 'react';
import { Button, Row, Col, Alert, Space, Tag } from 'antd';
import {
  PlayCircleOutlined,
  StopOutlined,
  PauseCircleOutlined,
  WarningOutlined,
} from '@ant-design/icons';
import './TrainingControl.css';

const TrainingControl = ({ isTraining, selectedModel, onStart, onStop }) => {
  const canStart = selectedModel && !isTraining;

  return (
    <div className="training-control">
      <Row gutter={[24, 24]} align="middle">
        <Col xs={24} md={12}>
          <div className="status-section">
            <Space size="middle">
              <span className="status-label">训练状态:</span>
              {isTraining ? (
                <Tag color="processing" icon={<PlayCircleOutlined spin />} className="status-tag">
                  训练中
                </Tag>
              ) : (
                <Tag color="default" className="status-tag">
                  空闲
                </Tag>
              )}
            </Space>
          </div>
        </Col>

        <Col xs={24} md={12}>
          <div className="button-section">
            <Space size="middle">
              <Button
                type="primary"
                size="large"
                icon={<PlayCircleOutlined />}
                onClick={onStart}
                disabled={!canStart}
                className="control-btn start-btn"
              >
                开始训练
              </Button>
              
              <Button
                danger
                size="large"
                icon={<StopOutlined />}
                onClick={onStop}
                disabled={!isTraining}
                className="control-btn stop-btn"
              >
                停止训练
              </Button>
            </Space>
          </div>
        </Col>
      </Row>

      {!selectedModel && !isTraining && (
        <Alert
          message="请先选择模型"
          description="在开始训练之前，请从上方模型选择区域选择一个模型进行训练。"
          type="warning"
          showIcon
          icon={<WarningOutlined />}
          className="control-alert"
        />
      )}

      {isTraining && (
        <Alert
          message="训练进行中"
          description="模型正在训练中，您可以查看下方训练状态区域了解实时进度。如需停止训练，请点击上方停止按钮。"
          type="info"
          showIcon
          className="control-alert"
        />
      )}

      {selectedModel && !isTraining && (
        <div className="ready-info">
          <Space size="small">
            <Tag color="success" className="ready-tag">
              已就绪
            </Tag>
            <span className="ready-text">
              已选择模型: <strong>{selectedModel}</strong>，点击「开始训练」按钮启动训练
            </span>
          </Space>
        </div>
      )}
    </div>
  );
};

export default TrainingControl;
