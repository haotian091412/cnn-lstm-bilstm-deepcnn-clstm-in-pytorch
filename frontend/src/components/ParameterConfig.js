import React from 'react';
import { Form, InputNumber, Row, Col, Slider, Tooltip } from 'antd';
import { QuestionCircleOutlined } from '@ant-design/icons';
import './ParameterConfig.css';

const ParameterConfig = ({ config, onChange, disabled }) => {
  const [form] = Form.useForm();

  const handleLearningRateChange = (value) => {
    onChange('learningRate', value);
  };

  const handleBatchSizeChange = (value) => {
    onChange('batchSize', value);
  };

  const handleEpochsChange = (value) => {
    onChange('epochs', value);
  };

  const handleDropoutChange = (value) => {
    onChange('dropout', value);
  };

  const learningRateMarks = {
    0.0001: '1e-4',
    0.001: '1e-3',
    0.01: '1e-2',
    0.1: '0.1',
  };

  const dropoutMarks = {
    0: '0',
    0.25: '0.25',
    0.5: '0.5',
    0.75: '0.75',
    1: '1',
  };

  return (
    <div className="parameter-config">
      <Form
        form={form}
        layout="vertical"
        className="config-form"
        initialValues={{
          learningRate: config.learningRate,
          batchSize: config.batchSize,
          epochs: config.epochs,
          dropout: config.dropout,
        }}
      >
        <Row gutter={[24, 0]}>
          <Col xs={24} lg={12}>
            <Form.Item
              label={
                <span className="form-label">
                  Learning Rate (学习率)
                  <Tooltip title="控制模型参数更新的步长，较小值训练更稳定但收敛慢">
                    <QuestionCircleOutlined className="help-icon" />
                  </Tooltip>
                </span>
              }
              name="learningRate"
              className="config-item"
            >
              <div className="slider-with-input">
                <Slider
                  min={0.0001}
                  max={0.1}
                  step={0.0001}
                  marks={learningRateMarks}
                  value={config.learningRate}
                  onChange={handleLearningRateChange}
                  disabled={disabled}
                  className="config-slider"
                />
                <InputNumber
                  min={0.0001}
                  max={0.1}
                  step={0.0001}
                  value={config.learningRate}
                  onChange={handleLearningRateChange}
                  disabled={disabled}
                  className="config-input"
                  decimal={4}
                />
              </div>
            </Form.Item>
          </Col>

          <Col xs={24} lg={12}>
            <Form.Item
              label={
                <span className="form-label">
                  Dropout (随机失活)
                  <Tooltip title="防止过拟合的正则化技术，表示神经元被随机丢弃的概率">
                    <QuestionCircleOutlined className="help-icon" />
                  </Tooltip>
                </span>
              }
              name="dropout"
              className="config-item"
            >
              <div className="slider-with-input">
                <Slider
                  min={0}
                  max={1}
                  step={0.05}
                  marks={dropoutMarks}
                  value={config.dropout}
                  onChange={handleDropoutChange}
                  disabled={disabled}
                  className="config-slider"
                />
                <InputNumber
                  min={0}
                  max={1}
                  step={0.05}
                  value={config.dropout}
                  onChange={handleDropoutChange}
                  disabled={disabled}
                  className="config-input"
                  decimal={2}
                />
              </div>
            </Form.Item>
          </Col>

          <Col xs={24} lg={12}>
            <Form.Item
              label={
                <span className="form-label">
                  Batch Size (批次大小)
                  <Tooltip title="每次训练时传入网络的样本数量，影响训练速度和稳定性">
                    <QuestionCircleOutlined className="help-icon" />
                  </Tooltip>
                </span>
              }
              name="batchSize"
              className="config-item"
            >
              <div className="input-group">
                <InputNumber
                  min={1}
                  max={256}
                  step={1}
                  value={config.batchSize}
                  onChange={handleBatchSizeChange}
                  disabled={disabled}
                  className="config-input-large"
                  size="large"
                />
                <span className="input-unit">samples</span>
              </div>
              <div className="quick-select">
                <span className="quick-label">快速选择:</span>
                {[8, 16, 32, 64, 128].map((size) => (
                  <span
                    key={size}
                    className={`quick-option ${config.batchSize === size ? 'active' : ''} ${disabled ? 'disabled' : ''}`}
                    onClick={() => !disabled && handleBatchSizeChange(size)}
                  >
                    {size}
                  </span>
                ))}
              </div>
            </Form.Item>
          </Col>

          <Col xs={24} lg={12}>
            <Form.Item
              label={
                <span className="form-label">
                  Epochs (训练轮数)
                  <Tooltip title="整个训练数据集完整遍历的次数">
                    <QuestionCircleOutlined className="help-icon" />
                  </Tooltip>
                </span>
              }
              name="epochs"
              className="config-item"
            >
              <div className="input-group">
                <InputNumber
                  min={1}
                  max={10000}
                  step={1}
                  value={config.epochs}
                  onChange={handleEpochsChange}
                  disabled={disabled}
                  className="config-input-large"
                  size="large"
                />
                <span className="input-unit">rounds</span>
              </div>
              <div className="quick-select">
                <span className="quick-label">快速选择:</span>
                {[100, 200, 500, 1000, 2000].map((epoch) => (
                  <span
                    key={epoch}
                    className={`quick-option ${config.epochs === epoch ? 'active' : ''} ${disabled ? 'disabled' : ''}`}
                    onClick={() => !disabled && handleEpochsChange(epoch)}
                  >
                    {epoch}
                  </span>
                ))}
              </div>
            </Form.Item>
          </Col>
        </Row>
      </Form>

      <div className="config-summary">
        <div className="summary-item">
          <span className="summary-label">当前配置:</span>
          <span className="summary-value">
            LR={config.learningRate} | Batch={config.batchSize} | Epochs={config.epochs} | Dropout={config.dropout}
          </span>
        </div>
      </div>
    </div>
  );
};

export default ParameterConfig;
