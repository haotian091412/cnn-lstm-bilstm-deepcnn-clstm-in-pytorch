import React, { useEffect, useRef } from 'react';
import {
  Row,
  Col,
  Progress,
  Card,
  Statistic,
  Divider,
  Empty,
  Spin,
  Tag,
  Descriptions,
} from 'antd';
import {
  ClockCircleOutlined,
  FireOutlined,
  TrophyOutlined,
  ThunderboltOutlined,
  DashboardOutlined,
  CheckCircleOutlined,
  PauseCircleOutlined,
} from '@ant-design/icons';
import dayjs from 'dayjs';
import duration from 'dayjs/plugin/duration';
import './TrainingStatus.css';

dayjs.extend(duration);

const TrainingStatus = ({ isTraining, trainingStatus, logs, selectedModel, config }) => {
  const logContainerRef = useRef(null);

  useEffect(() => {
    if (logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [logs]);

  const currentEpoch = trainingStatus?.current_epoch || 0;
  const totalEpochs = trainingStatus?.total_epochs || config?.epochs || 0;
  const progress = totalEpochs > 0 ? (currentEpoch / totalEpochs) * 100 : 0;

  const formatDuration = (seconds) => {
    if (!seconds) return '--:--:--';
    const d = dayjs.duration(seconds, 'seconds');
    return `${String(d.hours()).padStart(2, '0')}:${String(d.minutes()).padStart(2, '0')}:${String(d.seconds()).padStart(2, '0')}`;
  };

  const getLogClass = (log) => {
    if (log.level === 'error') return 'log-error';
    if (log.level === 'warning') return 'log-warning';
    if (log.level === 'success') return 'log-success';
    if (log.level === 'info') return 'log-info';
    return 'log-default';
  };

  const getStatusIcon = () => {
    if (isTraining) return <Spin indicator={<ThunderboltOutlined spin />} />;
    if (trainingStatus?.completed) return <CheckCircleOutlined style={{ color: '#52c41a' }} />;
    return <PauseCircleOutlined style={{ color: '#8c8c8c' }} />;
  };

  const getStatusText = () => {
    if (isTraining) return '训练中';
    if (trainingStatus?.completed) return '已完成';
    return '空闲';
  };

  const getStatusColor = () => {
    if (isTraining) return 'processing';
    if (trainingStatus?.completed) return 'success';
    return 'default';
  };

  return (
    <div className="training-status">
      <Row gutter={[24, 24]}>
        <Col xs={24} lg={12}>
          <Card className="status-panel-card" size="small">
            <div className="status-header">
              <div className="status-icon-large">
                {getStatusIcon()}
              </div>
              <div className="status-info">
                <Tag color={getStatusColor()} className="status-tag-large">
                  {getStatusText()}
                </Tag>
                {selectedModel && (
                  <div className="current-model">
                    当前模型: <strong>{selectedModel}</strong>
                  </div>
                )}
              </div>
            </div>

            <Divider className="status-divider" />

            <div className="progress-section">
              <div className="progress-header">
                <span className="progress-label">训练进度</span>
                <span className="progress-value">
                  {currentEpoch} / {totalEpochs} Epochs
                </span>
              </div>
              <Progress
                percent={progress}
                status={isTraining ? 'active' : trainingStatus?.completed ? 'success' : 'normal'}
                strokeColor={{
                  '0%': '#1890ff',
                  '100%': '#722ed1',
                }}
                className="main-progress"
              />
            </div>

            <Divider className="status-divider" />

            <Row gutter={[16, 16]}>
              <Col xs={12} sm={6}>
                <div className="stat-card">
                  <div className="stat-icon" style={{ background: 'linear-gradient(135deg, #e6f7ff 0%, #bae7ff 100%)' }}>
                    <FireOutlined style={{ color: '#1890ff' }} />
                  </div>
                  <div className="stat-content">
                    <div className="stat-value">{trainingStatus?.current_epoch || 0}</div>
                    <div className="stat-label">当前 Epoch</div>
                  </div>
                </div>
              </Col>

              <Col xs={12} sm={6}>
                <div className="stat-card">
                  <div className="stat-icon" style={{ background: 'linear-gradient(135deg, #f6ffed 0%, #d9f7be 100%)' }}>
                    <TrophyOutlined style={{ color: '#52c41a' }} />
                  </div>
                  <div className="stat-content">
                    <div className="stat-value">
                      {trainingStatus?.best_accuracy 
                        ? (trainingStatus.best_accuracy * 100).toFixed(2) + '%'
                        : '--%'}
                    </div>
                    <div className="stat-label">最佳准确率</div>
                  </div>
                </div>
              </Col>

              <Col xs={12} sm={6}>
                <div className="stat-card">
                  <div className="stat-icon" style={{ background: 'linear-gradient(135deg, #fff7e6 0%, #ffd591 100%)' }}>
                    <DashboardOutlined style={{ color: '#fa8c16' }} />
                  </div>
                  <div className="stat-content">
                    <div className="stat-value">
                      {trainingStatus?.current_loss 
                        ? trainingStatus.current_loss.toFixed(4)
                        : '--'}
                    </div>
                    <div className="stat-label">当前 Loss</div>
                  </div>
                </div>
              </Col>

              <Col xs={12} sm={6}>
                <div className="stat-card">
                  <div className="stat-icon" style={{ background: 'linear-gradient(135deg, #f9f0ff 0%, #d3adf7 100%)' }}>
                    <ClockCircleOutlined style={{ color: '#722ed1' }} />
                  </div>
                  <div className="stat-content">
                    <div className="stat-value">
                      {formatDuration(trainingStatus?.elapsed_time)}
                    </div>
                    <div className="stat-label">已用时间</div>
                  </div>
                </div>
              </Col>
            </Row>
          </Card>
        </Col>

        <Col xs={24} lg={12}>
          <Card 
            title="训练日志" 
            className="log-card"
            size="small"
            extra={
              <Tag color={isTraining ? 'processing' : 'default'}>
                {isTraining ? '实时更新中' : '已停止'}
              </Tag>
            }
          >
            {logs.length === 0 ? (
              <Empty
                description="暂无训练日志"
                image={Empty.PRESENTED_IMAGE_SIMPLE}
                className="empty-logs"
              />
            ) : (
              <div className="log-container" ref={logContainerRef}>
                {logs.map((log, index) => (
                  <div key={index} className={`log-line ${getLogClass(log)}`}>
                    <span className="log-time">[{log.timestamp || '--:--:--'}]</span>
                    <span className="log-message">{log.message}</span>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </Col>
      </Row>

      {selectedModel && (
        <Card 
          title="当前配置详情" 
          className="config-detail-card"
          size="small"
          style={{ marginTop: 24 }}
        >
          <Descriptions column={4} size="small">
            <Descriptions.Item label="模型">
              <Tag color="blue">{selectedModel}</Tag>
            </Descriptions.Item>
            <Descriptions.Item label="Learning Rate">
              {config?.learningRate || '--'}
            </Descriptions.Item>
            <Descriptions.Item label="Batch Size">
              {config?.batchSize || '--'}
            </Descriptions.Item>
            <Descriptions.Item label="Epochs">
              {config?.epochs || '--'}
            </Descriptions.Item>
            <Descriptions.Item label="Dropout">
              {config?.dropout || '--'}
            </Descriptions.Item>
          </Descriptions>
        </Card>
      )}
    </div>
  );
};

export default TrainingStatus;
