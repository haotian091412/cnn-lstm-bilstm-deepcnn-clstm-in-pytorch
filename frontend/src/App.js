import React, { useState, useEffect } from 'react';
import { Layout, Card, Row, Col, message, ConfigProvider } from 'antd';
import zhCN from 'antd/locale/zh_CN';
import { modelService, trainingService } from './services/api';
import ModelSelector from './components/ModelSelector';
import ParameterConfig from './components/ParameterConfig';
import TrainingControl from './components/TrainingControl';
import TrainingStatus from './components/TrainingStatus';
import './App.css';

const { Header, Content, Footer } = Layout;

function App() {
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState(null);
  const [config, setConfig] = useState({
    learningRate: 0.001,
    batchSize: 16,
    epochs: 500,
    dropout: 0.75,
  });
  const [isTraining, setIsTraining] = useState(false);
  const [trainingStatus, setTrainingStatus] = useState(null);
  const [logs, setLogs] = useState([]);

  useEffect(() => {
    fetchModels();
    fetchTrainingStatus();
  }, []);

  useEffect(() => {
    let interval;
    if (isTraining) {
      interval = setInterval(() => {
        fetchTrainingStatus();
        fetchTrainingLogs();
      }, 2000);
    }
    return () => clearInterval(interval);
  }, [isTraining]);

  const fetchModels = async () => {
    try {
      const response = await modelService.getModels();
      setModels(response.models || []);
    } catch (error) {
      console.error('获取模型列表失败:', error);
      setModels([
        { value: 'BiGRU', label: 'BiGRU', description: '简单双向GRU神经网络' },
        { value: 'BiLSTM', label: 'BiLSTM', description: '简单双向LSTM神经网络' },
        { value: 'BiLSTM_1', label: 'BiLSTM-1', description: '简单双向LSTM神经网络' },
        { value: 'CBiLSTM', label: 'CBiLSTM', description: 'CNN输出作为BiLSTM输入' },
        { value: 'CGRU', label: 'CGRU', description: 'CNN输出作为GRU输入' },
        { value: 'CLSTM', label: 'CLSTM', description: 'CNN输出作为LSTM输入' },
        { value: 'CNN', label: 'CNN', description: '简单CNN神经网络' },
        { value: 'CNN_BiGRU', label: 'CNN-BiGRU', description: 'CNN和BiGRU输出结合' },
        { value: 'CNN_BiLSTM', label: 'CNN-BiLSTM', description: 'CNN和BiLSTM输出结合' },
        { value: 'CNN_LSTM', label: 'CNN-LSTM', description: 'CNN和LSTM输出结合' },
        { value: 'CNN_MUI', label: 'CNN-MUI', description: '多通道CNN模型' },
        { value: 'DeepCNN', label: 'DeepCNN', description: '两层CNN模型' },
        { value: 'DeepCNN_MUI', label: 'DeepCNN-MUI', description: '多通道深层CNN模型' },
        { value: 'GRU', label: 'GRU', description: '简单GRU神经网络' },
        { value: 'HighWay_BiLSTM_1', label: 'HighWay-BiLSTM-1', description: '带HighWay网络的BiLSTM' },
        { value: 'HighWay_CNN', label: 'HighWay-CNN', description: '带HighWay网络的CNN' },
        { value: 'LSTM', label: 'LSTM', description: '简单LSTM神经网络' },
      ]);
    }
  };

  const fetchTrainingStatus = async () => {
    try {
      const response = await trainingService.getTrainingStatus();
      setTrainingStatus(response);
      setIsTraining(response.is_training);
    } catch (error) {
      console.error('获取训练状态失败:', error);
    }
  };

  const fetchTrainingLogs = async () => {
    try {
      const response = await trainingService.getTrainingLogs();
      setLogs(response.logs || []);
    } catch (error) {
      console.error('获取训练日志失败:', error);
    }
  };

  const handleModelChange = (model) => {
    setSelectedModel(model);
  };

  const handleConfigChange = (key, value) => {
    setConfig((prev) => ({
      ...prev,
      [key]: value,
    }));
  };

  const handleStartTraining = async () => {
    if (!selectedModel) {
      message.error('请先选择模型');
      return;
    }

    try {
      await trainingService.startTraining({
        model: selectedModel,
        ...config,
      });
      message.success('训练已启动');
      setIsTraining(true);
      setLogs([]);
    } catch (error) {
      console.error('启动训练失败:', error);
      message.error('启动训练失败: ' + (error.response?.data?.message || error.message));
    }
  };

  const handleStopTraining = async () => {
    try {
      await trainingService.stopTraining();
      message.info('训练已停止');
      setIsTraining(false);
    } catch (error) {
      console.error('停止训练失败:', error);
      message.error('停止训练失败');
    }
  };

  return (
    <ConfigProvider locale={zhCN}>
      <Layout className="app-layout">
        <Header className="app-header">
          <div className="header-content">
            <h1 className="app-title">模型训练可视化界面</h1>
            <p className="app-subtitle">CNN-LSTM-BiLSTM-DeepCNN-CLSTM 训练平台</p>
          </div>
        </Header>

        <Content className="app-content">
          <Row gutter={[24, 24]}>
            <Col xs={24} lg={12}>
              <Card
                title="模型选择"
                className="section-card"
                size="small"
              >
                <ModelSelector
                  models={models}
                  selectedModel={selectedModel}
                  onChange={handleModelChange}
                  disabled={isTraining}
                />
              </Card>
            </Col>

            <Col xs={24} lg={12}>
              <Card
                title="训练参数配置"
                className="section-card"
                size="small"
              >
                <ParameterConfig
                  config={config}
                  onChange={handleConfigChange}
                  disabled={isTraining}
                />
              </Card>
            </Col>

            <Col xs={24}>
              <Card
                title="训练控制"
                className="section-card"
                size="small"
              >
                <TrainingControl
                  isTraining={isTraining}
                  selectedModel={selectedModel}
                  onStart={handleStartTraining}
                  onStop={handleStopTraining}
                />
              </Card>
            </Col>

            <Col xs={24}>
              <Card
                title="训练状态"
                className="section-card"
                size="small"
              >
                <TrainingStatus
                  isTraining={isTraining}
                  trainingStatus={trainingStatus}
                  logs={logs}
                  selectedModel={selectedModel}
                  config={config}
                />
              </Card>
            </Col>
          </Row>
        </Content>

        <Footer className="app-footer">
          模型训练可视化平台 ©{new Date().getFullYear()} Created for PyTorch Text Classification
        </Footer>
      </Layout>
    </ConfigProvider>
  );
}

export default App;
