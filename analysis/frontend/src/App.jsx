import React, { useState, useEffect, useCallback } from 'react';
import { Select, Spin, message, Statistic, Card } from 'antd';
import { 
  ExperimentOutlined, 
  DatabaseOutlined,
  CheckCircleOutlined,
  CloseCircleOutlined
} from '@ant-design/icons';
import ConfusionMatrix from './components/ConfusionMatrix';
import ErrorSamples from './components/ErrorSamples';
import api from './services/api';

const { Option } = Select;

const MODEL_CATEGORIES = {
  cnn: { name: 'CNN类', models: ['CNN', 'DeepCNN', 'Highway_CNN', 'CNN_MUI', 'DeepCNN_MUI'] },
  rnn: { name: 'RNN类', models: ['LSTM', 'GRU', 'BiLSTM', 'BiGRU', 'BiLSTM_1', 'Highway_BiLSTM_1'] },
  hybrid: { name: '混合类', models: ['CNN_LSTM', 'CNN_BiLSTM', 'CLSTM', 'CNN_BiGRU', 'CBiLSTM', 'CGRU'] }
};

const TASK_TYPES = [
  { value: 'five', label: '五分类 (SST-5)' },
  { value: 'two', label: '二分类 (SST-2)' }
];

function App() {
  const [loading, setLoading] = useState(false);
  const [samplesLoading, setSamplesLoading] = useState(false);
  const [error, setError] = useState(null);

  const [selectedCategory, setSelectedCategory] = useState(null);
  const [selectedModel, setSelectedModel] = useState('CNN');
  const [selectedTaskType, setSelectedTaskType] = useState('five');

  const [modelData, setModelData] = useState(null);
  const [errorSamples, setErrorSamples] = useState([]);
  const [selectedCell, setSelectedCell] = useState(null);

  const getAvailableModels = useCallback(() => {
    if (selectedCategory) {
      return MODEL_CATEGORIES[selectedCategory]?.models || [];
    }
    return Object.values(MODEL_CATEGORIES).flatMap(cat => cat.models);
  }, [selectedCategory]);

  const loadModelData = useCallback(async () => {
    if (!selectedModel) return;
    
    setLoading(true);
    setError(null);
    
    try {
      const data = await api.getModelData(selectedModel, selectedTaskType);
      setModelData(data);
      setSelectedCell(null);
      setErrorSamples([]);
    } catch (err) {
      console.error('Failed to load model data:', err);
      setError('Failed to load model data. Please check if the backend server is running.');
      message.error('Failed to load model data');
    } finally {
      setLoading(false);
    }
  }, [selectedModel, selectedTaskType]);

  const loadErrorSamples = useCallback(async (cell) => {
    if (!selectedModel || !cell || cell.isCorrect) {
      setErrorSamples([]);
      return;
    }

    setSamplesLoading(true);
    
    try {
      const data = await api.getErrorSamples(
        selectedModel, 
        selectedTaskType, 
        cell.true, 
        cell.pred
      );
      setErrorSamples(data.error_samples || []);
    } catch (err) {
      console.error('Failed to load error samples:', err);
      message.error('Failed to load error samples');
      setErrorSamples([]);
    } finally {
      setSamplesLoading(false);
    }
  }, [selectedModel, selectedTaskType]);

  const handleCategoryChange = (value) => {
    setSelectedCategory(value);
    const models = value ? MODEL_CATEGORIES[value]?.models : getAvailableModels();
    if (models && models.length > 0) {
      setSelectedModel(models[0]);
    }
    setSelectedCell(null);
    setErrorSamples([]);
  };

  const handleModelChange = (value) => {
    setSelectedModel(value);
    setSelectedCell(null);
    setErrorSamples([]);
  };

  const handleTaskTypeChange = (value) => {
    setSelectedTaskType(value);
    setSelectedCell(null);
    setErrorSamples([]);
  };

  const handleCellClick = (cell) => {
    setSelectedCell(cell);
    loadErrorSamples(cell);
  };

  useEffect(() => {
    loadModelData();
  }, [loadModelData]);

  const getModelCategoryName = () => {
    for (const [key, cat] of Object.entries(MODEL_CATEGORIES)) {
      if (cat.models.includes(selectedModel)) {
        return cat.name;
      }
    }
    return '未知类别';
  };

  return (
    <div className="container">
      <div className="header">
        <h1>
          <ExperimentOutlined style={{ marginRight: 12 }} />
          误分类分析系统
        </h1>
        <p>Confusion Matrix Visualization & Misclassification Analysis</p>
      </div>

      <div className="filter-section">
        <h3 style={{ marginBottom: 16, color: '#333' }}>
          <DatabaseOutlined style={{ marginRight: 8 }} />
          筛选条件
        </h3>
        <div className="filter-row">
          <div style={{ minWidth: 150 }}>
            <label style={{ display: 'block', marginBottom: 6, fontSize: 13, color: '#666' }}>
              模型类别
            </label>
            <Select
              style={{ width: '100%' }}
              placeholder="选择模型类别"
              value={selectedCategory}
              onChange={handleCategoryChange}
              allowClear
            >
              {Object.entries(MODEL_CATEGORIES).map(([key, cat]) => (
                <Option key={key} value={key}>
                  {cat.name}
                </Option>
              ))}
            </Select>
          </div>

          <div style={{ minWidth: 200 }}>
            <label style={{ display: 'block', marginBottom: 6, fontSize: 13, color: '#666' }}>
              模型
            </label>
            <Select
              style={{ width: '100%' }}
              placeholder="选择模型"
              value={selectedModel}
              onChange={handleModelChange}
            >
              {getAvailableModels().map((model) => (
                <Option key={model} value={model}>
                  {model}
                </Option>
              ))}
            </Select>
          </div>

          <div style={{ minWidth: 180 }}>
            <label style={{ display: 'block', marginBottom: 6, fontSize: 13, color: '#666' }}>
              分类任务
            </label>
            <Select
              style={{ width: '100%' }}
              value={selectedTaskType}
              onChange={handleTaskTypeChange}
            >
              {TASK_TYPES.map((task) => (
                <Option key={task.value} value={task.value}>
                  {task.label}
                </Option>
              ))}
            </Select>
          </div>
        </div>
      </div>

      {error && (
        <div className="error-message">
          {error}
        </div>
      )}

      {modelData && !loading && (
        <div style={{ marginBottom: 24, display: 'flex', gap: 24, flexWrap: 'wrap' }}>
          <Card size="small" style={{ minWidth: 200 }}>
            <Statistic
              title="模型信息"
              value={selectedModel}
              prefix={<ExperimentOutlined />}
              suffix={`(${getModelCategoryName()})`}
              valueStyle={{ fontSize: 18 }}
            />
          </Card>
          <Card size="small" style={{ minWidth: 200 }}>
            <Statistic
              title="准确率"
              value={modelData.accuracy * 100}
              precision={2}
              suffix="%"
              valueStyle={{ color: '#52c41a' }}
            />
          </Card>
          <Card size="small" style={{ minWidth: 200 }}>
            <Statistic
              title="正确预测"
              value={modelData.correct_predictions}
              prefix={<CheckCircleOutlined style={{ color: '#52c41a' }} />}
              suffix={`/ ${modelData.total_samples}`}
            />
          </Card>
          <Card size="small" style={{ minWidth: 200 }}>
            <Statistic
              title="错误预测"
              value={modelData.total_samples - modelData.correct_predictions}
              prefix={<CloseCircleOutlined style={{ color: '#ff4d4f' }} />}
              valueStyle={{ color: '#ff4d4f' }}
            />
          </Card>
        </div>
      )}

      <div className="main-content">
        <div className="matrix-section">
          <h2 className="section-title">
            混淆矩阵 (Confusion Matrix)
          </h2>
          
          {loading ? (
            <div className="loading-container">
              <Spin size="large" tip="Loading confusion matrix..." />
            </div>
          ) : modelData ? (
            <>
              <div style={{ marginBottom: 12, fontSize: 13, color: '#666' }}>
                💡 点击混淆矩阵中的格子查看对应的误分类样本
              </div>
              <ConfusionMatrix
                labels={modelData.labels}
                confusionMatrix={modelData.confusion_matrix}
                onCellClick={handleCellClick}
                selectedCell={selectedCell}
              />
            </>
          ) : (
            <div className="empty-state">
              <p>No data loaded</p>
            </div>
          )}
        </div>

        <div className="samples-section">
          <h2 className="section-title">
            误分类样本详情
          </h2>
          
          <ErrorSamples
            samples={errorSamples}
            selectedCell={selectedCell}
            loading={samplesLoading}
          />
        </div>
      </div>
    </div>
  );
}

export default App;
