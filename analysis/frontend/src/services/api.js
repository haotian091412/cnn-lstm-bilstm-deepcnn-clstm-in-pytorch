import axios from 'axios';

const API_BASE = '/api';

export const api = {
  getModels: async (category = null) => {
    const params = category ? { category } : {};
    const response = await axios.get(`${API_BASE}/models`, { params });
    return response.data;
  },

  getModelData: async (modelName, taskType) => {
    const response = await axios.get(`${API_BASE}/models/${modelName}/${taskType}`);
    return response.data;
  },

  getConfusionMatrix: async (modelName, taskType) => {
    const response = await axios.get(`${API_BASE}/models/${modelName}/${taskType}/confusion_matrix`);
    return response.data;
  },

  getErrorSamples: async (modelName, taskType, trueLabel = null, predLabel = null) => {
    const params = {};
    if (trueLabel !== null) params.true_label = trueLabel;
    if (predLabel !== null) params.pred_label = predLabel;
    const response = await axios.get(`${API_BASE}/models/${modelName}/${taskType}/error_samples`, { params });
    return response.data;
  },

  getComparison: async (options = {}) => {
    const params = {
      ...options,
      task_type: options.taskType || 'five'
    };
    const response = await axios.get(`${API_BASE}/comparison`, { params });
    return response.data;
  }
};

export default api;
