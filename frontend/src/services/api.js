import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const modelService = {
  getModels: async () => {
    const response = await api.get('/models');
    return response.data;
  },
};

export const trainingService = {
  startTraining: async (config) => {
    const response = await api.post('/train/start', config);
    return response.data;
  },
  
  stopTraining: async () => {
    const response = await api.post('/train/stop');
    return response.data;
  },
  
  getTrainingStatus: async () => {
    const response = await api.get('/train/status');
    return response.data;
  },
  
  getTrainingLogs: async () => {
    const response = await api.get('/train/logs');
    return response.data;
  },
};

export default api;
