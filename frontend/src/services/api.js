import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

export default {
  getHealth: () => api.get('/health'),
  getDashboard: () => api.get('/dashboard'),

  // Datasets
  getDatasetPresets: () => api.get('/datasets/presets'),
  getDatasets: () => api.get('/datasets'),
  downloadDataset: (presetKey) => api.post('/datasets/download', { preset_key: presetKey }),
  importDatasetZip: (formData) => api.post('/datasets/import-zip', formData),
  rescanDataset: (id) => api.post(`/datasets/${id}/rescan`),
  getActiveDatasetImages: (params) => api.get('/datasets/active/images', { params }),
  updateAnnotations: (imageId, boxes) => api.put(`/datasets/images/${imageId}/annotations`, { boxes }),
  exportDatasetUrl: () => '/api/datasets/active/export',
  exportDatasetCsvUrl: () => '/api/datasets/active/export-csv',
  exportDatasetExcelUrl: () => '/api/datasets/active/export-excel',

  // Training
  startYoloTraining: (payload) => api.post('/training/yolo', payload),
  startRfTraining: (payload) => api.post('/training/random-forest', payload),
  getTrainingRuns: (modelType) => api.get('/training/runs', { params: modelType ? { model_type: modelType } : {} }),
  getTrainingRun: (runId) => api.get(`/training/runs/${runId}`),

  // Models
  getModels: () => api.get('/models'),
  activateModel: (id) => api.post(`/models/${id}/activate`),

  // Scanning & Disease Analysis
  scanLeaf: (formData) => api.post('/scan', formData),
  getScans: (params) => api.get('/scans', { params }),
  getScanDetail: (scanUid) => api.get(`/scans/${scanUid}`),
  deleteScan: (id) => api.delete(`/scans/${id}`),
  exportScansCsvUrl: () => '/api/scans/export-csv',
  exportScansExcelUrl: () => '/api/scans/export-excel',

  // Analytics & Treatments
  getAnalytics: () => api.get('/analytics'),
  exportAnalyticsExcelUrl: () => '/api/analytics/export-excel',
  getTreatments: () => api.get('/treatments'),

  // Projects, Notifications, Settings
  getProjects: () => api.get('/projects'),
  createProject: (payload) => api.post('/projects', payload),
  deleteProject: (id) => api.delete(`/projects/${id}`),
  getNotifications: () => api.get('/notifications'),
  markNotificationsRead: () => api.post('/notifications/read-all'),
  getSettings: () => api.get('/settings'),
  updateSettings: (settings) => api.put('/settings', { settings }),
}
