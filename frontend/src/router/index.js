import { createRouter, createWebHistory } from 'vue-router'

import DashboardView from '../views/DashboardView.vue'
import DiseaseAnalysisView from '../views/DiseaseAnalysisView.vue'
import InputScanView from '../views/InputScanView.vue'
import DatasetManagementView from '../views/DatasetManagementView.vue'
import DatasetAnalyticsView from '../views/DatasetAnalyticsView.vue'
import YoloTrainingView from '../views/YoloTrainingView.vue'
import RandomForestTrainingView from '../views/RandomForestTrainingView.vue'
import ModelManagementView from '../views/ModelManagementView.vue'
import ScanHistoryView from '../views/ScanHistoryView.vue'
import ProjectManagementView from '../views/ProjectManagementView.vue'
import ProfileView from '../views/ProfileView.vue'
import NotificationsView from '../views/NotificationsView.vue'
import SettingsView from '../views/SettingsView.vue'

const routes = [
  { path: '/', name: 'Dashboard', component: DashboardView },
  { path: '/analysis/:scanUid?', name: 'Disease Analysis', component: DiseaseAnalysisView },
  { path: '/scan', name: 'Input Scan', component: InputScanView },
  { path: '/dataset', name: 'Dataset Management', component: DatasetManagementView },
  { path: '/analytics', name: 'Dataset Analytics', component: DatasetAnalyticsView },
  { path: '/train/yolo', name: 'YOLO Training', component: YoloTrainingView },
  { path: '/train/rf', name: 'Random Forest Training', component: RandomForestTrainingView },
  { path: '/models', name: 'Model Management', component: ModelManagementView },
  { path: '/history', name: 'Historical Scan Log', component: ScanHistoryView },
  { path: '/projects', name: 'Project Management', component: ProjectManagementView },
  { path: '/profile', name: 'User/Profile Management', component: ProfileView },
  { path: '/notifications', name: 'Notification', component: NotificationsView },
  { path: '/settings', name: 'Settings', component: SettingsView },
]

export default createRouter({
  history: createWebHistory(),
  routes,
})
