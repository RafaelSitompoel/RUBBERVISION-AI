<template>
  <div v-if="analytics" class="d-flex flex-column gap-4">
    <!-- Section 1: Dataset Analytics (1-7) -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h5 class="fw-bold mb-0">1. Dataset Analytics</h5>
          <small class="text-secondary">
            {{ analytics.dataset.name }} · Imbalance Ratio: {{ analytics.dataset.imbalance_ratio }}x
          </small>
        </div>
        <div class="d-flex align-items-center gap-2">
          <a :href="exportAnalyticsExcelUrl" class="btn btn-botanical btn-sm">
            <i class="bi bi-file-earmark-excel me-1"></i> Export Analytics (.xlsx)
          </a>
          <span class="badge-botanical">{{ analytics.dataset.total_images }} Valid Images</span>
        </div>
      </div>

      <div class="row g-3">
        <div class="col-lg-4">
          <ChartCard title="Images per Disease Class" type="bar" :data="classCountData" :height="230" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Dataset Class Share (%)" type="doughnut" :data="classShareData" :height="230" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Train / Val / Test Split" type="bar" :data="splitData" :height="230" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Healthy vs Diseased Distribution" type="pie" :data="healthyVsDiseasedData" :height="230" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Image Resolution Distribution" type="bar" :data="resolutionData" :height="230" />
        </div>
        <div class="col-lg-4">
          <div class="glass-card h-100">
            <h6 class="fw-semibold mb-3">Dataset Source & Class Imbalance</h6>
            <div v-for="s in analytics.dataset.source_distribution" :key="s.source" class="small mb-3">
              <div class="text-light fw-semibold text-truncate">{{ s.source }}</div>
              <div class="text-secondary">License: {{ s.license }} · Count: {{ s.count }}</div>
            </div>
            <div class="small text-secondary">
              Max-to-Min Class Imbalance Ratio: <strong class="text-success">{{ analytics.dataset.imbalance_ratio }}x</strong>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Section 2: YOLOv8 Analytics (8-16) -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h5 class="fw-bold mb-0">2. YOLOv8 Object Detection Analytics</h5>
          <small class="text-secondary">Actual Ultralytics training & test evaluation metrics</small>
        </div>
        <span :class="analytics.yolo.trained ? 'badge-botanical' : 'badge-warn'">
          {{ analytics.yolo.trained ? `mAP@50: ${(analytics.yolo.mAP50 * 100).toFixed(1)}%` : 'Not Trained' }}
        </span>
      </div>

      <div v-if="!analytics.yolo.trained" class="text-center py-4 text-secondary">
        YOLOv8 has not been trained yet. Go to <router-link to="/train/yolo" class="text-success">YOLO Training</router-link> to train on the dataset.
      </div>
      <div v-else class="row g-3">
        <div class="col-lg-6">
          <ChartCard title="Training vs Validation Loss" type="line" :data="yoloLossData" :height="240" />
        </div>
        <div class="col-lg-6">
          <ChartCard title="Precision, Recall, mAP50 & mAP50-95 Curves" type="line" :data="yoloMetricData" :height="240" />
        </div>
        <div v-for="(url, pname) in analytics.yolo.plots" :key="pname" class="col-md-4">
          <div class="glass-card h-100">
            <h6 class="small fw-semibold mb-2">YOLOv8 {{ pname }}</h6>
            <div class="image-frame">
              <img :src="url" :alt="pname" />
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Section 3: Random Forest Analytics (17-24) -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h5 class="fw-bold mb-0">3. Random Forest Classification Analytics</h5>
          <small class="text-secondary">Actual Scikit-learn evaluation & cross-validation metrics</small>
        </div>
        <span :class="analytics.random_forest.trained ? 'badge-botanical' : 'badge-warn'">
          {{ analytics.random_forest.trained ? `Accuracy: ${(analytics.random_forest.accuracy * 100).toFixed(1)}%` : 'Not Trained' }}
        </span>
      </div>

      <div v-if="!analytics.random_forest.trained" class="text-center py-4 text-secondary">
        Random Forest has not been trained yet. Go to <router-link to="/train/rf" class="text-success">Random Forest Training</router-link>.
      </div>
      <div v-else class="row g-3">
        <div class="col-lg-4">
          <ChartCard title="RF Metrics (Accuracy, Precision, Recall, F1)" type="bar" :data="rfSummaryData" :height="240" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Cross-Validation Fold Accuracy" type="line" :data="rfCvData" :height="240" />
        </div>
        <div class="col-lg-4">
          <ChartCard title="Top 10 Feature Importance" type="bar" :data="rfFeatData" :height="240" />
        </div>
        <div v-for="(url, pname) in analytics.random_forest.plots" :key="pname" class="col-md-6">
          <div class="glass-card h-100">
            <h6 class="small fw-semibold mb-2">Random Forest {{ pname }}</h6>
            <div class="image-frame">
              <img :src="url" :alt="pname" />
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Section 4: Model Comparison (25-27) -->
    <div class="glass-card">
      <h5 class="fw-bold mb-3">4. Dual-Model Performance Comparison</h5>
      <div class="row g-3">
        <div class="col-lg-7">
          <ChartCard title="YOLOv8 vs Random Forest Metrics" type="bar" :data="comparisonData" :height="240" />
        </div>
        <div class="col-lg-5">
          <div class="glass-card h-100 d-flex flex-column justify-content-center">
            <div class="kpi-label">Measured Average Inference Time</div>
            <div class="kpi-value">{{ analytics.comparison.avg_scan_processing_ms }} ms</div>
            <div class="kpi-sub">Across {{ analytics.comparison.total_scans_measured }} real scan(s)</div>
            <hr class="border-secondary" />
            <div class="small text-secondary">
              Note: YOLOv8 reports detection mAP@50 (mean Average Precision at IoU=0.50), while Random Forest reports classification Accuracy & weighted F1-Score. Both are reported distinctly without conflating metrics.
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import api from '../services/api'
import ChartCard from '../components/ChartCard.vue'

const analytics = ref(null)
const exportAnalyticsExcelUrl = api.exportAnalyticsExcelUrl()

onMounted(async () => {
  const res = await api.getAnalytics()
  analytics.value = res.data
})

const classCountData = computed(() => ({
  labels: (analytics.value?.dataset.class_distribution || []).map((c) => c.name),
  datasets: [{ label: 'Images', data: (analytics.value?.dataset.class_distribution || []).map((c) => c.count), backgroundColor: '#22c55e', borderRadius: 6 }],
}))

const classShareData = computed(() => ({
  labels: (analytics.value?.dataset.class_distribution || []).map((c) => c.name),
  datasets: [{ data: (analytics.value?.dataset.class_distribution || []).map((c) => c.count), backgroundColor: ['#f59e0b', '#ef4444', '#22c55e', '#38bdf8', '#a855f7'] }],
}))

const splitData = computed(() => ({
  labels: (analytics.value?.dataset.split_distribution || []).map((s) => s.split),
  datasets: [{ label: 'Images', data: (analytics.value?.dataset.split_distribution || []).map((s) => s.count), backgroundColor: ['#22c55e', '#38bdf8', '#f59e0b'], borderRadius: 6 }],
}))

const healthyVsDiseasedData = computed(() => ({
  labels: ['Healthy', 'Diseased'],
  datasets: [{ data: [analytics.value?.dataset.healthy_vs_diseased?.Healthy || 0, analytics.value?.dataset.healthy_vs_diseased?.Diseased || 0], backgroundColor: ['#22c55e', '#ef4444'] }],
}))

const resolutionData = computed(() => ({
  labels: (analytics.value?.dataset.resolution_distribution || []).map((r) => r.resolution),
  datasets: [{ label: 'Count', data: (analytics.value?.dataset.resolution_distribution || []).map((r) => r.count), backgroundColor: '#38bdf8', borderRadius: 6 }],
}))

const yoloLossData = computed(() => {
  const h = analytics.value?.yolo.history || []
  return {
    labels: h.map((r) => `Ep ${r.epoch}`),
    datasets: [
      { label: 'Train Box Loss', data: h.map((r) => r.train_box_loss), borderColor: '#f59e0b', tension: 0.25 },
      { label: 'Val Box Loss', data: h.map((r) => r.val_box_loss ?? r.train_box_loss), borderColor: '#ef4444', tension: 0.25 },
    ],
  }
})

const yoloMetricData = computed(() => {
  const h = analytics.value?.yolo.history || []
  return {
    labels: h.map((r) => `Ep ${r.epoch}`),
    datasets: [
      { label: 'Precision', data: h.map((r) => r.precision), borderColor: '#38bdf8', tension: 0.25 },
      { label: 'Recall', data: h.map((r) => r.recall), borderColor: '#a855f7', tension: 0.25 },
      { label: 'mAP50', data: h.map((r) => r.mAP50), borderColor: '#22c55e', tension: 0.25 },
      { label: 'mAP50-95', data: h.map((r) => r.mAP50_95), borderColor: '#f59e0b', tension: 0.25 },
    ],
  }
})

const rfSummaryData = computed(() => {
  const rf = analytics.value?.random_forest || {}
  return {
    labels: ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    datasets: [{ label: 'Score', data: [rf.accuracy || 0, rf.precision || 0, rf.recall || 0, rf.f1_score || 0], backgroundColor: '#22c55e', borderRadius: 6 }],
  }
})

const rfCvData = computed(() => {
  const scores = analytics.value?.random_forest.cv_scores || []
  return {
    labels: scores.map((_, i) => `Fold ${i + 1}`),
    datasets: [{ label: 'CV Accuracy', data: scores, borderColor: '#34d399', tension: 0.25, fill: false }],
  }
})

const rfFeatData = computed(() => {
  const top = (analytics.value?.random_forest.feature_importance || []).slice(0, 10)
  return {
    labels: top.map((f) => f.feature),
    datasets: [{ label: 'Importance', data: top.map((f) => f.importance), backgroundColor: '#10b981', borderRadius: 6 }],
  }
})

const comparisonData = computed(() => {
  const c = analytics.value?.comparison || {}
  return {
    labels: ['YOLO mAP50', 'YOLO Precision', 'YOLO Recall', 'RF Accuracy', 'RF Precision', 'RF F1'],
    datasets: [
      {
        label: 'Evaluation Score',
        data: [c.yolo_mAP50 || 0, c.yolo_precision || 0, c.yolo_recall || 0, c.rf_accuracy || 0, c.rf_precision || 0, c.rf_f1 || 0],
        backgroundColor: ['#38bdf8', '#38bdf8', '#38bdf8', '#22c55e', '#22c55e', '#22c55e'],
        borderRadius: 6,
      },
    ],
  }
})
</script>
