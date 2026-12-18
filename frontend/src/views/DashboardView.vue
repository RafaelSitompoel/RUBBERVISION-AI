<template>
  <div>
    <!-- 10 KPI Cards -->
    <div class="row g-3 mb-4">
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">Total Dataset Images</div>
          <div class="kpi-value">{{ dash.total_dataset_images }}</div>
          <div class="kpi-sub">{{ dash.dataset_status }}</div>
        </div>
      </div>
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">Disease Classes</div>
          <div class="kpi-value">{{ dash.total_disease_classes }}</div>
          <div class="kpi-sub">Hevea brasiliensis</div>
        </div>
      </div>
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">Train / Val / Test</div>
          <div class="kpi-value" style="font-size: 1.25rem;">
            {{ dash.total_training_images }} / {{ dash.total_validation_images }} / {{ dash.total_testing_images }}
          </div>
          <div class="kpi-sub">Reproducible Split</div>
        </div>
      </div>
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">YOLO Performance</div>
          <div class="kpi-value">
            {{ dash.yolo_performance ? (dash.yolo_performance.mAP50 * 100).toFixed(1) + '%' : 'Not Trained' }}
          </div>
          <div class="kpi-sub">{{ dash.yolo_performance ? 'Test mAP@50' : dash.yolo_status }}</div>
        </div>
      </div>
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">Random Forest Acc</div>
          <div class="kpi-value">
            {{ dash.rf_accuracy !== null ? (dash.rf_accuracy * 100).toFixed(1) + '%' : 'Not Trained' }}
          </div>
          <div class="kpi-sub">{{ dash.rf_f1 !== null ? 'F1: ' + (dash.rf_f1 * 100).toFixed(1) + '%' : dash.rf_status }}</div>
        </div>
      </div>
      <div class="col-6 col-md-4 col-xl-2">
        <div class="kpi-card">
          <div class="kpi-label">Total Disease Scans</div>
          <div class="kpi-value">{{ dash.total_disease_scans }}</div>
          <div class="kpi-sub">Verified History</div>
        </div>
      </div>
    </div>

    <!-- Main Analytical Row (FloraAI Layout) -->
    <div class="row g-4 mb-4">
      <div class="col-lg-5">
        <div class="glass-card h-100">
          <div class="d-flex justify-content-between align-items-center mb-3">
            <div>
              <h6 class="mb-0 fw-bold">Latest Detection</h6>
              <small class="text-secondary">{{ dash.latest_detection ? dash.latest_detection.scan_uid : 'No scans performed yet' }}</small>
            </div>
            <router-link v-if="dash.latest_detection" :to="`/analysis/${dash.latest_detection.scan_uid}`" class="btn btn-glass btn-sm">
              Full Analysis
            </router-link>
          </div>

          <div v-if="dash.latest_detection">
            <div class="row g-2 mb-3">
              <div class="col-6">
                <div class="image-frame" style="height: 185px;">
                  <img :src="dash.latest_detection.original_image" alt="Original Leaf" style="height: 185px; object-fit: cover;" />
                </div>
                <small class="text-secondary d-block mt-1 text-center">Input Scan</small>
              </div>
              <div class="col-6">
                <div class="image-frame" style="height: 185px;">
                  <img :src="dash.latest_detection.detection_image" alt="AI Detection" style="height: 185px; object-fit: cover;" />
                </div>
                <small class="text-secondary d-block mt-1 text-center">AI Detection</small>
              </div>
            </div>
            <div class="p-3 rounded-3" style="background: rgba(8, 15, 12, 0.7); border: 1px solid var(--border-glass);">
              <div class="d-flex justify-content-between align-items-center mb-1">
                <span class="fw-semibold text-light">{{ dash.latest_detection.final_disease }}</span>
                <span class="badge-botanical">Severity: {{ dash.latest_detection.severity_score }}% ({{ dash.latest_detection.severity_level }})</span>
              </div>
              <div class="small text-secondary">
                YOLO Conf: {{ (dash.latest_detection.yolo_confidence * 100).toFixed(1) }}% ·
                RF Prob: {{ (dash.latest_detection.rf_probability * 100).toFixed(1) }}%
              </div>
            </div>
          </div>
          <div v-else class="text-center py-5 text-secondary">
            <i class="bi bi-camera fs-1 d-block mb-2 text-success"></i>
            <p class="mb-3">No leaf scans recorded yet.</p>
            <router-link to="/scan" class="btn btn-botanical btn-sm">Upload First Rubber Leaf</router-link>
          </div>
        </div>
      </div>

      <div class="col-lg-4">
        <ChartCard
          title="Dataset Class Distribution"
          :subtitle="dash.dataset_name"
          type="bar"
          :data="classChartData"
          :height="270"
        />
      </div>

      <div class="col-lg-3">
        <ChartCard
          title="Split Distribution"
          subtitle="Train / Val / Test"
          type="doughnut"
          :data="splitChartData"
          :height="270"
        />
      </div>
    </div>

    <!-- Historical Scan Log Preview -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h6 class="mb-0 fw-bold">Recent Scan Log</h6>
          <small class="text-secondary">Actual Dual-AI (YOLOv8 + Random Forest) diagnostic history</small>
        </div>
        <router-link to="/history" class="btn btn-glass btn-sm">View All History</router-link>
      </div>

      <div class="table-responsive">
        <table class="table table-dark-botanical align-middle mb-0">
          <thead>
            <tr>
              <th>Scan ID</th>
              <th>Diagnosis</th>
              <th>YOLO Result</th>
              <th>RF Result</th>
              <th>Severity</th>
              <th>Time (ms)</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="!dash.recent_scans || dash.recent_scans.length === 0">
              <td colspan="7" class="text-center text-secondary py-4">No scan records yet.</td>
            </tr>
            <tr v-for="s in dash.recent_scans" :key="s.id">
              <td class="fw-semibold text-success">{{ s.scan_uid }}</td>
              <td>
                <span :class="s.needs_review ? 'badge-warn' : 'badge-botanical'">{{ s.final_disease }}</span>
              </td>
              <td>{{ s.yolo_disease }} ({{ (s.yolo_confidence * 100).toFixed(1) }}%)</td>
              <td>{{ s.rf_disease }} ({{ (s.rf_probability * 100).toFixed(1) }}%)</td>
              <td>{{ s.severity_score }}% ({{ s.severity_level }})</td>
              <td>{{ s.processing_time_ms }} ms</td>
              <td>
                <router-link :to="`/analysis/${s.scan_uid}`" class="btn btn-glass btn-sm">Inspect</router-link>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import api from '../services/api'
import ChartCard from '../components/ChartCard.vue'

const dash = ref({
  total_dataset_images: 0,
  total_disease_classes: 0,
  total_training_images: 0,
  total_validation_images: 0,
  total_testing_images: 0,
  dataset_status: 'Loading...',
  dataset_name: '',
  yolo_status: 'Not Trained',
  yolo_performance: null,
  rf_status: 'Not Trained',
  rf_accuracy: null,
  rf_f1: null,
  total_disease_scans: 0,
  latest_detection: null,
  classes: [],
  recent_scans: [],
})

const classChartData = computed(() => ({
  labels: (dash.value.classes || []).map((c) => c.name),
  datasets: [
    {
      label: 'Images',
      data: (dash.value.classes || []).map((c) => c.image_count),
      backgroundColor: ['#f59e0b', '#ef4444', '#22c55e', '#38bdf8', '#a855f7'],
      borderRadius: 8,
    },
  ],
}))

const splitChartData = computed(() => ({
  labels: ['Train', 'Validation', 'Test'],
  datasets: [
    {
      data: [
        dash.value.total_training_images,
        dash.value.total_validation_images,
        dash.value.total_testing_images,
      ],
      backgroundColor: ['#22c55e', '#38bdf8', '#f59e0b'],
      borderWidth: 0,
    },
  ],
}))

onMounted(async () => {
  try {
    const res = await api.getDashboard()
    dash.value = res.data
  } catch (err) {
    console.error(err)
  }
})
</script>
