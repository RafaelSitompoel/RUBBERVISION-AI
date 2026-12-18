<template>
  <div class="row g-4">
    <div class="col-lg-4">
      <div class="glass-card">
        <h5 class="fw-bold mb-1">Random Forest Training</h5>
        <p class="text-secondary small mb-3">
          Extracts 80 real CV features (HSV/RGB Histograms, LBP, GLCM Contrast/Homogeneity/Energy/Correlation) and trains Scikit-learn RandomForestClassifier.
        </p>

        <div class="mb-3">
          <label class="form-label small text-secondary">Number of Trees (n_estimators)</label>
          <input v-model.number="form.n_estimators" type="number" min="10" max="1000" class="form-control" />
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <label class="form-label small text-secondary">Max Depth (0 = None)</label>
            <input v-model.number="form.max_depth" type="number" min="0" max="100" class="form-control" />
          </div>
          <div class="col-6">
            <label class="form-label small text-secondary">CV Folds</label>
            <input v-model.number="form.cv_folds" type="number" min="2" max="10" class="form-control" />
          </div>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <label class="form-label small text-secondary">min_samples_split</label>
            <input v-model.number="form.min_samples_split" type="number" min="2" max="20" class="form-control" />
          </div>
          <div class="col-6">
            <label class="form-label small text-secondary">min_samples_leaf</label>
            <input v-model.number="form.min_samples_leaf" type="number" min="1" max="20" class="form-control" />
          </div>
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Random Seed</label>
          <input v-model.number="form.random_state" type="number" class="form-control" />
        </div>

        <button class="btn btn-botanical w-100" :disabled="running" @click="startTraining">
          <span v-if="running" class="spinner-border spinner-border-sm me-2"></span>
          {{ running ? 'Training in Progress...' : 'Start Random Forest Training' }}
        </button>
        <div v-if="errorMsg" class="alert alert-danger small mt-3 mb-0">{{ errorMsg }}</div>
      </div>
    </div>

    <div class="col-lg-8">
      <div class="glass-card mb-4">
        <div class="d-flex justify-content-between align-items-center mb-2">
          <h6 class="fw-bold mb-0">Live Python Training Progress</h6>
          <span class="badge-botanical">{{ activeRun ? activeRun.status.toUpperCase() : 'IDLE' }}</span>
        </div>
        <div class="progress mb-2" style="height: 12px; background: rgba(255,255,255,0.08);">
          <div class="progress-bar bg-success progress-bar-striped" :style="{ width: (activeRun?.progress || 0) + '%' }"></div>
        </div>
        <div class="small text-secondary mb-3">
          {{ activeRun ? `${activeRun.progress}% — ${activeRun.message}` : 'No active training run.' }}
        </div>

        <div v-if="activeRun?.metrics && activeRun.metrics.accuracy !== undefined" class="row g-3">
          <div class="col-3"><div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value">{{ (activeRun.metrics.accuracy * 100).toFixed(1) }}%</div></div></div>
          <div class="col-3"><div class="kpi-card"><div class="kpi-label">Precision</div><div class="kpi-value">{{ (activeRun.metrics.precision * 100).toFixed(1) }}%</div></div></div>
          <div class="col-3"><div class="kpi-card"><div class="kpi-label">Recall</div><div class="kpi-value">{{ (activeRun.metrics.recall * 100).toFixed(1) }}%</div></div></div>
          <div class="col-3"><div class="kpi-card"><div class="kpi-label">CV Mean</div><div class="kpi-value">{{ (activeRun.metrics.cv_mean * 100).toFixed(1) }}%</div></div></div>
        </div>
      </div>

      <div class="glass-card">
        <h6 class="fw-bold mb-3">Recent Random Forest Runs</h6>
        <div v-for="r in runs" :key="r.id" class="p-2 rounded-3 mb-2 d-flex justify-content-between align-items-center" style="background: rgba(8,15,12,0.7); border: 1px solid var(--border-glass);">
          <div>
            <span class="fw-semibold text-light">Run #{{ r.id }}</span> ·
            <span class="small text-secondary">{{ r.message }}</span>
          </div>
          <span :class="r.status === 'completed' ? 'badge-botanical' : r.status === 'failed' ? 'badge-danger' : 'badge-warn'">
            {{ r.status }}
          </span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue'
import api from '../services/api'

const form = ref({ n_estimators: 200, max_depth: 20, min_samples_split: 2, min_samples_leaf: 1, random_state: 42, cv_folds: 5 })
const activeRun = ref(null)
const runs = ref([])
const running = ref(false)
const errorMsg = ref('')
let pollTimer = null

async function fetchRuns() {
  const res = await api.getTrainingRuns('random_forest')
  runs.value = res.data.runs || []
  if (runs.value.length > 0 && !activeRun.value) {
    activeRun.value = runs.value[0]
  }
}

async function pollRun(runId) {
  const res = await api.getTrainingRun(runId)
  activeRun.value = res.data
  if (res.data.status === 'completed' || res.data.status === 'failed') {
    running.value = false
    clearInterval(pollTimer)
    pollTimer = null
    await fetchRuns()
  }
}

async function startTraining() {
  if (!window.confirm(`Mulai training Random Forest (${form.value.n_estimators} trees, ${form.value.cv_folds}-fold CV)?`)) {
    return
  }
  errorMsg.value = ''
  running.value = true
  try {
    const res = await api.startRfTraining(form.value)
    const runId = res.data.run_id
    pollTimer = setInterval(() => pollRun(runId), 1500)
  } catch (err) {
    running.value = false
    errorMsg.value = err.response?.data?.detail || err.message
  }
}

onMounted(fetchRuns)
onBeforeUnmount(() => { if (pollTimer) clearInterval(pollTimer) })
</script>
