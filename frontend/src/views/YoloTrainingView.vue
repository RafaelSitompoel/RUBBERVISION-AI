<template>
  <div class="row g-4">
    <div class="col-lg-4">
      <div class="glass-card">
        <h5 class="fw-bold mb-1">YOLOv8 Training</h5>
        <p class="text-secondary small mb-3">Configure and run real Ultralytics YOLOv8 object detection training on the active rubber leaf dataset.</p>

        <div class="mb-3">
          <label class="form-label small text-secondary">Epochs</label>
          <input v-model.number="form.epochs" type="number" min="1" max="200" class="form-control" />
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <label class="form-label small text-secondary">Batch Size</label>
            <input v-model.number="form.batch_size" type="number" min="2" max="64" class="form-control" />
          </div>
          <div class="col-6">
            <label class="form-label small text-secondary">Image Size</label>
            <select v-model.number="form.imgsz" class="form-select">
              <option :value="320">320</option>
              <option :value="416">416</option>
              <option :value="640">640</option>
            </select>
          </div>
        </div>
        <div class="row g-2 mb-3">
          <div class="col-6">
            <label class="form-label small text-secondary">Learning Rate (lr0)</label>
            <input v-model.number="form.lr0" type="number" step="0.001" class="form-control" />
          </div>
          <div class="col-6">
            <label class="form-label small text-secondary">Optimizer</label>
            <select v-model="form.optimizer" class="form-select">
              <option value="auto">auto</option>
              <option value="SGD">SGD</option>
              <option value="AdamW">AdamW</option>
            </select>
          </div>
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Compute Device</label>
          <select v-model="form.device" class="form-select">
            <option value="auto">Auto (GPU if available, else CPU)</option>
            <option value="cpu">CPU</option>
            <option value="cuda">CUDA GPU</option>
          </select>
        </div>

        <button class="btn btn-botanical w-100" :disabled="running" @click="startTraining">
          <span v-if="running" class="spinner-border spinner-border-sm me-2"></span>
          {{ running ? 'Training in Progress...' : 'Start YOLOv8 Training' }}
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

        <div v-if="activeRun?.logs?.length" class="table-responsive" style="max-height: 260px;">
          <table class="table table-dark-botanical table-sm mb-0">
            <thead>
              <tr>
                <th>Epoch</th>
                <th>Box Loss</th>
                <th>Cls Loss</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>mAP@50</th>
                <th>mAP@50-95</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="l in activeRun.logs" :key="l.epoch">
                <td>{{ l.epoch }}</td>
                <td>{{ l.train_box_loss }}</td>
                <td>{{ l.train_cls_loss }}</td>
                <td>{{ l.precision }}</td>
                <td>{{ l.recall }}</td>
                <td class="text-success fw-bold">{{ l.mAP50 }}</td>
                <td>{{ l.mAP50_95 }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="glass-card">
        <h6 class="fw-bold mb-3">Recent YOLOv8 Training Runs</h6>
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

const form = ref({ epochs: 12, batch_size: 8, imgsz: 416, lr0: 0.01, optimizer: 'auto', device: 'auto' })
const activeRun = ref(null)
const runs = ref([])
const running = ref(false)
const errorMsg = ref('')
let pollTimer = null

async function fetchRuns() {
  const res = await api.getTrainingRuns('yolo')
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
  if (!window.confirm(`Mulai training YOLOv8 (${form.value.epochs} epochs, imgsz=${form.value.imgsz})? Proses ini membutuhkan beberapa menit.`)) {
    return
  }
  errorMsg.value = ''
  running.value = true
  try {
    const res = await api.startYoloTraining(form.value)
    const runId = res.data.run_id
    pollTimer = setInterval(() => pollRun(runId), 2000)
  } catch (err) {
    running.value = false
    errorMsg.value = err.response?.data?.detail || err.message
  }
}

onMounted(fetchRuns)
onBeforeUnmount(() => { if (pollTimer) clearInterval(pollTimer) })
</script>
