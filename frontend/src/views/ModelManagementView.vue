<template>
  <div class="d-flex flex-column gap-4">
    <div v-if="msg" class="alert alert-success small mb-0">{{ msg }}</div>

    <!-- YOLOv8 Models -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h5 class="fw-bold mb-0">YOLOv8 Object Detection Models</h5>
          <small class="text-secondary">Trained weights (best.pt), mAP50, Precision, Recall, and active model selection</small>
        </div>
        <router-link to="/train/yolo" class="btn btn-botanical btn-sm">Retrain YOLOv8</router-link>
      </div>

      <div class="table-responsive">
        <table class="table table-dark-botanical align-middle mb-0">
          <thead>
            <tr>
              <th>Model Name</th>
              <th>Version</th>
              <th>Training Date</th>
              <th>Dataset</th>
              <th>Epochs</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>mAP50</th>
              <th>mAP50-95</th>
              <th>Size</th>
              <th>Status</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="yoloModels.length === 0">
              <td colspan="12" class="text-center text-secondary py-3">Not Trained yet.</td>
            </tr>
            <tr v-for="m in yoloModels" :key="m.id">
              <td class="fw-semibold text-light">{{ m.name }}</td>
              <td>{{ m.version }}</td>
              <td class="small">{{ formatDate(m.training_date) }}</td>
              <td class="small">{{ m.dataset_name }}</td>
              <td>{{ m.config?.epochs ?? '-' }}</td>
              <td>{{ fmtPct(m.metrics?.precision) }}</td>
              <td>{{ fmtPct(m.metrics?.recall) }}</td>
              <td class="text-success fw-bold">{{ fmtPct(m.metrics?.mAP50) }}</td>
              <td>{{ fmtPct(m.metrics?.mAP50_95) }}</td>
              <td>{{ m.file_size_mb }} MB</td>
              <td>
                <span :class="m.is_active ? 'badge-botanical' : 'badge-warn'">
                  {{ m.is_active ? 'Active' : m.status }}
                </span>
              </td>
              <td>
                <button v-if="!m.is_active" class="btn btn-glass btn-sm" @click="activate(m.id)">Activate</button>
                <span v-else class="small text-success">In Use</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Random Forest Models -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center mb-3">
        <div>
          <h5 class="fw-bold mb-0">Random Forest Classification Models</h5>
          <small class="text-secondary">Scikit-learn RandomForestClassifier (random_forest.pkl + feature_scaler.pkl)</small>
        </div>
        <router-link to="/train/rf" class="btn btn-botanical btn-sm">Retrain Random Forest</router-link>
      </div>

      <div class="table-responsive">
        <table class="table table-dark-botanical align-middle mb-0">
          <thead>
            <tr>
              <th>Model Name</th>
              <th>Version</th>
              <th>Training Date</th>
              <th>Dataset</th>
              <th>Trees</th>
              <th>Accuracy</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1-Score</th>
              <th>Size</th>
              <th>Status</th>
              <th>Action</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="rfModels.length === 0">
              <td colspan="12" class="text-center text-secondary py-3">Not Trained yet.</td>
            </tr>
            <tr v-for="m in rfModels" :key="m.id">
              <td class="fw-semibold text-light">{{ m.name }}</td>
              <td>{{ m.version }}</td>
              <td class="small">{{ formatDate(m.training_date) }}</td>
              <td class="small">{{ m.dataset_name }}</td>
              <td>{{ m.config?.n_estimators ?? '-' }}</td>
              <td class="text-success fw-bold">{{ fmtPct(m.metrics?.accuracy) }}</td>
              <td>{{ fmtPct(m.metrics?.precision) }}</td>
              <td>{{ fmtPct(m.metrics?.recall) }}</td>
              <td>{{ fmtPct(m.metrics?.f1_score) }}</td>
              <td>{{ m.file_size_mb }} MB</td>
              <td>
                <span :class="m.is_active ? 'badge-botanical' : 'badge-warn'">
                  {{ m.is_active ? 'Active' : m.status }}
                </span>
              </td>
              <td>
                <button v-if="!m.is_active" class="btn btn-glass btn-sm" @click="activate(m.id)">Activate</button>
                <span v-else class="small text-success">In Use</span>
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

const models = ref([])
const msg = ref('')

const yoloModels = computed(() => models.value.filter((m) => m.model_type === 'yolo'))
const rfModels = computed(() => models.value.filter((m) => m.model_type === 'random_forest'))

function fmtPct(v) {
  return v !== undefined && v !== null ? (v * 100).toFixed(1) + '%' : '-'
}
function formatDate(d) {
  return d ? new Date(d).toLocaleString() : '-'
}

async function load() {
  const res = await api.getModels()
  models.value = res.data.models || []
}

async function activate(id) {
  const res = await api.activateModel(id)
  msg.value = res.data.message
  await load()
}

onMounted(load)
</script>
