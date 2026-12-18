<template>
  <div class="row g-4">
    <!-- Upload Panel -->
    <div class="col-lg-4">
      <div class="glass-card">
        <h5 class="fw-bold mb-1">Input Leaf Scan</h5>
        <p class="text-secondary small mb-3">
          Upload a rubber tree (<em>Hevea brasiliensis</em>) leaf photo. Python FastAPI runs YOLOv8 object detection + Random Forest classification.
        </p>

        <div class="mb-3">
          <label class="form-label small text-secondary">Leaf Image (JPG, PNG, WEBP)</label>
          <input type="file" accept="image/*" class="form-control" @change="onFileChange" />
        </div>

        <div v-if="previewUrl" class="image-frame mb-3" style="max-height: 220px;">
          <img :src="previewUrl" alt="Preview" style="max-height: 220px; object-fit: contain;" />
        </div>

        <div class="mb-3">
          <label class="form-label small text-secondary">Plant / Tree Identifier</label>
          <input v-model="plantName" type="text" class="form-control" />
        </div>

        <div class="mb-3">
          <label class="form-label small text-secondary">Plantation Block / Project (Optional)</label>
          <select v-model="projectId" class="form-select">
            <option :value="null">-- None --</option>
            <option v-for="p in projects" :key="p.id" :value="p.id">{{ p.name }} ({{ p.location }})</option>
          </select>
        </div>

        <div class="mb-3">
          <label class="form-label small text-secondary">YOLO Confidence Threshold: {{ confThreshold }}</label>
          <input v-model.number="confThreshold" type="range" min="0.1" max="0.9" step="0.05" class="form-range" />
        </div>

        <div class="mb-3">
          <label class="form-label small text-secondary">Field Notes</label>
          <textarea v-model="notes" rows="2" class="form-control" placeholder="Optional observation notes..."></textarea>
        </div>

        <button class="btn btn-botanical w-100" :disabled="!selectedFile || scanning" @click="runScan">
          <span v-if="scanning" class="spinner-border spinner-border-sm me-2"></span>
          {{ scanning ? 'Analyzing with Dual AI Engine...' : 'Run Dual-AI Diagnosis' }}
        </button>

        <div v-if="errorMsg" class="alert alert-danger mt-3 mb-0 small">{{ errorMsg }}</div>
      </div>
    </div>

    <!-- Results Panel -->
    <div class="col-lg-8">
      <div v-if="!result" class="glass-card text-center py-5">
        <i class="bi bi-cpu fs-1 text-success d-block mb-3"></i>
        <h5 class="fw-semibold">Ready for Dual-AI Leaf Pathology Scan</h5>
        <p class="text-secondary small mx-auto" style="max-width: 480px;">
          Upload a rubber leaf image on the left. The system will execute YOLOv8 lesion detection, extract 80 HSV/RGB/LBP/GLCM features for Random Forest classification, compute pixel-level severity, and store the verified diagnosis.
        </p>
      </div>

      <div v-else class="d-flex flex-column gap-4">
        <!-- Images Side by Side -->
        <div class="glass-card">
          <div class="d-flex justify-content-between align-items-center mb-3 flex-wrap gap-2">
            <div>
              <h5 class="mb-0 fw-bold">Scan {{ result.scan_uid }} — {{ result.final_disease }}</h5>
              <small class="text-secondary">{{ result.plant_name }} · Processed in {{ result.processing_time_ms }} ms</small>
            </div>
            <span :class="result.needs_review ? 'badge-warn' : 'badge-botanical'">
              {{ result.needs_review ? 'Needs Further Inspection' : 'Dual-AI Consensus' }}
            </span>
          </div>

          <div class="row g-3">
            <div class="col-md-6">
              <div class="image-frame" style="height: 290px;">
                <img :src="result.original_image" alt="Original Input Scan" style="height: 290px; object-fit: contain;" />
              </div>
              <div class="text-center small text-secondary mt-1">Original Input Scan ({{ result.image_width }}×{{ result.image_height }})</div>
            </div>
            <div class="col-md-6">
              <div class="image-frame" style="height: 290px;">
                <img :src="result.detection_image" alt="AI Detection Result" style="height: 290px; object-fit: contain;" />
              </div>
              <div class="text-center small text-secondary mt-1">AI Detection Result ({{ result.detected_regions_count }} region(s))</div>
            </div>
          </div>
        </div>

        <!-- Diagnosis Metrics -->
        <div class="row g-3">
          <div class="col-md-3">
            <div class="kpi-card">
              <div class="kpi-label">YOLOv8 Detection</div>
              <div class="kpi-value" style="font-size: 1.15rem;">{{ result.yolo_disease }}</div>
              <div class="kpi-sub">Conf: {{ (result.yolo_confidence * 100).toFixed(1) }}%</div>
            </div>
          </div>
          <div class="col-md-3">
            <div class="kpi-card">
              <div class="kpi-label">Random Forest</div>
              <div class="kpi-value" style="font-size: 1.15rem;">{{ result.rf_disease }}</div>
              <div class="kpi-sub">Prob: {{ (result.rf_probability * 100).toFixed(1) }}%</div>
            </div>
          </div>
          <div class="col-md-3">
            <div class="kpi-card">
              <div class="kpi-label">Disease Severity</div>
              <div class="kpi-value" style="font-size: 1.25rem;">{{ result.severity_score }}%</div>
              <div class="kpi-sub">{{ result.severity_level }} ({{ result.lesion_area_px }} / {{ result.leaf_area_px }} px)</div>
            </div>
          </div>
          <div class="col-md-3">
            <div class="kpi-card">
              <div class="kpi-label">Detected Regions</div>
              <div class="kpi-value">{{ result.detected_regions_count }}</div>
              <div class="kpi-sub">YOLO: {{ result.yolo_time_ms }}ms · RF: {{ result.rf_time_ms }}ms</div>
            </div>
          </div>
        </div>

        <!-- Diagnosis Summary & Disagreement Alert -->
        <div class="glass-card">
          <h6 class="fw-bold mb-2">Diagnosis Summary</h6>
          <div v-if="!result.models_agree" class="alert alert-warning small mb-3">
            <i class="bi bi-exclamation-triangle-fill me-2"></i>
            <strong>Model Disagreement / Review Required:</strong> YOLOv8 predicted <strong>{{ result.yolo_disease }}</strong> while Random Forest predicted <strong>{{ result.rf_disease }}</strong>. Do not rely on a single forced label; inspect the leaf or consult an agronomist.
          </div>
          <p class="mb-3 text-light">{{ result.diagnosis_summary }}</p>

          <!-- RF Class Probabilities -->
          <div v-if="Object.keys(result.rf_probabilities || {}).length > 0" class="mb-3">
            <div class="small text-secondary fw-semibold mb-2">Random Forest Class Probability Distribution</div>
            <div v-for="(prob, cls) in result.rf_probabilities" :key="cls" class="mb-2">
              <div class="d-flex justify-content-between small">
                <span>{{ cls }}</span>
                <span>{{ (prob * 100).toFixed(1) }}%</span>
              </div>
              <div class="progress" style="height: 7px; background: rgba(255,255,255,0.08);">
                <div class="progress-bar bg-success" :style="{ width: (prob * 100) + '%' }"></div>
              </div>
            </div>
          </div>

          <router-link :to="`/analysis/${result.scan_uid}`" class="btn btn-botanical btn-sm">
            Open Full Disease Analysis & Treatment Plan
          </router-link>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import api from '../services/api'

const selectedFile = ref(null)
const previewUrl = ref('')
const plantName = ref('Hevea brasiliensis (Rubber Tree)')
const projectId = ref(null)
const confThreshold = ref(0.25)
const notes = ref('')
const projects = ref([])
const scanning = ref(false)
const errorMsg = ref('')
const result = ref(null)

function onFileChange(e) {
  const file = e.target.files?.[0]
  if (!file) return
  selectedFile.value = file
  previewUrl.value = URL.createObjectURL(file)
  errorMsg.value = ''
}

async function runScan() {
  if (!selectedFile.value) return
  scanning.value = true
  errorMsg.value = ''
  try {
    const fd = new FormData()
    fd.append('file', selectedFile.value)
    fd.append('plant_name', plantName.value)
    if (projectId.value !== null) fd.append('project_id', projectId.value)
    fd.append('conf_threshold', confThreshold.value)
    fd.append('notes', notes.value)
    const res = await api.scanLeaf(fd)
    result.value = res.data
  } catch (err) {
    errorMsg.value = err.response?.data?.detail || err.message || 'Scan failed.'
  } finally {
    scanning.value = false
  }
}

onMounted(async () => {
  try {
    const [pRes, sRes] = await Promise.all([api.getProjects(), api.getSettings()])
    projects.value = pRes.data.projects || []
    if (sRes.data.settings?.default_confidence_threshold) {
      confThreshold.value = parseFloat(sRes.data.settings.default_confidence_threshold)
    }
    if (sRes.data.settings?.default_plant_name) {
      plantName.value = sRes.data.settings.default_plant_name
    }
  } catch {
    // ignore
  }
})
</script>
