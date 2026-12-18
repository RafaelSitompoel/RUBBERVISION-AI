<template>
  <div>
    <div v-if="loading" class="glass-card text-center py-5">
      <div class="spinner-border text-success mb-3"></div>
      <div class="text-secondary small">Loading scan analysis...</div>
    </div>

    <div v-else-if="errorMsg" class="glass-card text-center py-5">
      <i class="bi bi-exclamation-triangle fs-1 text-warning d-block mb-3"></i>
      <h5>Unable to Load Scan Detail</h5>
      <p class="text-secondary small">{{ errorMsg }}</p>
      <router-link to="/history" class="btn btn-glass btn-sm">Back to Historical Scan Log</router-link>
    </div>

    <div v-else-if="!scan" class="glass-card text-center py-5">
      <i class="bi bi-heart-pulse fs-1 text-success d-block mb-3"></i>
      <h5>No Scan Selected for Analysis</h5>
      <p class="text-secondary small">Run a new scan or choose a record from Historical Scan Log.</p>
      <div class="d-flex justify-content-center gap-2">
        <router-link to="/scan" class="btn btn-botanical btn-sm">Input Scan</router-link>
        <router-link to="/history" class="btn btn-glass btn-sm">Historical Scan Log</router-link>
      </div>
    </div>

    <div v-else class="d-flex flex-column gap-4">
      <!-- Top Row: Input Scan + AI Detection + Severity -->
      <div class="row g-4">
        <div class="col-lg-4">
          <div class="glass-card h-100">
            <h6 class="fw-bold mb-2">Input Scan</h6>
            <div class="image-frame" style="height: 250px;">
              <img :src="scan.original_image" alt="Input Scan" style="height: 250px; object-fit: contain;" />
            </div>
            <div class="mt-2 small text-secondary">
              Scan ID: <span class="text-light fw-semibold">{{ scan.scan_uid }}</span> · {{ scan.plant_name }}
            </div>
          </div>
        </div>

        <div class="col-lg-4">
          <div class="glass-card h-100">
            <h6 class="fw-bold mb-2">AI Detection ({{ scan.detected_regions_count }} regions)</h6>
            <div class="image-frame" style="height: 250px;">
              <img :src="scan.detection_image" alt="AI Detection" style="height: 250px; object-fit: contain;" />
            </div>
            <div class="mt-2 small text-secondary">
              YOLO: <span class="text-success fw-semibold">{{ scan.yolo_disease }}</span> ({{ (scan.yolo_confidence * 100).toFixed(1) }}%)
            </div>
          </div>
        </div>

        <div class="col-lg-4">
          <div class="glass-card h-100 d-flex flex-column justify-content-between">
            <div>
              <h6 class="fw-bold mb-2">Disease Severity Score</h6>
              <div class="display-5 fw-bold text-success">{{ scan.severity_score }}%</div>
              <span :class="scan.severity_score >= 30 ? 'badge-danger' : scan.severity_score >= 10 ? 'badge-warn' : 'badge-botanical'">
                {{ scan.severity_level }}
              </span>
              <p class="small text-secondary mt-3 mb-2">
                Computed deterministically from segmented lesion area (<strong>{{ scan.lesion_area_px.toLocaleString() }} px</strong>)
                divided by segmented leaf area (<strong>{{ scan.leaf_area_px.toLocaleString() }} px</strong>).
              </p>
            </div>
            <div class="p-3 rounded-3" style="background: rgba(8,15,12,0.75); border: 1px solid var(--border-glass);">
              <div class="small text-secondary">Detected Disease</div>
              <div class="fw-bold text-light">{{ scan.final_disease }}</div>
              <div class="small text-secondary mt-1">
                RF: {{ scan.rf_disease }} ({{ (scan.rf_probability * 100).toFixed(1) }}%)
              </div>
            </div>
          </div>
        </div>
      </div>

      <!-- Second Row: Symptom Distribution & Disease Progression -->
      <div class="row g-4">
        <div class="col-lg-6">
          <ChartCard
            title="Symptom / Class Probability Distribution"
            subtitle="Random Forest probability across trained classes"
            type="bar"
            :data="symptomChartData"
            :height="240"
          />
        </div>
        <div class="col-lg-6">
          <div v-if="scan.progression && scan.progression.length >= 2" class="h-100">
            <ChartCard
              title="Disease Progression Over Time"
              subtitle="Repeated scans in the same plantation block"
              type="line"
              :data="progressionChartData"
              :height="240"
            />
          </div>
          <div v-else class="glass-card h-100 d-flex flex-column justify-content-center align-items-center text-center">
            <i class="bi bi-graph-up text-secondary fs-2 mb-2"></i>
            <h6 class="fw-semibold">Disease Progression Unavailable</h6>
            <p class="small text-secondary mb-0" style="max-width: 360px;">
              Disease Progression is only plotted when at least 2 repeated scans exist for the same plantation project/block.
            </p>
          </div>
        </div>
      </div>

      <!-- Diagnosis Summary & Recommended Treatment -->
      <div class="glass-card">
        <h5 class="fw-bold mb-2">Diagnosis Summary</h5>
        <p class="text-light mb-4">{{ scan.diagnosis_summary }}</p>

        <div v-if="scan.treatment" class="row g-4">
          <div class="col-md-6">
            <h6 class="text-success fw-bold">
              <i class="bi bi-clipboard2-pulse me-2"></i>Recommended Treatment — {{ scan.treatment.display_name }}
            </h6>
            <div class="small text-secondary fst-italic mb-2">{{ scan.treatment.scientific_name }}</div>
            <div class="mb-3">
              <div class="small fw-semibold text-light mb-1">Symptoms</div>
              <ul class="small text-secondary mb-0">
                <li v-for="(s, i) in scan.treatment.symptoms" :key="i">{{ s }}</li>
              </ul>
            </div>
            <div>
              <div class="small fw-semibold text-light mb-1">Causes</div>
              <p class="small text-secondary mb-0">{{ scan.treatment.causes }}</p>
            </div>
          </div>

          <div class="col-md-6">
            <div class="mb-3">
              <div class="small fw-semibold text-light mb-1">Treatment & Management</div>
              <ul class="small text-secondary mb-0">
                <li v-for="(t, i) in scan.treatment.treatment" :key="i">{{ t }}</li>
              </ul>
            </div>
            <div class="mb-3">
              <div class="small fw-semibold text-light mb-1">Prevention</div>
              <ul class="small text-secondary mb-0">
                <li v-for="(p, i) in scan.treatment.prevention" :key="i">{{ p }}</li>
              </ul>
            </div>
            <div>
              <div class="small fw-semibold text-light mb-1">Scientific References</div>
              <ul class="small text-secondary mb-0">
                <li v-for="(r, i) in scan.treatment.references" :key="i">{{ r }}</li>
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, watch } from 'vue'
import { useRoute } from 'vue-router'
import api from '../services/api'
import ChartCard from '../components/ChartCard.vue'

const route = useRoute()
const scan = ref(null)
const loading = ref(false)
const errorMsg = ref('')

async function loadScan() {
  loading.value = true
  errorMsg.value = ''
  try {
    let uid = route.params.scanUid
    if (!uid) {
      const listRes = await api.getScans()
      if (listRes.data.scans && listRes.data.scans.length > 0) {
        uid = listRes.data.scans[0].scan_uid
      }
    }
    if (uid) {
      const res = await api.getScanDetail(uid)
      scan.value = res.data
    } else {
      scan.value = null
    }
  } catch (err) {
    errorMsg.value = err.response?.data?.detail || err.message || 'Failed to load scan detail.'
    scan.value = null
  } finally {
    loading.value = false
  }
}

const symptomChartData = computed(() => {
  const probs = scan.value?.rf_probabilities || {}
  return {
    labels: Object.keys(probs),
    datasets: [
      {
        label: 'Probability (%)',
        data: Object.values(probs).map((v) => +(v * 100).toFixed(2)),
        backgroundColor: '#22c55e',
        borderRadius: 6,
      },
    ],
  }
})

const progressionChartData = computed(() => {
  const prog = scan.value?.progression || []
  return {
    labels: prog.map((p) => p.scan_uid),
    datasets: [
      {
        label: 'Severity (%)',
        data: prog.map((p) => p.severity_score),
        borderColor: '#f59e0b',
        backgroundColor: 'rgba(245, 158, 11, 0.2)',
        tension: 0.3,
        fill: true,
      },
    ],
  }
})

onMounted(loadScan)
watch(() => route.params.scanUid, loadScan)
</script>
