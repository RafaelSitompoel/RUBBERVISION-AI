<template>
  <div class="glass-card">
    <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3">
      <div>
        <h5 class="fw-bold mb-0">Historical Scan Log</h5>
        <small class="text-secondary">Verified leaf diagnoses stored in SQLite</small>
      </div>
      <div class="d-flex gap-2 flex-wrap">
        <input v-model="search" type="text" class="form-control form-control-sm" style="width: 180px;" placeholder="Search Scan ID / Disease..." @input="loadScans" />
        <select v-model="sortBy" class="form-select form-select-sm" style="width: 150px;" @change="loadScans">
          <option value="created_at">Sort: Date</option>
          <option value="severity_score">Sort: Severity</option>
          <option value="yolo_confidence">Sort: YOLO Conf</option>
        </select>
        <a :href="exportCsvUrl" class="btn btn-glass btn-sm">
          <i class="bi bi-filetype-csv me-1"></i> Export CSV
        </a>
        <a :href="exportExcelUrl" class="btn btn-botanical btn-sm">
          <i class="bi bi-file-earmark-excel me-1"></i> Export Excel (.xlsx)
        </a>
      </div>
    </div>

    <div class="table-responsive">
      <table class="table table-dark-botanical align-middle mb-0">
        <thead>
          <tr>
            <th>Scan ID</th>
            <th>Date</th>
            <th>Images</th>
            <th>Final Diagnosis</th>
            <th>YOLO Result</th>
            <th>RF Result</th>
            <th>Severity</th>
            <th>Time</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          <tr v-if="scans.length === 0">
            <td colspan="9" class="text-center text-secondary py-4">No historical scans found.</td>
          </tr>
          <tr v-for="s in scans" :key="s.id">
            <td class="fw-semibold text-success">{{ s.scan_uid }}</td>
            <td class="small">{{ new Date(s.created_at).toLocaleString() }}</td>
            <td>
              <div class="d-flex gap-1">
                <img :src="s.original_image" alt="Orig" style="width: 38px; height: 38px; object-fit: cover; border-radius: 6px;" />
                <img :src="s.detection_image" alt="Det" style="width: 38px; height: 38px; object-fit: cover; border-radius: 6px;" />
              </div>
            </td>
            <td>
              <span :class="s.needs_review ? 'badge-warn' : 'badge-botanical'">{{ s.final_disease }}</span>
            </td>
            <td class="small">{{ s.yolo_disease }} ({{ (s.yolo_confidence * 100).toFixed(1) }}%)</td>
            <td class="small">{{ s.rf_disease }} ({{ (s.rf_probability * 100).toFixed(1) }}%)</td>
            <td>{{ s.severity_score }}% ({{ s.severity_level }})</td>
            <td class="small">{{ s.processing_time_ms }} ms</td>
            <td>
              <div class="d-flex gap-1">
                <button type="button" class="btn btn-glass btn-sm" @click="openDetail(s.scan_uid)">Detail</button>
                <button type="button" class="btn btn-outline-danger btn-sm" @click="removeScan(s.id)">
                  <i class="bi bi-trash"></i>
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { useRouter } from 'vue-router'
import api from '../services/api'

const router = useRouter()
const scans = ref([])
const search = ref('')
const sortBy = ref('created_at')
const exportCsvUrl = api.exportScansCsvUrl()
const exportExcelUrl = api.exportScansExcelUrl()

function openDetail(scanUid) {
  if (!scanUid) return
  router.push(`/analysis/${scanUid}`)
}

async function loadScans() {
  const res = await api.getScans({ search: search.value || undefined, sort_by: sortBy.value, order: 'desc' })
  scans.value = res.data.scans || []
}

async function removeScan(id) {
  await api.deleteScan(id)
  await loadScans()
}

onMounted(loadScans)
</script>
