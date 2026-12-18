<template>
  <div class="d-flex flex-column gap-4">
    <!-- Actions Row -->
    <div class="row g-4">
      <div class="col-lg-6">
        <div class="glass-card h-100">
          <h6 class="fw-bold mb-2">Download Real Public Dataset</h6>
          <p class="small text-secondary mb-3">
            Fetch verified <em>Hevea brasiliensis</em> leaf disease images directly from registered open research repositories.
          </p>
          <div class="d-flex gap-2">
            <select v-model="selectedPreset" class="form-select">
              <option v-for="(info, key) in presets" :key="key" :value="key">
                {{ info.name }} ({{ info.license }})
              </option>
            </select>
            <button class="btn btn-botanical text-nowrap" :disabled="busy" @click="downloadPreset">
              <span v-if="busy" class="spinner-border spinner-border-sm me-1"></span>
              Download & Scan
            </button>
          </div>
        </div>
      </div>

      <div class="col-lg-6">
        <div class="glass-card h-100">
          <h6 class="fw-bold mb-2">Import Custom ZIP Dataset</h6>
          <p class="small text-secondary mb-3">
            Upload a ZIP archive (YOLO format with <code>data.yaml</code> or class folders). Automatic validation, deduplication & split.
          </p>
          <div class="row g-2">
            <div class="col-md-5">
              <input v-model="zipName" type="text" class="form-control" placeholder="Dataset Name" />
            </div>
            <div class="col-md-4">
              <input type="file" accept=".zip" class="form-control" @change="e => zipFile = e.target.files[0]" />
            </div>
            <div class="col-md-3">
              <button class="btn btn-glass w-100" :disabled="!zipFile || busy" @click="uploadZip">Import ZIP</button>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="statusMsg" class="alert alert-success small mb-0">{{ statusMsg }}</div>
    <div v-if="errorMsg" class="alert alert-danger small mb-0">{{ errorMsg }}</div>

    <!-- Active Dataset Summary -->
    <div v-if="activeDataset" class="glass-card">
      <div class="d-flex justify-content-between align-items-start flex-wrap gap-2 mb-3">
        <div>
          <h5 class="fw-bold mb-1">{{ activeDataset.name }}</h5>
          <div class="small text-secondary">
            Source: <a v-if="activeDataset.source_url" :href="activeDataset.source_url" target="_blank" class="text-success">{{ activeDataset.source_url }}</a>
            · License: {{ activeDataset.license || 'N/A' }}
          </div>
        </div>
        <div class="d-flex gap-2 flex-wrap">
          <button class="btn btn-glass btn-sm" :disabled="busy" @click="rescan(activeDataset.id)">
            <i class="bi bi-arrow-repeat me-1"></i> Re-scan & Validate
          </button>
          <a :href="exportCsvUrl" class="btn btn-glass btn-sm">
            <i class="bi bi-filetype-csv me-1"></i> Export CSV
          </a>
          <a :href="exportExcelUrl" class="btn btn-glass btn-sm">
            <i class="bi bi-file-earmark-excel me-1"></i> Export Excel (.xlsx)
          </a>
          <a :href="exportUrl" class="btn btn-botanical btn-sm">
            <i class="bi bi-download me-1"></i> Export YOLO ZIP
          </a>
        </div>
      </div>

      <div class="row g-3 mb-3">
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Valid Images</div><div class="kpi-value">{{ activeDataset.total_images }}</div></div></div>
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Classes</div><div class="kpi-value">{{ activeDataset.total_classes }}</div></div></div>
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Train / Val / Test</div><div class="kpi-value" style="font-size:1.1rem">{{ activeDataset.train_count }}/{{ activeDataset.val_count }}/{{ activeDataset.test_count }}</div></div></div>
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Corrupted</div><div class="kpi-value">{{ activeDataset.corrupted_count }}</div></div></div>
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Duplicates</div><div class="kpi-value">{{ activeDataset.duplicate_count }}</div></div></div>
        <div class="col-6 col-md-2"><div class="kpi-card"><div class="kpi-label">Missing Labels</div><div class="kpi-value">{{ activeDataset.missing_labels_count }}</div></div></div>
      </div>

      <!-- Class Management Table -->
      <div class="table-responsive">
        <table class="table table-dark-botanical align-middle mb-0">
          <thead>
            <tr>
              <th>Index</th>
              <th>Class Name</th>
              <th>Display Name</th>
              <th>Scientific Name</th>
              <th>Type</th>
              <th>Images</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="c in activeDataset.classes" :key="c.id">
              <td>{{ c.class_index }}</td>
              <td class="fw-semibold text-light">{{ c.name }}</td>
              <td>{{ c.display_name }}</td>
              <td class="fst-italic text-secondary">{{ c.scientific_name }}</td>
              <td>
                <span :class="c.is_healthy ? 'badge-botanical' : 'badge-warn'">
                  {{ c.is_healthy ? 'Healthy' : 'Diseased' }}
                </span>
              </td>
              <td class="fw-bold">{{ c.image_count }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Image Preview & Annotation Explorer -->
    <div class="glass-card">
      <div class="d-flex justify-content-between align-items-center flex-wrap gap-2 mb-3">
        <h6 class="fw-bold mb-0">Dataset Image Explorer & Annotation Verification ({{ totalImages }} total)</h6>
        <div class="d-flex gap-2 flex-wrap">
          <input v-model="searchQuery" type="text" class="form-control form-control-sm" style="width: 170px;" placeholder="Search filename..." @input="loadImages(1)" />
          <select v-model="filterClass" class="form-select form-select-sm" style="width: 160px;" @change="loadImages(1)">
            <option value="">All Classes</option>
            <option v-for="c in activeDataset?.classes || []" :key="c.id" :value="c.name">{{ c.name }}</option>
          </select>
          <select v-model="filterSplit" class="form-select form-select-sm" style="width: 120px;" @change="loadImages(1)">
            <option value="">All Splits</option>
            <option value="train">Train</option>
            <option value="val">Validation</option>
            <option value="test">Test</option>
          </select>
        </div>
      </div>

      <div class="row g-3">
        <div v-for="img in images" :key="img.id" class="col-6 col-md-4 col-lg-2">
          <div class="p-2 rounded-3 h-100 d-flex flex-column" style="background: rgba(8,15,12,0.8); border: 1px solid var(--border-glass);">
            <div class="image-frame mb-2" style="height: 110px;">
              <img :src="img.url" :alt="img.filename" style="height: 110px; object-fit: cover;" />
            </div>
            <div class="small fw-semibold text-truncate text-light">{{ img.filename }}</div>
            <div class="small text-success text-truncate">{{ img.class_name }}</div>
            <div class="d-flex justify-content-between align-items-center mt-auto pt-1">
              <span class="badge bg-dark border border-secondary" style="font-size: 0.65rem;">{{ img.split }}</span>
              <span class="small text-secondary" style="font-size: 0.68rem;">{{ img.boxes.length }} box</span>
            </div>
          </div>
        </div>
      </div>

      <div class="d-flex justify-content-between align-items-center mt-3">
        <small class="text-secondary">Page {{ page }}</small>
        <div class="d-flex gap-2">
          <button class="btn btn-glass btn-sm" :disabled="page <= 1" @click="loadImages(page - 1)">Prev</button>
          <button class="btn btn-glass btn-sm" :disabled="page * 24 >= totalImages" @click="loadImages(page + 1)">Next</button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import api from '../services/api'

const presets = ref({})
const selectedPreset = ref('rubber-tree-leaf-disease-ph')
const datasets = ref([])
const zipName = ref('Custom Rubber Dataset')
const zipFile = ref(null)
const busy = ref(false)
const statusMsg = ref('')
const errorMsg = ref('')

const images = ref([])
const totalImages = ref(0)
const page = ref(1)
const searchQuery = ref('')
const filterClass = ref('')
const filterSplit = ref('')

const activeDataset = computed(() => datasets.value.find((d) => d.is_active) || datasets.value[0] || null)
const exportUrl = api.exportDatasetUrl()
const exportCsvUrl = api.exportDatasetCsvUrl()
const exportExcelUrl = api.exportDatasetExcelUrl()

async function loadAll() {
  const [pRes, dRes] = await Promise.all([api.getDatasetPresets(), api.getDatasets()])
  presets.value = pRes.data.presets || {}
  datasets.value = dRes.data.datasets || []
  await loadImages(1)
}

async function loadImages(p = 1) {
  page.value = p
  const res = await api.getActiveDatasetImages({
    page: p,
    page_size: 24,
    class_name: filterClass.value || undefined,
    split: filterSplit.value || undefined,
    search: searchQuery.value || undefined,
  })
  images.value = res.data.images || []
  totalImages.value = res.data.total || 0
}

async function downloadPreset() {
  busy.value = true
  statusMsg.value = ''
  errorMsg.value = ''
  try {
    const res = await api.downloadDataset(selectedPreset.value)
    statusMsg.value = res.data.message
    await loadAll()
  } catch (err) {
    errorMsg.value = err.response?.data?.detail || err.message
  } finally {
    busy.value = false
  }
}

async function uploadZip() {
  if (!zipFile.value) return
  busy.value = true
  statusMsg.value = ''
  errorMsg.value = ''
  try {
    const fd = new FormData()
    fd.append('file', zipFile.value)
    fd.append('dataset_name', zipName.value)
    const res = await api.importDatasetZip(fd)
    statusMsg.value = res.data.message
    await loadAll()
  } catch (err) {
    errorMsg.value = err.response?.data?.detail || err.message
  } finally {
    busy.value = false
  }
}

async function rescan(id) {
  busy.value = true
  try {
    const res = await api.rescanDataset(id)
    statusMsg.value = res.data.message
    await loadAll()
  } finally {
    busy.value = false
  }
}

onMounted(loadAll)
</script>
