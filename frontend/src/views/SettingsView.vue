<template>
  <div class="row g-4">
    <div class="col-lg-6">
      <div class="glass-card">
        <h5 class="fw-bold mb-3">AI Engine & System Settings</h5>
        <div class="mb-3">
          <label class="form-label small text-secondary">Default YOLO Confidence Threshold</label>
          <input v-model="settings.default_confidence_threshold" type="number" step="0.05" min="0.1" max="0.9" class="form-control" />
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Default Plant / Species Name</label>
          <input v-model="settings.default_plant_name" type="text" class="form-control" />
        </div>
        <button class="btn btn-botanical" @click="save">Save Settings</button>
        <div v-if="saved" class="alert alert-success small mt-3 mb-0">Settings saved to SQLite.</div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import api from '../services/api'

const settings = ref({ default_confidence_threshold: '0.25', default_plant_name: 'Hevea brasiliensis (Rubber Tree)' })
const saved = ref(false)

onMounted(async () => {
  const res = await api.getSettings()
  settings.value = res.data.settings || {}
})

async function save() {
  await api.updateSettings(settings.value)
  saved.value = true
  setTimeout(() => (saved.value = false), 2500)
}
</script>
