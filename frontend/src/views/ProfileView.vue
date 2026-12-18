<template>
  <div class="row g-4">
    <div class="col-lg-6">
      <div class="glass-card">
        <h5 class="fw-bold mb-3">Agronomist / User Profile</h5>
        <div class="mb-3">
          <label class="form-label small text-secondary">Full Name</label>
          <input v-model="settings.agronomist_name" type="text" class="form-control" />
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Role / Specialization</label>
          <input v-model="settings.agronomist_role" type="text" class="form-control" />
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Research Station / Estate</label>
          <input v-model="settings.agronomist_station" type="text" class="form-control" />
        </div>
        <button class="btn btn-botanical" @click="save">Save Profile</button>
        <div v-if="saved" class="alert alert-success small mt-3 mb-0">Profile updated in SQLite.</div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import api from '../services/api'

const settings = ref({ agronomist_name: '', agronomist_role: '', agronomist_station: '' })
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
