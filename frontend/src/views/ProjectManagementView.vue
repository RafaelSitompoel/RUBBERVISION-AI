<template>
  <div class="row g-4">
    <div class="col-lg-4">
      <div class="glass-card">
        <h5 class="fw-bold mb-2">New Plantation Project</h5>
        <p class="small text-secondary mb-3">Organize leaf scans by plantation block to enable longitudinal Disease Progression tracking.</p>
        <div class="mb-2">
          <label class="form-label small text-secondary">Project / Block Name</label>
          <input v-model="form.name" type="text" class="form-control" placeholder="e.g. Block A - North Estate" />
        </div>
        <div class="mb-2">
          <label class="form-label small text-secondary">Location</label>
          <input v-model="form.location" type="text" class="form-control" placeholder="e.g. Palembang, South Sumatra" />
        </div>
        <div class="row g-2 mb-2">
          <div class="col-6">
            <label class="form-label small text-secondary">Tree Count</label>
            <input v-model.number="form.tree_count" type="number" class="form-control" />
          </div>
          <div class="col-6">
            <label class="form-label small text-secondary">Clone Variety</label>
            <input v-model="form.clone_variety" type="text" class="form-control" />
          </div>
        </div>
        <div class="mb-3">
          <label class="form-label small text-secondary">Description</label>
          <textarea v-model="form.description" rows="2" class="form-control"></textarea>
        </div>
        <button class="btn btn-botanical w-100" :disabled="!form.name" @click="create">Create Project</button>
      </div>
    </div>

    <div class="col-lg-8">
      <div class="glass-card">
        <h5 class="fw-bold mb-3">Plantation Monitoring Projects</h5>
        <div v-if="projects.length === 0" class="text-secondary small py-4 text-center">
          No plantation projects created yet.
        </div>
        <div v-for="p in projects" :key="p.id" class="p-3 rounded-3 mb-2 d-flex justify-content-between align-items-center" style="background: rgba(8,15,12,0.75); border: 1px solid var(--border-glass);">
          <div>
            <div class="fw-bold text-light">{{ p.name }}</div>
            <div class="small text-secondary">{{ p.location }} · {{ p.clone_variety }} · {{ p.tree_count }} trees · {{ p.scan_count }} scan(s)</div>
          </div>
          <button class="btn btn-outline-danger btn-sm" @click="remove(p.id)"><i class="bi bi-trash"></i></button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import api from '../services/api'

const projects = ref([])
const form = ref({ name: '', location: '', tree_count: 100, clone_variety: 'PB 260 / RRIM 600', description: '' })

async function load() {
  const res = await api.getProjects()
  projects.value = res.data.projects || []
}

async function create() {
  await api.createProject(form.value)
  form.value.name = ''
  form.value.description = ''
  await load()
}

async function remove(id) {
  await api.deleteProject(id)
  await load()
}

onMounted(load)
</script>
