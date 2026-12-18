<template>
  <div class="app-shell">
    <!-- Mobile Backdrop -->
    <div class="sidebar-backdrop" :class="{ show: mobileOpen }" @click="mobileOpen = false"></div>

    <!-- Sidebar -->
    <aside class="sidebar" :class="{ collapsed: isCollapsed, 'mobile-open': mobileOpen }">
      <div class="sidebar-brand justify-content-between">
        <div class="d-flex align-items-center gap-2 overflow-hidden">
          <div class="brand-icon flex-shrink-0">
            <i class="bi bi-flower1"></i>
          </div>
          <div class="brand-text">
            <div class="brand-title fw-bold text-light" style="font-size: 1.05rem;">RubberVision AI</div>
            <small class="text-secondary" style="font-size: 0.72rem;">Hevea Diagnostics</small>
          </div>
        </div>
        <button class="btn btn-sm text-secondary d-none d-lg-inline-flex p-1" title="Toggle Sidebar" @click="isCollapsed = !isCollapsed">
          <i class="bi" :class="isCollapsed ? 'bi-layout-sidebar' : 'bi-layout-sidebar-inset'"></i>
        </button>
      </div>

      <div class="nav-section-label">Diagnostics</div>
      <router-link to="/" class="nav-link-item" title="Dashboard" exact @click="mobileOpen = false">
        <i class="bi bi-grid-1x2-fill"></i> <span class="nav-label">Dashboard</span>
      </router-link>
      <router-link to="/analysis" class="nav-link-item" title="Disease Analysis" @click="mobileOpen = false">
        <i class="bi bi-heart-pulse-fill"></i> <span class="nav-label">Disease Analysis</span>
      </router-link>
      <router-link to="/scan" class="nav-link-item" title="Input Scan" @click="mobileOpen = false">
        <i class="bi bi-camera-fill"></i> <span class="nav-label">Input Scan</span>
      </router-link>

      <div class="nav-section-label">Data & Analytics</div>
      <router-link to="/dataset" class="nav-link-item" title="Dataset Management" @click="mobileOpen = false">
        <i class="bi bi-database-fill"></i> <span class="nav-label">Dataset Management</span>
      </router-link>
      <router-link to="/analytics" class="nav-link-item" title="Dataset Analytics" @click="mobileOpen = false">
        <i class="bi bi-bar-chart-line-fill"></i> <span class="nav-label">Dataset Analytics</span>
      </router-link>

      <div class="nav-section-label">Dual AI Engine</div>
      <router-link to="/train/yolo" class="nav-link-item" title="YOLO Training" @click="mobileOpen = false">
        <i class="bi bi-bounding-box"></i> <span class="nav-label">YOLO Training</span>
      </router-link>
      <router-link to="/train/rf" class="nav-link-item" title="Random Forest Training" @click="mobileOpen = false">
        <i class="bi bi-diagram-3-fill"></i> <span class="nav-label">Random Forest Training</span>
      </router-link>
      <router-link to="/models" class="nav-link-item" title="Model Management" @click="mobileOpen = false">
        <i class="bi bi-cpu-fill"></i> <span class="nav-label">Model Management</span>
      </router-link>

      <div class="nav-section-label">Workspace</div>
      <router-link to="/history" class="nav-link-item" title="Historical Scan Log" @click="mobileOpen = false">
        <i class="bi bi-clock-history"></i> <span class="nav-label">Historical Scan Log</span>
      </router-link>
      <router-link to="/projects" class="nav-link-item" title="Project Management" @click="mobileOpen = false">
        <i class="bi bi-folder2-open"></i> <span class="nav-label">Project Management</span>
      </router-link>
      <router-link to="/profile" class="nav-link-item" title="User/Profile Management" @click="mobileOpen = false">
        <i class="bi bi-person-badge-fill"></i> <span class="nav-label">User/Profile Management</span>
      </router-link>
      <router-link to="/notifications" class="nav-link-item" title="Notification" @click="mobileOpen = false">
        <i class="bi bi-bell-fill"></i>
        <span class="nav-label">Notification</span>
        <span v-if="unreadCount > 0" class="badge bg-success rounded-pill nav-badge ms-auto">{{ unreadCount }}</span>
      </router-link>
      <router-link to="/settings" class="nav-link-item mb-4" title="Settings" @click="mobileOpen = false">
        <i class="bi bi-gear-fill"></i> <span class="nav-label">Settings</span>
      </router-link>
    </aside>

    <!-- Main Area -->
    <div class="main-area" :class="{ 'sidebar-collapsed': isCollapsed }">
      <header class="topbar">
        <div class="d-flex align-items-center gap-3">
          <button class="btn btn-glass btn-sm d-lg-none" @click="mobileOpen = !mobileOpen">
            <i class="bi bi-list fs-5"></i>
          </button>
          <div>
            <h5 class="mb-0 fw-bold text-light">{{ route.name }}</h5>
            <small class="text-secondary d-none d-sm-inline">Intelligent Rubber Tree (Hevea brasiliensis) Leaf Pathology Engine</small>
          </div>
        </div>
        <div class="d-flex align-items-center gap-2 flex-wrap">
          <span :class="health.yolo_ready ? 'badge-botanical' : 'badge-warn'">
            <i class="bi bi-bounding-box me-1"></i>
            YOLOv8: {{ health.yolo_ready ? 'Ready' : 'Not Trained' }}
          </span>
          <span :class="health.rf_ready ? 'badge-botanical' : 'badge-warn'">
            <i class="bi bi-diagram-3 me-1"></i>
            RF: {{ health.rf_ready ? 'Ready' : 'Not Trained' }}
          </span>
          <router-link to="/scan" class="btn btn-botanical btn-sm">
            <i class="bi bi-plus-circle me-1"></i> New Leaf Scan
          </router-link>
        </div>
      </header>

      <main class="page-content">
        <router-view />
      </main>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { useRoute } from 'vue-router'
import api from '../services/api'

const route = useRoute()
const isCollapsed = ref(false)
const mobileOpen = ref(false)
const health = ref({ yolo_ready: false, rf_ready: false, status: 'connecting' })
const unreadCount = ref(0)
let statusTimer = null

async function refreshStatus() {
  try {
    const [hRes, nRes] = await Promise.all([api.getHealth(), api.getNotifications()])
    health.value = hRes.data
    unreadCount.value = nRes.data.unread_count || 0
  } catch {
    health.value = { yolo_ready: false, rf_ready: false, status: 'offline' }
  }
}

onMounted(() => {
  refreshStatus()
  statusTimer = setInterval(refreshStatus, 10000)
  window.addEventListener('notifications-updated', refreshStatus)
})

onBeforeUnmount(() => {
  if (statusTimer) clearInterval(statusTimer)
  window.removeEventListener('notifications-updated', refreshStatus)
})
</script>
