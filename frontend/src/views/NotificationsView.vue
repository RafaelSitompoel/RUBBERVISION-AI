<template>
  <div class="glass-card">
    <div class="d-flex justify-content-between align-items-center mb-3">
      <div>
        <h5 class="fw-bold mb-0">System & Diagnostic Notifications</h5>
        <small class="text-secondary">{{ unreadCount }} unread notification(s)</small>
      </div>
      <button type="button" class="btn btn-glass btn-sm" :disabled="busy" @click="markAll">
        <span v-if="busy" class="spinner-border spinner-border-sm me-1"></span>
        Mark All Read
      </button>
    </div>

    <div v-if="statusMsg" class="alert alert-success small py-2 mb-3">{{ statusMsg }}</div>

    <div v-if="notifications.length === 0" class="text-secondary small py-4 text-center">No notifications yet.</div>
    <div
      v-for="n in notifications"
      :key="n.id"
      class="p-3 rounded-3 mb-2"
      :style="{
        background: n.is_read ? 'rgba(8,15,12,0.45)' : 'rgba(16,36,26,0.85)',
        border: n.is_read ? '1px solid var(--border-glass)' : '1px solid rgba(52, 211, 153, 0.35)',
        opacity: n.is_read ? 0.78 : 1,
      }"
    >
      <div class="d-flex justify-content-between align-items-center gap-2">
        <div class="d-flex align-items-center gap-2">
          <span v-if="!n.is_read" class="badge bg-success rounded-pill" style="font-size: 0.65rem;">NEW</span>
          <strong class="text-light">{{ n.title }}</strong>
        </div>
        <div class="d-flex align-items-center gap-2">
          <span class="small text-secondary">{{ n.is_read ? 'Read' : 'Unread' }}</span>
          <span :class="n.level === 'error' ? 'badge-danger' : n.level === 'warning' ? 'badge-warn' : 'badge-botanical'">{{ n.level }}</span>
        </div>
      </div>
      <div class="small text-secondary mt-1">{{ n.message }}</div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import api from '../services/api'

const notifications = ref([])
const busy = ref(false)
const statusMsg = ref('')

const unreadCount = computed(() => notifications.value.filter((n) => !n.is_read).length)

async function load() {
  const res = await api.getNotifications()
  notifications.value = res.data.notifications || []
}

async function markAll() {
  busy.value = true
  statusMsg.value = ''
  try {
    await api.markNotificationsRead()
    await load()
    window.dispatchEvent(new CustomEvent('notifications-updated'))
    statusMsg.value = 'All notifications marked as read.'
    setTimeout(() => (statusMsg.value = ''), 2500)
  } finally {
    busy.value = false
  }
}

onMounted(load)
</script>
