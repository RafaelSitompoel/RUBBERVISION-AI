<template>
  <div class="glass-card h-100 d-flex flex-column">
    <div class="d-flex justify-content-between align-items-center mb-3">
      <div>
        <h6 class="mb-0 fw-semibold text-light">{{ title }}</h6>
        <small v-if="subtitle" class="text-secondary">{{ subtitle }}</small>
      </div>
      <slot name="header-extra"></slot>
    </div>
    <div class="flex-grow-1 position-relative" :style="{ minHeight: height + 'px' }">
      <canvas ref="canvasEl"></canvas>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, onBeforeUnmount, watch } from 'vue'
import Chart from 'chart.js/auto'

const props = defineProps({
  title: { type: String, required: true },
  subtitle: { type: String, default: '' },
  type: { type: String, default: 'bar' },
  data: { type: Object, required: true },
  options: { type: Object, default: () => ({}) },
  height: { type: Number, default: 250 },
})

const canvasEl = ref(null)
let chartInstance = null

const defaultOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      labels: { color: '#cbd5e1', font: { family: 'Inter', size: 11 } },
    },
  },
  scales: {
    x: {
      ticks: { color: '#94a3b8', font: { size: 11 } },
      grid: { color: 'rgba(52, 211, 153, 0.08)' },
    },
    y: {
      ticks: { color: '#94a3b8', font: { size: 11 } },
      grid: { color: 'rgba(52, 211, 153, 0.08)' },
    },
  },
}

function renderChart() {
  if (!canvasEl.value) return
  if (chartInstance) {
    chartInstance.destroy()
  }
  const mergedOptions =
    props.type === 'doughnut' || props.type === 'pie'
      ? {
          responsive: true,
          maintainAspectRatio: false,
          plugins: defaultOptions.plugins,
          ...props.options,
        }
      : {
          ...defaultOptions,
          ...props.options,
        }

  chartInstance = new Chart(canvasEl.value, {
    type: props.type,
    data: props.data,
    options: mergedOptions,
  })
}

onMounted(renderChart)
watch(() => [props.data, props.type], renderChart, { deep: true })
onBeforeUnmount(() => {
  if (chartInstance) chartInstance.destroy()
})
</script>
