<script setup>
import { ref, onMounted, computed } from 'vue'
import { api } from '../api.js'
import { CATEGORIES } from '../categories.js'

const props = defineProps(['modelValue'])
const emit = defineEmits(['update:modelValue'])

const docs = ref({})
const meta = ref({})

onMounted(async () => {
  try {
    docs.value = await api.documents()
    meta.value = await api.meta()
  } catch (e) {
    console.error('sidebar load failed', e)
  }
})

const shown = computed(() =>
  Object.entries(docs.value).filter(([, m]) => !props.modelValue || m.category === props.modelValue)
)
</script>

<template>
  <aside class="sidebar">
    <h2>myRAG</h2>
    <p class="meta" v-if="meta.llm">LLM: <code>{{ meta.llm }}</code> · {{ meta.indexed_points }} pts</p>

    <h3>Category</h3>
    <ul class="cat-list">
      <li v-for="c in CATEGORIES" :key="c.label">
        <button :class="{ active: modelValue === c.key }" @click="emit('update:modelValue', c.key)">
          {{ c.label }}
        </button>
      </li>
    </ul>

    <h3>{{ shown.length }} document(s)</h3>
    <ul class="doc-list">
      <li v-for="[src, m] in shown" :key="src">{{ src }} — {{ m.product || '?' }} ({{ m.doc_type || 'doc' }})</li>
    </ul>
  </aside>
</template>
