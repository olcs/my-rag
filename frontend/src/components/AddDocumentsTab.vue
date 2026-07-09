<script setup>
import { ref } from 'vue'
import { api } from '../api.js'

const file = ref(null)
const vendor = ref('unknown')
const product = ref('unknown')
const docType = ref('manual')
const department = ref('engineering')
const sensitivity = ref('internal')
const category = ref('it_general')
const status = ref('')
const busy = ref(false)

function onFile(e) {
  file.value = e.target.files[0] || null
}

async function submit() {
  if (!file.value) return
  busy.value = true
  status.value = ''
  try {
    const rec = await api.uploadDocument(file.value, {
      vendor: vendor.value, product: product.value, doc_type: docType.value,
      department: department.value, sensitivity: sensitivity.value, category: category.value,
    })
    status.value = rec.skipped === 'duplicate'
      ? `⚠️ Already indexed (same content, sha ${rec.doc_sha}) — discarded, not re-indexed.`
      : `✅ Indexed ${rec.indexed_chunks} chunks. Collection now holds ${rec.total_points} points.`
  } catch (e) {
    status.value = `❌ ${e.message}`
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <div class="add-tab">
    <p>Upload a PDF and label it. Labels power security/routing filters and can't be
      auto-inferred, so set them here.</p>
    <input type="file" accept="application/pdf" @change="onFile" />

    <div class="grid">
      <label>vendor <input v-model="vendor" /></label>
      <label>product <input v-model="product" /></label>
      <label>doc_type
        <select v-model="docType">
          <option>manual</option><option>spec</option><option>report</option>
          <option>policy</option><option>release_notes</option>
        </select>
      </label>
      <label>department
        <select v-model="department">
          <option>engineering</option><option>IT</option><option>operations</option><option>other</option>
        </select>
      </label>
      <label>sensitivity
        <select v-model="sensitivity">
          <option>internal</option><option>confidential</option><option>public</option>
        </select>
      </label>
      <label>category
        <select v-model="category">
          <option value="robot">🤖 Robot & Equipment</option>
          <option value="itips">💻 iTips (Taikisha)</option>
          <option value="it_general">🗂️ IT & General</option>
        </select>
      </label>
    </div>

    <button @click="submit" :disabled="busy || !file">{{ busy ? 'Ingesting…' : 'Ingest + index' }}</button>
    <p v-if="status">{{ status }}</p>
  </div>
</template>
