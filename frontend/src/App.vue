<script setup>
import { ref, computed } from 'vue'
import Sidebar from './components/Sidebar.vue'
import AskTab from './components/AskTab.vue'
import AddDocumentsTab from './components/AddDocumentsTab.vue'
import HistoryTab from './components/HistoryTab.vue'
import { CATEGORIES } from './categories.js'

const category = ref(null)
const tab = ref('ask')
const categoryLabel = computed(() => CATEGORIES.find(c => c.key === category.value)?.label || 'All')
</script>

<template>
  <div class="layout">
    <Sidebar v-model="category" />
    <main>
      <nav class="tabs">
        <button :class="{ active: tab === 'ask' }" @click="tab = 'ask'">Ask</button>
        <button :class="{ active: tab === 'add' }" @click="tab = 'add'">Add documents</button>
        <button :class="{ active: tab === 'history' }" @click="tab = 'history'">History</button>
      </nav>
      <AskTab v-if="tab === 'ask'" :category="category" :category-label="categoryLabel" />
      <AddDocumentsTab v-else-if="tab === 'add'" />
      <HistoryTab v-else-if="tab === 'history'" />
    </main>
  </div>
</template>
