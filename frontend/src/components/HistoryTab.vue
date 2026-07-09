<script setup>
import { ref, onMounted, computed } from 'vue'
import { api } from '../api.js'

const PAGE_SIZE = 10

const stats = ref({})
const rows = ref([])
const page = ref(1)

onMounted(async () => {
  stats.value = await api.stats()
  rows.value = await api.history(500)
})

const disliked = computed(() => rows.value.filter(r => r.feedback === 'dislike' && r.feedback_comment))

const totalPages = computed(() => Math.max(1, Math.ceil(rows.value.length / PAGE_SIZE)))
const pageRows = computed(() => {
  const start = (page.value - 1) * PAGE_SIZE
  return rows.value.slice(start, start + PAGE_SIZE)
})
// windowed page numbers: 1 … 4 5 [6] 7 8 … 20
const pageNums = computed(() => {
  const t = totalPages.value, c = page.value, out = []
  for (let p = 1; p <= t; p++) {
    if (p === 1 || p === t || Math.abs(p - c) <= 2) out.push(p)
    else if (out[out.length - 1] !== '…') out.push('…')
  }
  return out
})
function go(p) { if (p >= 1 && p <= totalPages.value) page.value = p }
</script>

<template>
  <div class="history-tab">
    <div class="metrics">
      <div><strong>{{ stats.count }}</strong><br />questions asked</div>
      <div><strong>{{ stats.avg_total }}s</strong><br />avg response</div>
      <div><strong>{{ stats.max_total }}s</strong><br />slowest</div>
      <div><strong>{{ stats.refused }}</strong><br />refused</div>
      <div><strong>{{ stats.likes }}</strong><br />👍 liked</div>
      <div><strong>{{ stats.dislikes }}</strong><br />👎 disliked</div>
    </div>
    <p class="hint">Full log DB: <code>data/rag_logs.db</code> (SQLite) · raw: <code>logs/queries.jsonl</code></p>

    <template v-if="disliked.length">
      <h4>👎 Reported problems</h4>
      <div class="dislike-box">
        <details v-for="r in disliked" :key="r.id">
          <summary>{{ r.ts }} — {{ r.question }}</summary>
          <p><strong>Why:</strong> {{ r.feedback_comment }}</p>
          <p class="hint">answer: {{ r.answer }}</p>
        </details>
      </div>
    </template>

    <h4>All questions</h4>
    <div v-if="!rows.length" class="hint">No questions logged yet. Ask something in the Ask tab.</div>
    <template v-else>
      <div class="table-box">
        <table>
          <thead>
            <tr><th>time</th><th>question</th><th>total_s</th><th>refused</th><th>feedback</th><th>sources</th></tr>
          </thead>
          <tbody>
            <tr v-for="r in pageRows" :key="r.id">
              <td>{{ r.ts }}</td>
              <td>{{ r.question }}</td>
              <td>{{ r.total_s }}</td>
              <td>{{ r.refused ? 'yes' : '' }}</td>
              <td>{{ r.feedback || '' }}</td>
              <td>{{ r.sources }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="pager">
        <button :disabled="page === 1" @click="go(page - 1)">‹ prev</button>
        <template v-for="(p, i) in pageNums" :key="i">
          <span v-if="p === '…'" class="dots">…</span>
          <button v-else :class="{ active: p === page }" @click="go(p)">{{ p }}</button>
        </template>
        <button :disabled="page === totalPages" @click="go(page + 1)">next ›</button>
        <span class="hint pager-info">
          {{ (page - 1) * PAGE_SIZE + 1 }}–{{ Math.min(page * PAGE_SIZE, rows.length) }} of {{ rows.length }}
        </span>
      </div>
    </template>
  </div>
</template>

<style scoped>
/* The TABLE scrolls inside this box — the page itself stays put. */
.table-box { max-height: 420px; overflow-y: auto; border: 1px solid #262b3a; border-radius: 8px; }
.table-box table { margin-top: 0; }
.table-box thead th { position: sticky; top: 0; background: #14161f; }
.dislike-box { max-height: 260px; overflow-y: auto; border: 1px solid #262b3a; border-radius: 8px; padding: 4px 8px; }
.pager { display: flex; align-items: center; gap: 4px; margin-top: 10px; flex-wrap: wrap; }
.pager button {
  background: #1c2030; border: 1px solid #262b3a; color: #cdd3e1;
  border-radius: 6px; padding: 4px 10px; font-size: 13px;
}
.pager button:hover:not(:disabled) { background: #262b3a; }
.pager button.active { background: #6366f1; border-color: #6366f1; color: #fff; }
.pager button:disabled { opacity: .4; cursor: default; }
.pager .dots { padding: 0 4px; color: #8b93a7; }
.pager-info { margin-left: auto; }
</style>
