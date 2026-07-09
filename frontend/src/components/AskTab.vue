<script setup>
import { ref, computed } from 'vue'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import { api } from '../api.js'

const props = defineProps(['category', 'categoryLabel'])

const question = ref('')
const loading = ref(false)
const streaming = ref(false)
const streamText = ref('')          // grows token-by-token while the LLM writes
const streamMeta = ref(null)        // sources etc., known right after retrieval
const result = ref(null)
const error = ref('')
const feedbackState = ref(null) // null | 'like' | 'dislike_pending' | 'dislike_done'
const dislikeReason = ref('')

marked.setOptions({ breaks: true })
const md = (text) => DOMPurify.sanitize(marked.parse(text || ''))

// While streaming, render the partial text; once done, the final answer.
const answerHtml = computed(() =>
  md(streaming.value ? streamText.value : result.value?.answer))

async function ask() {
  if (!question.value.trim()) return
  loading.value = true
  streaming.value = true
  streamText.value = ''
  streamMeta.value = null
  result.value = null
  error.value = ''
  feedbackState.value = null
  dislikeReason.value = ''
  try {
    result.value = await api.askStream(question.value, props.category, {
      onToken: (t) => { streamText.value += t },
      onMeta: (m) => { streamMeta.value = m },
    })
  } catch (e) {
    // streaming unavailable (proxy buffering, old backend) → plain ask fallback
    try {
      result.value = await api.ask(question.value, props.category)
    } catch (e2) {
      error.value = e2.message
    }
  } finally {
    streaming.value = false
    loading.value = false
  }
}

async function like() {
  await api.feedback(result.value.db_id, 'like')
  feedbackState.value = 'like'
}

async function submitDislike() {
  if (!dislikeReason.value.trim()) return
  await api.feedback(result.value.db_id, 'dislike', dislikeReason.value.trim())
  feedbackState.value = 'dislike_done'
}

// Docling's table-to-text flattening can repeat an identical spanned/merged cell's value
// once per row it covers — collapse immediate duplicate ". "-separated segments for
// DISPLAY ONLY. The indexed/LLM-fed text is untouched, so retrieval accuracy is unaffected.
function dedupeSegments(text) {
  const parts = text.split('. ')
  const out = []
  for (let i = 0; i < parts.length; i++) {
    if (i === 0 || parts[i] !== parts[i - 1]) out.push(parts[i])
  }
  return out.join('. ')
}
</script>

<template>
  <div class="ask-tab">
    <div class="ask-row">
      <input v-model="question" @keyup.enter="ask" placeholder="e.g. what command clones the disk?" />
      <button @click="ask" :disabled="loading">{{ loading ? 'Asking…' : 'Ask' }}</button>
    </div>
    <p class="hint">myRAG can make mistakes. Check important info against the source documents.</p>
    <p class="hint" v-if="category">Scoped to category: <strong>{{ categoryLabel }}</strong></p>

    <p v-if="error" class="error">{{ error }}</p>

    <div v-if="streaming || result" class="answer-block">
      <h3>Answer</h3>
      <p v-if="streaming && streamMeta && !streamText" class="hint">
        📄 Found {{ streamMeta.n_hits }} relevant passage(s) in
        {{ (streamMeta.sources || []).join(', ') || '…' }} — writing the answer…
      </p>
      <div class="answer-md" :class="{ typing: streaming }" v-html="answerHtml"></div>

      <template v-if="result">
        <p class="badges">
          {{ result.timing.total_s }}s
          <span v-if="result.cached"> · ⚡ cached</span>
          <span v-if="result.table_lookup"> · 📊 exact table lookup (no LLM)</span>
          <span v-if="result.intent && result.intent !== 'document'"> · 💬 {{ result.intent }} (no document lookup)</span>
          <span v-else> · sources: {{ (result.sources || []).join(', ') || 'none' }}</span>
        </p>

        <details class="timing-detail" v-if="result.timing">
          <summary>⏱ Step-by-step latency</summary>
          <ul>
            <li v-if="result.timing.embed_s !== undefined">embed query: {{ result.timing.embed_s }}s</li>
            <li v-if="result.timing.search_s !== undefined">vector search: {{ result.timing.search_s }}s</li>
            <li v-if="result.timing.rerank_s !== undefined">rerank: {{ result.timing.rerank_s }}s</li>
            <li>retrieve total: {{ result.timing.retrieve_s }}s</li>
            <li>generate (LLM): {{ result.timing.generate_s }}s</li>
            <li><strong>total: {{ result.timing.total_s }}s</strong></li>
          </ul>
        </details>

        <div class="feedback" v-if="result.db_id != null">
          <template v-if="feedbackState === null">
            <button @click="like">👍</button>
            <button @click="feedbackState = 'dislike_pending'">👎</button>
          </template>
          <template v-else-if="feedbackState === 'dislike_pending'">
            <p>Sorry about that — what's wrong with this answer?</p>
            <textarea v-model="dislikeReason"
                      placeholder="e.g. wrong document, wrong part number, hallucinated, too slow…"></textarea>
            <button @click="submitDislike">Submit feedback</button>
          </template>
          <template v-else-if="feedbackState === 'like'">
            <p class="hint">👍 Thanks for the feedback!</p>
          </template>
          <template v-else-if="feedbackState === 'dislike_done'">
            <p class="hint">👎 Noted — thanks, this has been logged for review.</p>
          </template>
        </div>

        <details class="context-detail" v-if="result.hits && result.hits.length">
          <summary>🔍 Retrieved context (reasoning) — {{ result.hits.length }} chunk(s)</summary>
          <div class="chunk" v-for="(h, i) in result.hits" :key="h.id || i">
            <p class="chunk-meta">
              <strong>[{{ i + 1 }}] {{ h.source }}</strong> — {{ h.section }} · score {{ h.score }} ·
              <em>{{ h.sensitivity }}</em>
            </p>
            <pre>{{ dedupeSegments(h.text) }}</pre>
          </div>
        </details>
        <p v-else-if="result.intent === 'document'" class="hint">
          No chunks passed the relevance threshold — nothing was sent to the LLM.
        </p>
      </template>
    </div>
  </div>
</template>

<style scoped>
/* ChatGPT/Claude-style rendered answer */
.answer-md {
  line-height: 1.65;
  font-size: 15px;
  color: #e6e9f2;
}
.answer-md.typing::after {
  content: '▍';
  color: #6366f1;
  animation: blink 1s step-end infinite;
}
@keyframes blink { 50% { opacity: 0; } }
.answer-md :deep(p) { margin: 8px 0; }
.answer-md :deep(h1), .answer-md :deep(h2), .answer-md :deep(h3), .answer-md :deep(h4) {
  margin: 14px 0 6px; font-size: 15px; font-weight: 600; color: #fff;
}
.answer-md :deep(ol), .answer-md :deep(ul) { margin: 8px 0; padding-left: 24px; }
.answer-md :deep(li) { margin: 5px 0; }
.answer-md :deep(strong) { color: #a5b4fc; font-weight: 600; }
.answer-md :deep(code) {
  background: #1c2030; border: 1px solid #262b3a; border-radius: 4px;
  padding: 1px 5px; font-size: 13px; color: #93c5fd;
}
.answer-md :deep(pre) {
  background: #12141d; border: 1px solid #262b3a; border-radius: 8px;
  padding: 12px 14px; overflow-x: auto; margin: 10px 0;
}
.answer-md :deep(pre code) { background: none; border: none; padding: 0; color: #c9d4f0; }
.answer-md :deep(table) { border-collapse: collapse; margin: 10px 0; font-size: 13px; }
.answer-md :deep(th), .answer-md :deep(td) { border: 1px solid #262b3a; padding: 5px 10px; }
.answer-md :deep(th) { background: #1c2030; }
.answer-md :deep(blockquote) {
  border-left: 3px solid #6366f1; margin: 8px 0; padding: 2px 12px; color: #b6bdcf;
}
.answer-md :deep(hr) { border: none; border-top: 1px solid #262b3a; margin: 12px 0; }
</style>
