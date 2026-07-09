const BASE = '/api'

async function request(path, options = {}) {
  const res = await fetch(BASE + path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`${res.status}: ${text}`)
  }
  return res.json()
}

export const api = {
  meta: () => request('/meta'),
  documents: () => request('/documents'),
  ask: (question, category) =>
    request('/ask', { method: 'POST', body: JSON.stringify({ question, category }) }),
  // SSE streaming ask: onToken(text) fires per LLM token, onMeta(obj) once retrieval is
  // done (sources known). Resolves with the same full result object as api.ask().
  askStream: async (question, category, { onToken, onMeta } = {}) => {
    const res = await fetch(BASE + '/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, category }),
    })
    if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`)
    const reader = res.body.getReader()
    const dec = new TextDecoder()
    let buf = ''
    let final = null
    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buf += dec.decode(value, { stream: true })
      let idx
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const frame = buf.slice(0, idx)
        buf = buf.slice(idx + 2)
        let ev = 'message'
        let data = ''
        for (const line of frame.split('\n')) {
          if (line.startsWith('event: ')) ev = line.slice(7).trim()
          else if (line.startsWith('data: ')) data += line.slice(6)
        }
        if (!data) continue
        const obj = JSON.parse(data)
        if (ev === 'token') onToken?.(obj.t)
        else if (ev === 'meta') onMeta?.(obj)
        else if (ev === 'done') final = obj
        else if (ev === 'error') throw new Error(obj.detail || 'stream error')
      }
    }
    if (!final) throw new Error('stream ended without a result')
    return final
  },
  feedback: (query_id, vote, comment) =>
    request('/feedback', { method: 'POST', body: JSON.stringify({ query_id, vote, comment }) }),
  history: (limit = 100) => request(`/history?limit=${limit}`),
  stats: () => request('/stats'),
  uploadDocument: async (file, meta) => {
    const form = new FormData()
    form.append('file', file)
    Object.entries(meta).forEach(([k, v]) => form.append(k, v))
    const res = await fetch(BASE + '/documents/upload', { method: 'POST', body: form })
    if (!res.ok) throw new Error(await res.text())
    return res.json()
  },
}
