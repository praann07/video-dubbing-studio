import React, { useState, useEffect, useRef } from 'react'
import { API } from '../App.jsx'

const STAGE_ORDER = ['queued', 'download', 'stems', 'transcribe', 'diarize', 'translate', 'synthesize', 'critic', 'assemble', 'subtitles', 'render']

const STAGE_LABELS = {
  queued: 'Queued',
  download: 'Download',
  stems: 'Stem Split',
  transcribe: 'Transcribe',
  diarize: 'Diarize',
  translate: 'Translate',
  synthesize: 'Synthesize',
  critic: 'Isochrony Critic',
  assemble: 'Ducked Mix',
  subtitles: 'Subtitles',
  render: 'Render',
}

const LANGS = [
  ['en', 'English'], ['es', 'Spanish'], ['fr', 'French'], ['de', 'German'],
  ['hi', 'Hindi'], ['ja', 'Japanese'], ['ko', 'Korean'], ['vi', 'Vietnamese'],
  ['zh', 'Chinese'], ['pt', 'Portuguese'], ['it', 'Italian'], ['ar', 'Arabic'], ['ru', 'Russian'],
]

export default function LiveRun({ onRunComplete }) {
  const [url, setUrl] = useState('')
  const [lang, setLang] = useState('en')
  const [mode, setMode] = useState('both')
  const [quality, setQuality] = useState('studio')
  const [ttsEngine, setTtsEngine] = useState('edge')
  const [llmBackend, setLlmBackend] = useState('auto')
  const [gender, setGender] = useState('female')
  const [preserveBg, setPreserveBg] = useState(true)
  const [lipSync, setLipSync] = useState(false)

  const [videoId, setVideoId] = useState('')
  const [events, setEvents] = useState([])
  const [status, setStatus] = useState('idle')
  const [progress, setProgress] = useState(0)
  const [run, setRun] = useState(null)
  const [error, setError] = useState(null)
  const esRef = useRef(null)

  useEffect(() => () => { if (esRef.current) esRef.current.close() }, [])

  const attachStream = (vid) => {
    if (!vid.trim()) return
    if (esRef.current) esRef.current.close()
    setEvents([])
    setStatus('running')
    setProgress(5)
    setRun(null)
    setError(null)
    const clean = vid.trim()
    const es = new EventSource(`${API}/api/runs/${encodeURIComponent(clean)}/events`)
    esRef.current = es
    es.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data)
        if (ev.type === 'stream_done') { es.close(); return }
        setEvents(prev => [...prev, ev])
        if (ev.type === 'error' && ev.recoverable === false) {
          setError(ev.detail || 'Pipeline failed')
          setStatus('error')
          es.close()
        }
        if (ev.progress_pct !== undefined) {
          setProgress(ev.progress_pct)
        } else if (ev.stage && STAGE_ORDER.includes(ev.stage)) {
          const pct = Math.round(((STAGE_ORDER.indexOf(ev.stage) + 1) / STAGE_ORDER.length) * 100)
          setProgress(prev => Math.max(prev, pct))
        }
        if (ev.stage === 'render' && ev.type === 'done') {
          setStatus('done')
          setProgress(100)
          es.close()
          fetch(`${API}/api/runs/${encodeURIComponent(clean)}`)
            .then(r => r.json())
            .then(data => {
              setRun(data)
              if (onRunComplete) onRunComplete(data)
            })
            .catch(() => {})
        }
      } catch {}
    }
    es.onerror = () => {
      setError('Event stream closed')
      setStatus(s => (s === 'done' ? 'done' : 'error'))
      es.close()
    }
  }

  const launchJob = async (e) => {
    e.preventDefault()
    if (!url.trim()) return
    setError(null)
    setStatus('running')
    try {
      const res = await fetch(`${API}/api/runs`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: url.trim(),
          lang,
          mode,
          quality,
          tts_engine: ttsEngine,
          llm_backend: llmBackend,
          gender,
          preserve_bg: preserveBg,
          lip_sync: lipSync,
        }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Failed to start job')
      setVideoId(data.video_id)
      attachStream(data.video_id)
    } catch (err) {
      setError(err.message)
      setStatus('error')
    }
  }

  const criticEvents = events.filter(ev => ev.stage === 'critic')
  const latest = events[events.length - 1]
  const inputStyle = { padding: '8px 10px', borderRadius: 6, border: '1px solid #334155', background: '#0b1120', color: '#e2e8f0', fontSize: 13 }

  return (
    <div style={{ maxWidth: 1050, margin: '0 auto' }}>
      <h2 style={{ color: '#38bdf8', marginTop: 0, marginBottom: 16 }}>Studio Launcher & Live Pipeline</h2>

      <form onSubmit={launchJob} style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 10, padding: 18, marginBottom: 20 }}>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 12 }}>
          <input
            placeholder="Paste YouTube URL (https://youtube.com/watch?v=...)"
            value={url}
            onChange={e => setUrl(e.target.value)}
            style={{ ...inputStyle, flex: 1, minWidth: 280 }}
          />
          <button
            type="submit"
            disabled={status === 'running' || !url.trim()}
            style={{
              padding: '9px 20px', borderRadius: 6, border: 'none',
              background: status === 'running' ? '#475569' : '#38bdf8',
              color: '#0b1120', fontWeight: 700, cursor: status === 'running' ? 'not-allowed' : 'pointer',
            }}
          >
            {status === 'running' ? 'Dubbing…' : 'Launch Dub'}
          </button>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(145px, 1fr))', gap: 10, fontSize: 12 }}>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            Target Language
            <select value={lang} onChange={e => setLang(e.target.value)} style={inputStyle}>
              {LANGS.map(([code, name]) => <option key={code} value={code}>{name} ({code})</option>)}
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            Mode
            <select value={mode} onChange={e => setMode(e.target.value)} style={inputStyle}>
              <option value="both">Dub + Subtitles</option>
              <option value="dub">Dub Only</option>
              <option value="sub">Subtitles Only</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            Preset
            <select value={quality} onChange={e => setQuality(e.target.value)} style={inputStyle}>
              <option value="studio">Studio (Stems + Critic)</option>
              <option value="fast">Fast</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            LLM Critic
            <select value={llmBackend} onChange={e => setLlmBackend(e.target.value)} style={inputStyle}>
              <option value="auto">Auto (Gemini/Grok/Groq/Ollama)</option>
              <option value="xai">xAI Grok</option>
              <option value="gemini">Gemini</option>
              <option value="groq">Groq</option>
              <option value="ollama">Ollama (Local)</option>
              <option value="none">Google Fallback</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            TTS Engine
            <select value={ttsEngine} onChange={e => setTtsEngine(e.target.value)} style={inputStyle}>
              <option value="edge">Edge Neural TTS</option>
              <option value="qwen">Qwen3-TTS Clone</option>
            </select>
          </label>
          <label style={{ display: 'flex', flexDirection: 'column', gap: 4, color: '#94a3b8' }}>
            Default Gender
            <select value={gender} onChange={e => setGender(e.target.value)} style={inputStyle}>
              <option value="female">Female</option>
              <option value="male">Male</option>
            </select>
          </label>
        </div>

        <div style={{ display: 'flex', gap: 18, marginTop: 12, fontSize: 13, color: '#cbd5e1', flexWrap: 'wrap', alignItems: 'center' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
            <input type="checkbox" checked={preserveBg} onChange={e => setPreserveBg(e.target.checked)} />
            Ducked Background Music
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
            <input type="checkbox" checked={lipSync} onChange={e => setLipSync(e.target.checked)} />
            Lip-Sync Pass (if installed)
          </label>
          <div style={{ marginLeft: 'auto', display: 'flex', gap: 6, alignItems: 'center' }}>
            <input
              placeholder="Or watch existing ID…"
              value={videoId}
              onChange={e => setVideoId(e.target.value)}
              style={{ ...inputStyle, width: 170, fontSize: 12 }}
            />
            <button type="button" onClick={() => attachStream(videoId)} style={{ ...inputStyle, cursor: 'pointer', color: '#38bdf8' }}>
              Tail
            </button>
          </div>
        </div>
      </form>

      {error && <div style={{ color: '#f87171', marginBottom: 12, padding: 10, background: 'rgba(239,68,68,0.1)', borderRadius: 6 }}>{error}</div>}

      <div style={{ marginBottom: 16 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, color: '#94a3b8' }}>
          <span>
            Status: <b style={{ color: status === 'done' ? '#4ade80' : status === 'error' ? '#f87171' : '#38bdf8' }}>{status}</b>
            {latest && <span style={{ marginLeft: 10 }}>{STAGE_LABELS[latest.stage] || latest.stage}: {latest.detail}</span>}
          </span>
          <span>{progress}%</span>
        </div>
        <div style={{ height: 6, background: '#1e293b', borderRadius: 3, marginTop: 6, overflow: 'hidden' }}>
          <div style={{ height: '100%', background: status === 'done' ? '#22c55e' : status === 'error' ? '#ef4444' : '#38bdf8', width: `${status === 'idle' ? 0 : progress}%`, transition: 'width 0.3s' }} />
        </div>
      </div>

      {criticEvents.length > 0 && (
        <div style={{ background: '#0f172a', border: '1px solid rgba(56,189,248,0.3)', borderRadius: 8, padding: 12, marginBottom: 16 }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: '#38bdf8', marginBottom: 6 }}>Isochrony Critic Activity</div>
          {criticEvents.map((ev, i) => (
            <div key={i} style={{ fontSize: 12, color: '#cbd5e1', marginBottom: 2 }}>
              • {ev.detail}
            </div>
          ))}
        </div>
      )}

      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12, maxHeight: 360, overflowY: 'auto', fontFamily: 'ui-monospace, monospace', fontSize: 12 }}>
        {events.map((ev, i) => {
          const ts = new Date((ev.ts || Date.now() / 1000) * 1000).toLocaleTimeString()
          const label = STAGE_LABELS[ev.stage] || ev.stage
          let color = '#94a3b8'
          if (ev.type === 'done') color = '#4ade80'
          else if (ev.type === 'error') color = '#f87171'
          else if (ev.type === 'start') color = '#38bdf8'
          return (
            <div key={i} style={{ marginBottom: 6, paddingBottom: 6, borderBottom: '1px solid #1e293b' }}>
              <span style={{ color: '#64748b' }}>{ts}</span>&nbsp;
              <span style={{ color, fontWeight: 600 }}>{label}</span>
              {ev.progress_pct !== undefined ? ` — ${ev.progress_pct}%` : ''}
              {ev.detail && <span style={{ color: '#cbd5e1', marginLeft: 8 }}>{ev.detail}</span>}
            </div>
          )
        })}
        {events.length === 0 && <div style={{ color: '#64748b', fontStyle: 'italic' }}>Paste a YouTube URL above and click Launch Dub to start.</div>}
      </div>

      {run && (
        <div style={{ marginTop: 20, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <h3 style={{ color: '#4ade80', marginTop: 0 }}>Run Complete ({run.total_s}s)</h3>
          <video controls width="100%" style={{ background: '#000', borderRadius: 6 }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/output`} type="video/mp4" />
          </video>
        </div>
      )}
    </div>
  )
}
