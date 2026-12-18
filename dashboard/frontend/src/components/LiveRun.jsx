import React, { useState, useEffect, useRef } from 'react'

const API = 'http://127.0.0.1:8765'

const STAGE_LABELS = {
  download: 'Download',
  transcribe: 'Transcribe',
  diarize: 'Diarize',
  translate: 'Translate',
  synthesize: 'Synthesize',
  assemble: 'Assemble',
  subtitles: 'Subtitles',
  render: 'Render',
}

export default function LiveRun({ onRunComplete }) {
  const [videoId, setVideoId] = useState('')
  const [events, setEvents] = useState([])
  const [status, setStatus] = useState('idle') // idle | running | done | error
  const [progress, setProgress] = useState(0)
  const [run, setRun] = useState(null)
  const [error, setError] = useState(null)
  const esRef = useRef(null)

  useEffect(() => {
    return () => { if (esRef.current) esRef.current.close() }
  }, [])

  const startStream = () => {
    if (!videoId.trim()) return
    if (esRef.current) esRef.current.close()
    setEvents([])
    setStatus('running')
    setProgress(0)
    setRun(null)
    setError(null)
    const es = new EventSource(`${API}/api/runs/${encodeURIComponent(videoId.trim())}/events`)
    esRef.current = es
    es.onopen = () => setStatus('running')
    es.onmessage = (e) => {
      try {
        const ev = JSON.parse(e.data)
        setEvents(prev => [...prev, ev])
        if (ev.type === 'error') setStatus('error')
        if (ev.progress_pct !== undefined) setProgress(ev.progress_pct)
        if (ev.stage === 'render' && ev.type === 'done') {
          setStatus('done')
          es.close()
          fetch(`${API}/api/runs/${encodeURIComponent(videoId.trim())}`)
            .then(r => r.json())
            .then(data => {
              setRun(data)
              if (onRunComplete) onRunComplete(data)
            })
        }
      } catch {}
    }
    es.onerror = () => {
      setError('Event stream disconnected')
      setStatus('error')
      es.close()
    }
  }

  const stopStream = () => {
    if (esRef.current) { esRef.current.close(); esRef.current = null }
    setStatus('idle')
  }

  const latest = events[events.length - 1]
  const latestDetail = latest ? (latest.detail || '') : ''

  return (
    <div style={{ padding: 24, maxWidth: 1000, margin: '0 auto', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif' }}>
      <h2 style={{ color: '#38bdf8', marginBottom: 16 }}>Live Run</h2>

      <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginBottom: 24, flexWrap: 'wrap' }}>
        <input
          id="video-id"
          placeholder="YouTube video ID"
          value={videoId}
          onChange={e => setVideoId(e.target.value)}
          style={{ padding: '8px 12px', borderRadius: 6, border: '1px solid #334155', background: '#0f172a', color: '#e2e8f0', flex: 1, minWidth: 200 }}
        />
        <button
          onClick={startStream}
          disabled={status === 'running' || !videoId.trim()}
          style={{ padding: '8px 16px', borderRadius: 6, border: 'none', background: status === 'running' ? '#64748b' : '#38bdf8', color: '#0f172a', fontWeight: 600, cursor: status === 'running' ? 'not-allowed' : 'pointer' }}
        >
          {status === 'running' ? 'Running…' : 'Start'}
        </button>
        <button
          onClick={stopStream}
          disabled={status !== 'running'}
          style={{ padding: '8px 16px', borderRadius: 6, border: 'none', background: '#ef4444', color: '#fff', fontWeight: 600, cursor: status !== 'running' ? 'not-allowed' : 'pointer' }}
        >
          Stop
        </button>
      </div>

      {error && <div style={{ color: '#ef4444', marginBottom: 12 }}>{error}</div>}

      <div style={{ marginBottom: 16 }}>
        <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, color: '#94a3b8' }}>
          Status: <b style={{ color: status === 'done' ? '#22c55e' : status === 'error' ? '#ef4444' : '#38bdf8' }}>{status}</b>
          {progress > 0 && <span> · {progress}%</span>}
        </label>
        <div style={{ height: 6, background: '#1e293b', borderRadius: 3, marginTop: 6, overflow: 'hidden' }}>
          <div style={{ height: '100%', background: status === 'done' ? '#22c55e' : status === 'error' ? '#ef4444' : '#38bdf8', width: status === 'idle' ? 0 : progress, transition: 'width 0.3s' }} />
        </div>
      </div>

      <div style={{ marginBottom: 16, fontSize: 13, color: '#94a3b8', marginTop: 8 }}>{latest ? `${STAGE_LABELS[latest.stage] || latest.stage}: ${latestDetail}` : 'Enter a video ID to watch a run.'}</div>

      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12, maxHeight: 420, overflowY: 'auto', fontFamily: 'ui-monospace, SFMono-Regular, monospace', fontSize: 12 }}>
        {events.map((ev, i) => {
          const ts = new Date(ev.ts * 1000).toLocaleTimeString()
          const label = STAGE_LABELS[ev.stage] || ev.stage
          let color = '#94a3b8'
          if (ev.type === 'done') color = '#22c55e'
          else if (ev.type === 'error') color = '#ef4444'
          else if (ev.type === 'start') color = '#38bdf8'
          return (
            <div key={i} style={{ marginBottom: 6, paddingBottom: 6, borderBottom: '1px solid #1e293b' }}>
              <span style={{ color: '#64748b' }}>{ts}</span>&nbsp;
              <span style={{ color, fontWeight: 600 }}>{label}</span>{ev.type === 'progress' ? ` — ${ev.progress_pct}%` : ''}
              {ev.detail && <span style={{ color: '#cbd5e1', marginLeft: 8 }}>{ev.detail}</span>}
            </div>
          )
        })}
        {events.length === 0 && <div style={{ color: '#64748b', fontStyle: 'italic' }}>No events yet.</div>}
      </div>

      {run && (
        <div style={{ marginTop: 24, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <h3 style={{ color: '#38bdf8', marginTop: 0 }}>Run complete</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))', gap: 12, fontSize: 13, color: '#cbd5e1', marginBottom: 16 }}>
            <div><b>Mode</b><br/>{run.mode}</div>
            <div><b>Segments</b><br/>{run.n_segments}</div>
            <div><b>Speakers</b><br/>{run.n_speakers}</div>
            <div><b>Total</b><br/>{run.total_s}s</div>
            <div><b>Output</b><br/>{run.output ? run.output.split('/').pop() : '—'}</div>
          </div>
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap', alignItems: 'center' }}>
            {run.output && (
              <div style={{ flex: 1, minWidth: 260 }}>
                <label style={{ display: 'block', fontSize: 12, color: '#94a3b8', marginBottom: 6 }}>Dubbed video</label>
                <video controls width="100%" style={{ background: '#000', borderRadius: 6 }}>
                  <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/output`} type="video/mp4" />
                </video>
              </div>
            )}
            <div style={{ flex: 1, minWidth: 260, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <label style={{ fontSize: 12, color: '#94a3b8' }}>Original audio</label>
              <audio controls style={{ width: '100%' }}>
                <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/original`} type="audio/wav" />
              </audio>
              <label style={{ fontSize: 12, color: '#94a3b8' }}>Dubbed audio</label>
              <audio controls style={{ width: '100%' }}>
                <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/dubbed`} type="audio/wav" />
              </audio>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
