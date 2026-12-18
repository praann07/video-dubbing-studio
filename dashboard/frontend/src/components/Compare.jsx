import React, { useState, useEffect } from 'react'
import { API } from '../App.jsx'

export default function Compare({ run }) {
  const [segState, setSegState] = useState(null)
  const [edits, setEdits] = useState({})
  const [savingIdx, setSavingIdx] = useState(null)
  const [statusMsg, setStatusMsg] = useState('')
  const [mediaVersion, setMediaVersion] = useState(Date.now())

  useEffect(() => {
    if (!run?.video_id) return
    setSegState(null)
    setEdits({})
    setStatusMsg('')
    fetch(`${API}/api/runs/${encodeURIComponent(run.video_id)}/segments`)
      .then(r => (r.ok ? r.json() : null))
      .then(data => {
        if (data?.segments) {
          setSegState(data)
          const map = {}
          data.segments.forEach(s => {
            map[s.index] = { dub: s.translated_text_dub || '', sub: s.translated_text_sub || '' }
          })
          setEdits(map)
        }
      })
      .catch(() => {})
  }, [run?.video_id])

  if (!run) return <div style={{ padding: 24, color: '#94a3b8' }}>Select or complete a run to A/B compare & edit segments.</div>

  const saveSegment = async (idx) => {
    const entry = edits[idx]
    if (!entry) return
    setSavingIdx(idx)
    setStatusMsg(`Re-synthesizing segment #${idx} and re-muxing video…`)
    try {
      const res = await fetch(`${API}/api/runs/${encodeURIComponent(run.video_id)}/segments/${idx}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ translated_text_dub: entry.dub, translated_text_sub: entry.sub }),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data.detail || 'Update failed')
      setMediaVersion(Date.now())
      setStatusMsg(`Segment #${idx} updated and video re-rendered.`)
    } catch (err) {
      setStatusMsg(`Error: ${err.message}`)
    } finally {
      setSavingIdx(null)
    }
  }

  return (
    <div style={{ maxWidth: 1100, margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
        <h2 style={{ color: '#38bdf8', margin: 0 }}>Compare & Segment Editor — {run.video_id}</h2>
        <a
          href={`${API}/api/media/${encodeURIComponent(run.video_id)}/output`}
          download
          style={{ padding: '7px 14px', borderRadius: 6, background: '#38bdf8', color: '#0b1120', fontWeight: 700, textDecoration: 'none', fontSize: 13 }}
        >
          Download MP4
        </a>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 18, marginBottom: 20 }}>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', fontWeight: 600, textTransform: 'uppercase', marginBottom: 8 }}>Original Audio</div>
          <audio controls style={{ width: '100%' }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/original`} type="audio/wav" />
          </audio>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 12, color: '#38bdf8', fontWeight: 600, textTransform: 'uppercase', marginBottom: 8 }}>Dubbed Audio</div>
          <audio key={mediaVersion} controls style={{ width: '100%' }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/dubbed?v=${mediaVersion}`} type="audio/wav" />
          </audio>
        </div>
      </div>

      {run.output && (
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16, marginBottom: 20 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', fontWeight: 600, textTransform: 'uppercase', marginBottom: 10 }}>Rendered Video</div>
          <video key={mediaVersion} controls width="100%" style={{ background: '#000', borderRadius: 6, maxHeight: 440 }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/output?v=${mediaVersion}`} type="video/mp4" />
          </video>
        </div>
      )}

      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
          <h3 style={{ color: '#38bdf8', margin: 0, fontSize: 15 }}>Interactive Segment Editor</h3>
          {statusMsg && <span style={{ fontSize: 12, color: '#4ade80' }}>{statusMsg}</span>}
        </div>
        {!segState && (
          <div style={{ color: '#64748b', fontSize: 13 }}>
            No cached studio segments for this run yet (run a video once to enable per-segment editing).
          </div>
        )}
        {segState && segState.segments.map(seg => {
          const val = edits[seg.index] || { dub: '', sub: '' }
          return (
            <div key={seg.index} style={{ borderTop: '1px solid #1e293b', padding: '12px 0', display: 'grid', gridTemplateColumns: '110px 1fr 130px', gap: 12, alignItems: 'center' }}>
              <div style={{ fontSize: 11, color: '#94a3b8', fontFamily: 'ui-monospace, monospace' }}>
                #{seg.index}<br />
                {seg.start.toFixed(1)}s–{seg.end.toFixed(1)}s<br />
                {seg.speaker !== null && seg.speaker !== undefined ? `Spk ${seg.speaker + 1}` : ''}
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ fontSize: 12, color: '#94a3b8' }}>Src: {seg.source_text}</div>
                <input
                  value={val.dub}
                  onChange={e => setEdits(prev => ({ ...prev, [seg.index]: { ...prev[seg.index], dub: e.target.value, sub: e.target.value } }))}
                  style={{ padding: '7px 10px', borderRadius: 6, border: '1px solid #334155', background: '#0b1120', color: '#e2e8f0', fontSize: 13 }}
                />
              </div>
              <button
                onClick={() => saveSegment(seg.index)}
                disabled={savingIdx !== null}
                style={{
                  padding: '8px 10px', borderRadius: 6, border: 'none',
                  background: savingIdx === seg.index ? '#475569' : '#38bdf8',
                  color: '#0b1120', fontWeight: 700, fontSize: 12, cursor: savingIdx !== null ? 'not-allowed' : 'pointer',
                }}
              >
                {savingIdx === seg.index ? 'Rendering…' : 'Re-synth'}
              </button>
            </div>
          )
        })}
      </div>
    </div>
  )
}
