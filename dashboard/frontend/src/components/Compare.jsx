import React from 'react'

const API = 'http://127.0.0.1:8765'

export default function Compare({ run }) {
  if (!run) return <div style={{ padding: 24, color: '#94a3b8' }}>Select a run to compare.</div>

  return (
    <div style={{ padding: 24, maxWidth: 1100, margin: '0 auto', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif' }}>
      <h2 style={{ color: '#38bdf8', marginBottom: 16 }}>Compare — {run.video_id}</h2>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 24 }}>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', fontWeight: 600, textTransform: 'uppercase' }}>Original</div>
          <audio controls style={{ width: '100%' }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/original`} type="audio/wav" />
          </audio>
          <label style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>Source audio track</label>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16, display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ fontSize: 12, color: '#38bdf8', fontWeight: 600, textTransform: 'uppercase' }}>Dubbed</div>
          <audio controls style={{ width: '100%' }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/dubbed`} type="audio/wav" />
          </audio>
          <label style={{ fontSize: 11, color: '#64748b', marginTop: 4 }}>Synthesized dub track</label>
        </div>
      </div>
      {run.output && (
        <div style={{ marginTop: 24, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <div style={{ fontSize: 12, color: '#94a3b8', fontWeight: 600, textTransform: 'uppercase', marginBottom: 10 }}>Rendered video</div>
          <video controls width="100%" style={{ background: '#000', borderRadius: 6 }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/output`} type="video/mp4" />
          </video>
        </div>
      )}
    </div>
  )
}
