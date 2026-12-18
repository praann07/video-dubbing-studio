import React from 'react'

const API = 'http://127.0.0.1:8765'

export default function Report({ run }) {
  if (!run) return <div style={{ padding: 24, color: '#94a3b8' }}>Select a run from the library.</div>

  const stages = Object.entries(run.stages || {}).map(([name, s]) => ({ name, ...(typeof s === 'number' ? { s } : {}) }))

  return (
    <div style={{ padding: 24, maxWidth: 1000, margin: '0 auto', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
        <h2 style={{ color: '#38bdf8', margin: 0 }}>Run Report</h2>
        <span style={{ fontSize: 12, color: '#94a3b8' }}>{run.video_id}</span>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 12, marginBottom: 20 }}>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Mode</div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>{run.mode}</div>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Sub / Dub</div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>{run.langs?.sub} / {run.langs?.dub}</div>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Source</div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>{run.langs?.source || 'auto'}</div>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Segments</div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>{run.n_segments}</div>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Speakers</div>
          <div style={{ fontSize: 15, fontWeight: 600 }}>{run.n_speakers}</div>
        </div>
        <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 12 }}>
          <div style={{ fontSize: 12, color: '#94a3b8' }}>Total</div>
          <div style={{ fontSize: 15, fontWeight: 600, color: '#38bdf8' }}>{run.total_s}s</div>
        </div>
      </div>

      <div style={{ background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, overflow: 'hidden' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse' }}>
          <thead>
            <tr style={{ background: '#1e293b' }}>
              <th style={{ padding: 12, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Stage</th>
              <th style={{ padding: 12, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Seconds</th>
            </tr>
          </thead>
          <tbody>
            {stages.map(({ name, s }) => (
              <tr key={name} style={{ borderBottom: '1px solid #1e293b' }}>
                <td style={{ padding: 10, fontSize: 13 }}>{name}</td>
                <td style={{ padding: 10, fontSize: 13 }}>{typeof s === 'number' ? s.toFixed(2) : s}</td>
              </tr>
            ))}
            <tr style={{ fontWeight: 700, borderTop: '2px solid #334155' }}>
              <td style={{ padding: 10, color: '#38bdf8' }}>TOTAL</td>
              <td style={{ padding: 10, color: '#38bdf8' }}>{run.total_s.toFixed(2)}s</td>
            </tr>
          </tbody>
        </table>
      </div>

      {run.output && (
        <div style={{ marginTop: 20, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, padding: 16 }}>
          <h3 style={{ color: '#38bdf8', marginTop: 0, marginBottom: 12, fontSize: 15 }}>Output video</h3>
          <video controls width="100%" style={{ background: '#000', borderRadius: 6 }}>
            <source src={`${API}/api/media/${encodeURIComponent(run.video_id)}/output`} type="video/mp4" />
          </video>
          <div style={{ marginTop: 10, fontSize: 12, color: '#94a3b8' }}>{run.output}</div>
        </div>
      )}

      <details style={{ marginTop: 20, background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, overflow: 'hidden' }}>
        <summary style={{ padding: 12, color: '#94a3b8', fontSize: 12, cursor: 'pointer' }}>Raw JSON</summary>
        <pre style={{ padding: 12, fontSize: 11, overflow: 'auto', maxHeight: 300, color: '#cbd5e1' }}>{JSON.stringify(run, null, 2)}</pre>
      </details>
    </div>
  )
}
