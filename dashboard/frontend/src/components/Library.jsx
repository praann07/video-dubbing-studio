import React, { useState, useEffect } from 'react'

const API = 'http://127.0.0.1:8765'

export default function Library({ onSelect }) {
  const [runs, setRuns] = useState([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch(`${API}/api/runs`)
      .then(r => r.json())
      .then(data => { setRuns(data); setLoading(false) })
      .catch(() => setLoading(false))
  }, [])

  if (loading) return <div style={{ padding: 24, color: '#94a3b8' }}>Loading runs…</div>

  return (
    <div style={{ padding: 24, maxWidth: 1000, margin: '0 auto', color: '#e2e8f0', fontFamily: 'system-ui, sans-serif' }}>
      <h2 style={{ color: '#38bdf8', marginBottom: 16 }}>Run Library</h2>
      {runs.length === 0 && <div style={{ color: '#94a3b8' }}>No runs yet.</div>}
      <table style={{ width: '100%', borderCollapse: 'collapse', background: '#0f172a', border: '1px solid #1e293b', borderRadius: 8, overflow: 'hidden' }}>
        <thead>
          <tr style={{ background: '#1e293b' }}>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Video ID</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Mode</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Langs</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Segments</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Speakers</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Total</th>
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Action</th>
          </tr>
        </thead>
        <tbody>
          {runs.map(r => (
            <tr key={r.video_id} onClick={() => onSelect(r)} style={{ cursor: 'pointer', borderBottom: '1px solid #1e293b', ':hover': { background: '#1e293b' } }}>
              <td style={{ padding: 10, fontFamily: 'ui-monospace, monospace', fontSize: 13 }}>{r.video_id}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.mode}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.langs?.sub}/{r.langs?.dub}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.n_segments}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.n_speakers}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.total_s}s</td>
              <td style={{ padding: 10, fontSize: 12, color: '#38bdf8' }}>View report</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
