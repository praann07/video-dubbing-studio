import React, { useState, useEffect } from 'react'
import { API } from '../App.jsx'

export default function Library({ onSelect, onCompare }) {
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
    <div style={{ maxWidth: 1050, margin: '0 auto' }}>
      <h2 style={{ color: '#38bdf8', marginTop: 0, marginBottom: 16 }}>Run Library</h2>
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
            <th style={{ padding: 10, textAlign: 'left', color: '#94a3b8', fontSize: 12 }}>Actions</th>
          </tr>
        </thead>
        <tbody>
          {runs.map(r => (
            <tr key={r.video_id} style={{ borderBottom: '1px solid #1e293b' }}>
              <td style={{ padding: 10, fontFamily: 'ui-monospace, monospace', fontSize: 13 }}>{r.video_id}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.mode}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.langs?.sub}/{r.langs?.dub}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.n_segments}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.n_speakers}</td>
              <td style={{ padding: 10, fontSize: 13 }}>{r.total_s}s</td>
              <td style={{ padding: 10, fontSize: 12, display: 'flex', gap: 12 }}>
                <button onClick={() => onSelect(r)} style={{ background: 'none', border: 'none', color: '#38bdf8', cursor: 'pointer', padding: 0 }}>Report</button>
                {onCompare && (
                  <button onClick={() => onCompare(r)} style={{ background: 'none', border: 'none', color: '#4ade80', cursor: 'pointer', padding: 0 }}>Compare & Edit</button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
