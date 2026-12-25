import React, { useState, useEffect } from 'react'
import LiveRun from './components/LiveRun.jsx'
import Compare from './components/Compare.jsx'
import Library from './components/Library.jsx'
import Report from './components/Report.jsx'

export const API = typeof window !== 'undefined' && window.location.port === '5173' ? 'http://127.0.0.1:8765' : ''

const TABS = ['Live Run', 'Compare & Edit', 'Library', 'Report']

const styles = {
  app: {
    minHeight: '100vh',
    background: 'linear-gradient(135deg, #0b1120 0%, #0f172a 50%, #0b1120 100%)',
    color: '#e2e8f0',
    fontFamily: 'system-ui, -apple-system, sans-serif',
  },
  nav: {
    display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap',
    padding: '0 24px', borderBottom: '1px solid #1e293b',
    background: 'rgba(15, 23, 42, 0.95)', backdropFilter: 'blur(12px)',
    position: 'sticky', top: 0, zIndex: 100,
  },
  navLeft: { display: 'flex', alignItems: 'center', gap: 8 },
  logo: {
    color: '#38bdf8', fontWeight: 800, fontSize: 17, marginRight: 20, padding: '16px 0',
    letterSpacing: '-0.3px',
  },
  tab: {
    padding: '16px 14px', cursor: 'pointer', fontSize: 13, fontWeight: 500,
    borderBottom: '2px solid transparent', color: '#94a3b8', transition: 'all 0.2s',
    background: 'none', border: 'none', fontFamily: 'inherit',
  },
  tabActive: { color: '#38bdf8', borderBottom: '2px solid #38bdf8' },
  badges: { display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap', padding: '8px 0' },
  badge: (ok) => ({
    fontSize: 11, padding: '4px 10px', borderRadius: 999, fontWeight: 600,
    background: ok ? 'rgba(34, 197, 94, 0.1)' : 'rgba(148, 163, 184, 0.08)',
    color: ok ? '#4ade80' : '#94a3b8', border: `1px solid ${ok ? 'rgba(74, 222, 128, 0.25)' : '#334155'}`,
  }),
  content: { padding: 24, maxWidth: 1200, margin: '0 auto' },
}

export default function App() {
  const [tab, setTab] = useState('Live Run')
  const [selectedRun, setSelectedRun] = useState(null)
  const [sys, setSys] = useState(null)

  useEffect(() => {
    fetch(`${API}/api/system`).then(r => r.json()).then(setSys).catch(() => {})
  }, [])

  const handleSelectRun = (run) => {
    setSelectedRun(run)
    setTab('Report')
  }

  const handleOpenCompare = (run) => {
    setSelectedRun(run)
    setTab('Compare & Edit')
  }

  return (
    <div style={styles.app}>
      <nav style={styles.nav}>
        <div style={styles.navLeft}>
          <span style={styles.logo}>⚡ Dubbing Studio</span>
          {TABS.map(t => (
            <button
              key={t}
              style={{ ...styles.tab, ...(tab === t ? styles.tabActive : {}) }}
              onClick={() => setTab(t)}
            >
              {t}
            </button>
          ))}
        </div>
        {sys && (
          <div style={styles.badges}>
            <span style={styles.badge(sys.gpu?.usable)} title={sys.gpu?.detail}>
              GPU: {sys.gpu?.usable ? 'CUDA Ready' : 'CPU Fallback'}
            </span>
            <span style={styles.badge(sys.llm?.backend && sys.llm.backend !== 'google-fallback')}>
              LLM: {sys.llm?.backend}
            </span>
            <span style={styles.badge(sys.lipsync?.available)} title={sys.lipsync?.detail}>
              Lip-Sync: {sys.lipsync?.available ? sys.lipsync.engine : 'Not Setup'}
            </span>
          </div>
        )}
      </nav>
      <div style={styles.content}>
        {tab === 'Live Run' && <LiveRun onRunComplete={handleOpenCompare} />}
        {tab === 'Compare & Edit' && <Compare run={selectedRun} />}
        {tab === 'Library' && <Library onSelect={handleSelectRun} onCompare={handleOpenCompare} />}
        {tab === 'Report' && <Report run={selectedRun} onCompare={handleOpenCompare} />}
      </div>
    </div>
  )
}
