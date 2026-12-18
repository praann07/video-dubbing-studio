import React, { useState, useEffect } from 'react'
import LiveRun from './components/LiveRun.jsx'
import Compare from './components/Compare.jsx'
import Library from './components/Library.jsx'
import Report from './components/Report.jsx'

const TABS = ['Live Run', 'Compare', 'Library', 'Report']

const styles = {
  app: { minHeight: '100vh', background: '#0f172a' },
  nav: {
    display: 'flex', alignItems: 'center', gap: 8,
    padding: '0 24px', borderBottom: '1px solid #1e293b',
    background: '#0f172a', position: 'sticky', top: 0, zIndex: 100,
  },
  logo: { color: '#38bdf8', fontWeight: 700, fontSize: 16, marginRight: 16, padding: '16px 0' },
  tab: {
    padding: '16px 12px', cursor: 'pointer', fontSize: 14, fontWeight: 500,
    borderBottom: '2px solid transparent', color: '#64748b', transition: 'all 0.15s',
    background: 'none', border: 'none',
  },
  tabActive: { color: '#38bdf8', borderBottom: '2px solid #38bdf8' },
  content: { padding: 24, maxWidth: 1200, margin: '0 auto' },
}

export default function App() {
  const [tab, setTab] = useState('Live Run')
  const [selectedRun, setSelectedRun] = useState(null)

  // When Library selects a run, switch to Report tab
  const handleSelectRun = (run) => {
    setSelectedRun(run)
    setTab('Report')
  }

  return (
    <div style={styles.app}>
      <nav style={styles.nav}>
        <span style={styles.logo}>⚡ YAD Dashboard</span>
        {TABS.map(t => (
          <button
            key={t}
            style={{ ...styles.tab, ...(tab === t ? styles.tabActive : {}) }}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </nav>
      <div style={styles.content}>
        {tab === 'Live Run' && <LiveRun onRunComplete={handleSelectRun} />}
        {tab === 'Compare' && <Compare run={selectedRun} />}
        {tab === 'Library' && <Library onSelect={handleSelectRun} />}
        {tab === 'Report' && <Report run={selectedRun} />}
      </div>
    </div>
  )
}
