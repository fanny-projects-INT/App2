import { useEffect, useRef, useState } from 'react'
import { api, type CacheStatus } from '../api'
import { AppIcon, type AppIconName } from './AppIcon'

export type PageId = 'home' | 'behavior' | 'openfield' | 'electrophysiology' | 'agent'

const pages: Array<{ id: PageId; label: string; icon: AppIconName }> = [
  { id: 'home', label: 'Home', icon: 'home' },
  { id: 'behavior', label: 'Mouse data', icon: 'behavior' },
  { id: 'electrophysiology', label: 'Recordings', icon: 'ephys' },
  { id: 'agent', label: 'Agent', icon: 'agent' },
]

export function Sidebar({ page, onNavigate, username, onLogout, onDataRefreshed, localDbUpdated }: { page: PageId; onNavigate: (page: PageId) => void; username: string; onLogout: () => void; onDataRefreshed: () => void; localDbUpdated?: string | null }) {
  return (
    <aside className="sidebar">
      <nav aria-label="Main navigation">
        {pages.map((item) => (
          <button
            key={item.id}
            className={page === item.id ? 'active' : ''}
            onClick={() => onNavigate(item.id)}
          >
            <span aria-hidden="true"><AppIcon name={item.icon} /></span>{item.label}
          </button>
        ))}
      </nav>
      {localDbUpdated !== undefined && <div className="sidebar-db" title="Local database last updated"><span>Local DB</span><span>{localDbUpdated
        ? new Date(`${localDbUpdated}T00:00:00`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
        : 'Unavailable'}</span></div>}
      <DataRefresh onRefreshed={onDataRefreshed} />
      <div className="sidebar-account"><span>{username}</span><button onClick={onLogout}>Sign out</button></div>
    </aside>
  )
}

const timeLabel = (value: string | null) => value
  ? new Date(value).toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  : '—'

function DataRefresh({ onRefreshed }: { onRefreshed: () => void }) {
  const [status, setStatus] = useState<CacheStatus | null>(null)
  const [waiting, setWaiting] = useState(false)
  const shownRefresh = useRef<string | null>(null)

  useEffect(() => {
    let active = true
    const poll = () => api.cacheStatus().then((next) => {
      if (!active) return
      setStatus(next)
      if (shownRefresh.current === null) shownRefresh.current = next.last_refresh
      else if (next.last_refresh && next.last_refresh !== shownRefresh.current && !next.refreshing) {
        shownRefresh.current = next.last_refresh
        setWaiting(false)
        onRefreshed()
      }
    }).catch(() => undefined)
    poll()
    const timer = window.setInterval(poll, waiting ? 5000 : 60000)
    return () => { active = false; window.clearInterval(timer) }
  }, [waiting, onRefreshed])

  if (!status?.enabled) return null
  const busy = waiting || status.refreshing
  const refresh = () => {
    setWaiting(true)
    api.cacheRefresh().then(setStatus).catch(() => setWaiting(false))
  }
  return (
    <div className="sidebar-data">
      <span title={`Updates automatically every ${status.interval_minutes} min`}>
        {busy ? 'Updating…' : `Data from ${timeLabel(status.last_refresh)}`}
      </span>
      <button onClick={refresh} disabled={busy}>Refresh</button>
    </div>
  )
}
