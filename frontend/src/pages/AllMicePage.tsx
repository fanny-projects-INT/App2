import { Fragment, useState } from 'react'
import { ScrollArea } from '../components/ScrollArea'
import type { MouseSummary, TimelineEvent } from '../types'
import { hasRecentSession, lanes, lastSessionLabel, mouseCategoryValue, mouseFilters, mouseNumber, type MouseFilter } from './HomePage'
import './recordings.css'

type MouseSortKey = 'mouse' | 'latest' | 'total' | (typeof lanes)[number]['name']

/** Mouse data's first tab: every mouse, in the same frame as All recordings. A click opens the mouse's overview. */
export function AllMicePage({ mice, timeline, selected, onOpen }: {
  mice: MouseSummary[]
  timeline: TimelineEvent[]
  selected: string
  onOpen: (mouse: string) => void
}) {
  const [filter, setFilter] = useState<MouseFilter>('All')
  const [sort, setSort] = useState<{ key: MouseSortKey; down: boolean }>({ key: 'latest', down: true })
  const [query, setQuery] = useState('')
  const needle = query.trim().toLowerCase()
  const value = (mouse: MouseSummary, lane: string) => mouseCategoryValue(mouse, timeline, lane)
  const totalOf = (mouse: MouseSummary) => lanes.reduce((total, lane) => total + value(mouse, lane.name), 0)
  const passes = (mouse: MouseSummary, label: MouseFilter) => mouseFilters.find((item) => item.label === label)!.test(mouse, timeline)
  const keyOf = (mouse: MouseSummary): number | string => sort.key === 'mouse' ? mouseNumber(mouse.mouse).padStart(6, '0')
    : sort.key === 'latest' ? (mouse.latest_session ?? '') : sort.key === 'total' ? totalOf(mouse) : value(mouse, sort.key)
  const shown = mice.filter((mouse) => passes(mouse, filter) && (!needle || mouse.mouse.toLowerCase().includes(needle))).slice().sort((a, b) => {
    const x = keyOf(a), y = keyOf(b)
    const order = typeof x === 'number' && typeof y === 'number' ? x - y : String(x).localeCompare(String(y))
    return sort.down ? -order : order
  })
  const header = (key: MouseSortKey, label: string, color?: string) => <th className={`${key === 'mouse' || key === 'latest' ? '' : 'num'} ${sort.key === key ? 'sorted' : ''}`}>
    <button type="button" onClick={() => setSort((current) => ({ key, down: current.key === key ? !current.down : key !== 'mouse' }))}>
      {color && <span className="mice-dot" style={{ background: color }} />}{label}<i>{sort.key === key ? (sort.down ? '↓' : '↑') : ''}</i>
    </button>
  </th>
  return <section className="page rec-page mice-page">
    <div className="rec-table-card mice-card">
      <div className="rec-toolbar">
        <label className="rec-search"><input type="search" placeholder="Search mouse" aria-label="Search mouse" value={query} onChange={(event) => setQuery(event.target.value)} /></label>
        <div className="rec-mouse-filter" aria-label="Filter mice">
          {mouseFilters.map(({ label }) => <button key={label} type="button" className={filter === label ? 'on' : ''} aria-pressed={filter === label} onClick={() => setFilter(label)}>
            {label} <small>{mice.filter((mouse) => passes(mouse, label)).length}</small>
          </button>)}
        </div>
        <span className="rec-count">{shown.length} of {mice.length}</span>
      </div>
      {!shown.length ? <div className="empty-state">{needle ? `No mouse matches “${query.trim()}”.` : 'No mouse matches this filter.'}</div>
        : <ScrollArea>
          <table className="rec-table mice-table">
            <thead><tr>
              {header('mouse', 'Mouse')}
              {header('latest', 'Last session')}
              {lanes.map((lane) => <Fragment key={lane.name}>{header(lane.name, lane.name, lane.color)}</Fragment>)}
              {header('total', 'Total')}
            </tr></thead>
            <tbody>{shown.map((mouse) => <tr key={mouse.mouse} className={mouse.mouse === selected ? 'selected' : ''} onClick={() => onOpen(mouse.mouse)}>
              <td><strong>{mouse.mouse}</strong>{hasRecentSession(mouse) && <span className="home-recent-session" title="Session within the last 7 days" />}</td>
              <td className="mice-latest" title={mouse.latest_session?.slice(0, 10) ?? ''}>{lastSessionLabel(mouse.latest_session) ?? '—'}</td>
              {lanes.map((lane) => { const count = value(mouse, lane.name); return <td key={lane.name} className={`num ${count ? '' : 'zero'}`}>{count || '·'}</td> })}
              <td className="num"><b>{totalOf(mouse)}</b></td>
            </tr>)}</tbody>
          </table>
        </ScrollArea>}
    </div>
  </section>
}
