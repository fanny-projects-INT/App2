import { Fragment, useState, type KeyboardEvent } from 'react'
import { ScrollArea } from '../components/ScrollArea'
import type { AlyxData, MouseSummary, TimelineEvent } from '../types'
import { ActivityTimeline, hasRecentSession, lanes, lastSessionLabel, mouseCategoryValue, mouseFilters, mouseNumber, type MouseFilter } from './HomePage'
import './recordings.css'

type MouseSortKey = 'mouse' | 'latest' | 'total' | (typeof lanes)[number]['name']

const SHORT: Record<string, string> = { '1st training': '1st', '2nd training': '2nd', Task: 'Task', Flexiflipping: 'Flexi', 'NP habituation': 'NP hab.', 'NP recording': 'NP rec.', Arena: 'Arena' }
const canonical = (mouse: string) => mouse.trim().toUpperCase().replace(/^([A-Z]+)0+(\d+)$/, '$1$2')

/** Mouse data's first tab, built like All recordings: every mouse on the left, the selected mouse's sheet on the right.
 *  A click selects a mouse; the arrow (or Enter) opens its sessions. */
export function AllMicePage({ mice, timeline, profiles, profilesStatus, selected, onSelect, onOpen }: {
  mice: MouseSummary[]
  timeline: TimelineEvent[]
  profiles: Record<string, AlyxData>
  profilesStatus: 'loading' | 'ready' | 'failed'
  selected: string
  onSelect: (mouse: string) => void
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
  const current = mice.find((mouse) => mouse.mouse === selected) ?? null
  const onKey = (event: KeyboardEvent) => {
    if (!shown.length) return
    const index = shown.findIndex((mouse) => mouse.mouse === selected)
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      const next = shown[Math.min(shown.length - 1, Math.max(0, index + (event.key === 'ArrowDown' ? 1 : -1)))]
      onSelect(next.mouse)
      requestAnimationFrame(() => document.querySelector('.mice-table tr.selected')?.scrollIntoView({ block: 'nearest' }))
    } else if (event.key === 'Enter' && index >= 0) onOpen(shown[index].mouse)
  }
  const header = (key: MouseSortKey, label: string, color?: string, title?: string) => <th title={title} className={`${key === 'mouse' || key === 'latest' ? '' : 'num'} ${sort.key === key ? 'sorted' : ''}`}>
    <button type="button" onClick={() => setSort((current) => ({ key, down: current.key === key ? !current.down : key !== 'mouse' }))}>
      {color && <span className="mice-dot" style={{ background: color }} />}{label}<i>{sort.key === key ? (sort.down ? '↓' : '↑') : ''}</i>
    </button>
  </th>
  return <section className="page rec-page mice-page">
    <div className="rec-layout mice-layout">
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
        : <ScrollArea onKeyDown={onKey}>
          <table className="rec-table mice-table">
            <thead><tr>
              {header('mouse', 'Mouse')}
              {header('latest', 'Last session')}
              {lanes.map((lane) => <Fragment key={lane.name}>{header(lane.name, SHORT[lane.name], lane.color, lane.name)}</Fragment>)}
              {header('total', 'Total')}
              <th className="rec-open-col" />
            </tr></thead>
            <tbody>{shown.map((mouse) => <tr key={mouse.mouse} className={mouse.mouse === selected ? 'selected' : ''} onClick={() => onSelect(mouse.mouse)} onDoubleClick={() => onOpen(mouse.mouse)}>
              <td><strong>{mouse.mouse}</strong>{hasRecentSession(mouse) && <span className="home-recent-session" title="Session within the last 7 days" />}</td>
              <td className="mice-latest" title={mouse.latest_session?.slice(0, 10) ?? ''}>{lastSessionLabel(mouse.latest_session) ?? '—'}</td>
              {lanes.map((lane) => { const count = value(mouse, lane.name); return <td key={lane.name} className={`num ${count ? '' : 'zero'}`}>{count || '·'}</td> })}
              <td className="num"><b>{totalOf(mouse)}</b></td>
              <td className="rec-open-col"><button type="button" className="rec-row-open" title={`Open ${mouse.mouse}'s sessions`} aria-label={`Open ${mouse.mouse}'s sessions`}
                onClick={(event) => { event.stopPropagation(); onOpen(mouse.mouse) }} onDoubleClick={(event) => event.stopPropagation()}><i aria-hidden="true">→</i></button></td>
            </tr>)}</tbody>
          </table>
        </ScrollArea>}
    </div>
    <MouseSheet mouse={current} timeline={timeline} profile={current ? profiles[current.mouse] : undefined} profilesStatus={profilesStatus} value={value} onOpen={onOpen} />
    </div>
  </section>
}

/** Right-hand sheet: who the mouse is, how many sessions of each kind, and its own timeline. */
function MouseSheet({ mouse, timeline, profile, profilesStatus, value, onOpen }: {
  mouse: MouseSummary | null
  timeline: TimelineEvent[]
  profile?: AlyxData
  profilesStatus: 'loading' | 'ready' | 'failed'
  value: (mouse: MouseSummary, lane: string) => number
  onOpen: (mouse: string) => void
}) {
  if (!mouse) return <aside className="mice-sheet"><div className="empty-state">Select a mouse.</div></aside>
  const field = (label: string) => profile?.available ? (profile.profile ?? []).find((item) => item.label.toUpperCase() === label)?.value ?? '—'
    : profilesStatus === 'loading' ? '…' : '—'
  const events = timeline.filter((event) => canonical(event.mouse) === canonical(mouse.mouse))
  const latest = mouse.latest_session?.slice(0, 10)
  return <aside className="mice-sheet">
    <header className="mice-sheet-head">
      <h2>{mouse.mouse}{hasRecentSession(mouse) && <span className="home-recent-session" title="Session within the last 7 days" />}</h2>
      <button type="button" className="mice-sheet-open" onClick={() => onOpen(mouse.mouse)}>Open sessions →</button>
    </header>
    <div className="mice-sheet-fields">
      <div><span>Sex</span><b>{field('SEX')}</b></div>
      <div><span>Birth date</span><b>{field('BIRTH DATE')}</b></div>
      <div><span>Last session</span><b>{latest ? new Date(`${latest}T00:00:00`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' }) : '—'}</b></div>
      <div><span>Responsible</span><b>{field('RESPONSIBLE USER')}</b></div>
    </div>
    <div className="mice-sheet-counts">
      {lanes.map((lane) => { const count = value(mouse, lane.name); return <div key={lane.name} className={count ? '' : 'zero'}>
        <i style={{ background: lane.color }} /><span>{lane.name}</span><b>{count}</b>
      </div> })}
    </div>
    <div className="mice-sheet-timeline">
      {events.length ? <ActivityTimeline key={mouse.mouse} events={events} source="Alyx" title="Timeline" fromFirstSession toLastSession daysOnly windowDays={28} />
        : <div className="empty-state">No session in the timeline.</div>}
    </div>
  </aside>
}

