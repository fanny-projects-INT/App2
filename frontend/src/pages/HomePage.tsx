import { useLayoutEffect, useRef, useState } from 'react'
import type { PageId } from '../components/Sidebar'
import { AppIcon } from '../components/AppIcon'
import type { HomeTotals, MouseSummary, TimelineEvent } from '../types'
import '../home-restyle.css'

const lanes = [
  { name: '1st training', color: '#e8c766', textColor: '#263548' },
  { name: '2nd training', color: '#e0993c', textColor: '#263548' },
  { name: 'Task', color: '#c46f5f' },
  { name: 'Flexiflipping', color: '#7657c4' },
  { name: 'NP habituation', color: '#94d4a9', textColor: '#263548' },
  { name: 'NP recording', color: '#2f7a4d' },
  { name: 'Arena', color: '#4a85a6' },
]

const mouseNumber = (mouse: string) => mouse.replace(/^VF/i, '')
const canonicalMouse = (mouse: string) => mouse.trim().toUpperCase().replace(/^([A-Z]+)0+(\d+)$/, '$1$2')

const mouseCategories = [
  { label: '1st training', color: '#e8c766', keys: ['Training 1', '1st training'] },
  { label: '2nd training', color: '#e0993c', keys: ['Training 2', '2nd training'] },
  { label: 'Task', color: '#c46f5f', keys: ['Task'] },
  { label: 'Flexiflipping', color: '#7657c4', keys: ['Flexifliping', 'Flexiflipping'] },
] as const

function categoryCount(mouse: MouseSummary, label: string, keys: readonly string[]) {
  return mouse.category_counts?.[label] ?? keys.reduce((total, key) => total + (mouse.protocol_counts[key] ?? 0), 0)
}

function recentCategoryCount(timeline: TimelineEvent[], mouse: string, kind: string) {
  const wanted = canonicalMouse(mouse)
  return timeline.filter((event) => canonicalMouse(event.mouse) === wanted && event.kind === kind).length
}

function mouseCategoryValue(mouse: MouseSummary, timeline: TimelineEvent[], label: string) {
  const category = mouseCategories.find((item) => item.label === label)
  if (category) return categoryCount(mouse, category.label, category.keys)
  if (label === 'NP habituation') return mouse.category_counts?.[label] ?? recentCategoryCount(timeline, mouse.mouse, label)
  if (label === 'NP recording') return mouse.category_counts?.[label] ?? Math.max(recentCategoryCount(timeline, mouse.mouse, label), mouse.ephys_sessions)
  return mouse.category_counts?.Arena ?? mouse.openfield_sessions
}

function hasRecentSession(mouse: MouseSummary) {
  if (!mouse.latest_session) return false
  const lastSession = new Date(`${mouse.latest_session.slice(0, 10)}T00:00:00`)
  if (Number.isNaN(lastSession.getTime())) return false
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const daysAgo = Math.floor((today.getTime() - lastSession.getTime()) / 86_400_000)
  return daysAgo >= 0 && daysAgo < 7
}

function lastSessionLabel(latest: string | null | undefined) {
  if (!latest) return null
  const day = new Date(`${latest.slice(0, 10)}T00:00:00`)
  if (Number.isNaN(day.getTime())) return null
  const today = new Date()
  today.setHours(0, 0, 0, 0)
  const days = Math.round((today.getTime() - day.getTime()) / 86_400_000)
  if (days <= 0) return 'today'
  if (days === 1) return 'yesterday'
  if (days < 14) return `${days} d ago`
  if (days < 60) return `${Math.round(days / 7)} wk ago`
  return day.toLocaleDateString('en-GB', { month: 'short', year: 'numeric' })
}

function isoDay(date: Date) {
  return `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')}`
}

// Timeline views (2026-12-04): days / weeks / months. Each column is a time bucket; a cell counts the sessions
// of one lane in that bucket. Home shows the last 30 days, 26 weeks or every month of the history; with
// `fromFirstSession` (Mouse data) every view starts at the mouse's first session instead.
type TimelineView = 'days' | 'weeks' | 'months'
type Bucket = { key: string; start: Date; top: string; bottom: string; current: boolean; boundary: boolean; shade: boolean; title: string }

const viewLabels: Record<TimelineView, string> = { days: 'Days', weeks: 'Weeks', months: 'Months' }

function startOfDay(date: Date) { const copy = new Date(date); copy.setHours(0, 0, 0, 0); return copy }
function startOfWeek(date: Date) { const copy = startOfDay(date); copy.setDate(copy.getDate() - ((copy.getDay() + 6) % 7)); return copy }
function startOfMonth(date: Date) { return new Date(date.getFullYear(), date.getMonth(), 1) }
function parseDay(value: string) { return new Date(`${value.slice(0, 10)}T00:00:00`) }
function earliestDate(events: TimelineEvent[]) { return events.reduce<string | null>((min, event) => (!min || event.date < min ? event.date : min), null) }

function bucketStart(view: TimelineView, date: Date) {
  return view === 'days' ? startOfDay(date) : view === 'weeks' ? startOfWeek(date) : startOfMonth(date)
}

function nextBucket(view: TimelineView, date: Date) {
  const next = new Date(date)
  if (view === 'days') next.setDate(next.getDate() + 1)
  else if (view === 'weeks') next.setDate(next.getDate() + 7)
  else next.setMonth(next.getMonth() + 1)
  return next
}

function buildBuckets(view: TimelineView, first: Date): Bucket[] {
  const end = bucketStart(view, startOfDay(new Date()))
  const buckets: Bucket[] = []
  let cursor = bucketStart(view, first)
  let previous: Date | null = null
  for (let index = 0; cursor <= end && index < 400; index += 1) {
    const start = new Date(cursor)
    const month = start.toLocaleDateString('en-GB', { month: 'short' })
    let top = ''
    let bottom = ''
    let boundary = false
    let shade = false
    let title = ''
    if (view === 'days') {
      top = start.toLocaleDateString('en-GB', { weekday: 'narrow' })
      bottom = String(start.getDate())
      boundary = start.getDay() === 1
      shade = Math.floor((start.getTime() - startOfWeek(first).getTime()) / (7 * 86_400_000)) % 2 === 0
      title = start.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', year: 'numeric' })
    } else if (view === 'weeks') {
      const newMonth = !previous || previous.getMonth() !== start.getMonth()
      top = newMonth ? month : ''
      bottom = String(start.getDate())
      boundary = newMonth
      shade = start.getMonth() % 2 === 0
      const sunday = new Date(start)
      sunday.setDate(sunday.getDate() + 6)
      title = `Week of ${start.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })} – ${sunday.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}`
    } else {
      const newYear = !previous || previous.getFullYear() !== start.getFullYear()
      top = newYear ? String(start.getFullYear()) : ''
      bottom = month
      boundary = newYear
      shade = start.getFullYear() % 2 === 0
      title = start.toLocaleDateString('en-GB', { month: 'long', year: 'numeric' })
    }
    buckets.push({ key: isoDay(start), start, top, bottom, current: start.getTime() === end.getTime(), boundary, shade, title })
    previous = start
    cursor = nextBucket(view, cursor)
  }
  return buckets
}

function defaultFirst(view: TimelineView, events: TimelineEvent[]) {
  const today = startOfDay(new Date())
  if (view === 'days') { const first = new Date(today); first.setMonth(first.getMonth() - 1); first.setDate(first.getDate() + 1); return first }
  if (view === 'weeks') { const first = new Date(today); first.setMonth(first.getMonth() - 10); return startOfWeek(first) }
  const earliest = earliestDate(events)
  const first = earliest ? startOfMonth(parseDay(earliest)) : startOfMonth(today)
  const yearAgo = new Date(today.getFullYear(), today.getMonth() - 11, 1)
  return first < yearAgo ? first : yearAgo
}

function autoView(events: TimelineEvent[]): TimelineView {
  const earliest = earliestDate(events)
  if (!earliest) return 'days'
  const days = (startOfDay(new Date()).getTime() - parseDay(earliest).getTime()) / 86_400_000
  return days <= 45 ? 'days' : days <= 7 * 40 ? 'weeks' : 'months'
}

function rangeLabel(view: TimelineView, buckets: Bucket[], firstSession: string | null) {
  if (!buckets.length) return ''
  if (firstSession) return `Since first session · ${parseDay(firstSession).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}`
  const since = buckets[0].start.toLocaleDateString('en-GB', view === 'months' ? { month: 'short', year: 'numeric' } : { day: 'numeric', month: 'short', year: 'numeric' })
  if (view === 'days') return 'Last month'
  if (view === 'weeks') return 'Last 10 months'
  return `Since ${since}`
}

function tooltipFor(bucket: Bucket, view: TimelineView, items: TimelineEvent[]) {
  if (view === 'days') return items.map((event) => `${mouseNumber(event.mouse)} — ${event.label}`).join('\n')
  const perMouse = new Map<string, number>()
  items.forEach((event) => perMouse.set(mouseNumber(event.mouse), (perMouse.get(mouseNumber(event.mouse)) ?? 0) + 1))
  const lines = [...perMouse.entries()]
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0], undefined, { numeric: true }))
    .map(([mouse, count]) => `${mouse} × ${count}`)
  return [`${bucket.title} · ${items.length} session${items.length > 1 ? 's' : ''}`, ...lines].join('\n')
}

export function ActivityTimeline({ events, source, title = 'Global activity', fromFirstSession = false, daysOnly = false }: { events: TimelineEvent[]; source: string; title?: string; fromFirstSession?: boolean; daysOnly?: boolean }) {
  const [chosen, setChosen] = useState<TimelineView | null>(null)
  const view: TimelineView = daysOnly ? 'days' : chosen ?? (fromFirstSession ? autoView(events) : 'days')
  const earliest = earliestDate(events)
  // Home: the whole history is scrollable; the window opens on the latest columns (scrolled to the right).
  const usual = defaultFirst(view, events)
  const first = fromFirstSession && earliest ? parseDay(earliest) : earliest && parseDay(earliest) < usual ? parseDay(earliest) : usual
  const scroller = useRef<HTMLDivElement>(null)
  const [visibleWidth, setVisibleWidth] = useState(0)
  useLayoutEffect(() => {
    const element = scroller.current
    if (!element) return
    const measure = () => setVisibleWidth(element.clientWidth)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  // Days and weeks: the visible window holds exactly the last month (days) or the last 10 months (weeks);
  // earlier columns stay reachable by scrolling left.
  const shown = view === 'months' ? 0 : buildBuckets(view, usual).length
  const columnWidth = view === 'months' ? 44 : Math.max(view === 'days' ? 22 : 14, (visibleWidth - 112) / Math.max(1, shown))
  // Stay pinned to the latest column while the layout settles (fonts, data, window size),
  // until the user scrolls back in time themselves.
  const pinned = useRef(true)
  useLayoutEffect(() => {
    const element = scroller.current
    if (!element) return
    pinned.current = true
    const stick = () => { if (pinned.current) element.scrollLeft = element.scrollWidth }
    stick()
    const observer = new ResizeObserver(stick)
    observer.observe(element)
    if (element.firstElementChild) observer.observe(element.firstElementChild)
    return () => observer.disconnect()
  }, [view, events.length, earliest, columnWidth])
  const onTimelineScroll = () => {
    const element = scroller.current
    if (element) pinned.current = element.scrollLeft >= element.scrollWidth - element.clientWidth - 2
  }
  const buckets = buildBuckets(view, first)
  const grouped = new Map<string, TimelineEvent[]>()
  events.forEach((event) => {
    const key = `${event.kind}:${isoDay(bucketStart(view, parseDay(event.date)))}`
    grouped.set(key, [...(grouped.get(key) ?? []), event])
  })
  return (
    <section className="home-timeline">
      <div className="activity-head">
        <div className="activity-range">{title ? <strong>{title}</strong> : <><span>{rangeLabel(view, buckets, fromFirstSession ? earliest : null)}</span><small>{source}</small></>}</div>
        {!daysOnly && <div className="activity-views" role="group" aria-label="Timeline view">
          {(Object.keys(viewLabels) as TimelineView[]).map((item) => (
            <button key={item} type="button" className={item === view ? 'on' : ''} aria-pressed={item === view} onClick={() => setChosen(item)}>{viewLabels[item]}</button>
          ))}
        </div>}
      </div>
      <div className="activity-scroll" ref={scroller} onScroll={onTimelineScroll}>
        <div className={`activity-grid view-${view}`} style={{ gridTemplateColumns: `112px repeat(${buckets.length}, minmax(${columnWidth}px, 1fr))`, minWidth: 112 + buckets.length * columnWidth }}>
          <div className="activity-corner" />
          {buckets.map((bucket) => (
            <div key={`head-${bucket.key}`} title={bucket.title} className={`activity-day ${bucket.shade ? 'week-even' : 'week-odd'} ${bucket.boundary ? 'week-start' : ''} ${bucket.current ? 'today' : ''}`}>
              <span>{bucket.top}</span><b>{bucket.bottom}</b>
            </div>
          ))}
          {lanes.map((lane) => (
            <div className="activity-row" key={lane.name}>
              <div className="activity-label"><i style={{ background: lane.color }} />{lane.name}</div>
              {buckets.map((bucket) => {
                const items = grouped.get(`${lane.name}:${bucket.key}`) ?? []
                return (
                  <div key={`${lane.name}-${bucket.key}`} className={`activity-cell ${bucket.shade ? 'week-even' : 'week-odd'} ${bucket.boundary ? 'week-start' : ''} ${bucket.current ? 'today' : ''}`}>
                    {!!items.length && <span className="activity-count" style={{ background: lane.color, color: lane.textColor }} title={tooltipFor(bucket, view, items)}>{items.length}</span>}
                  </div>
                )
              })}
            </div>
          ))}
        </div>
      </div>
    </section>
  )
}

const mouseFilters = [
  { label: 'All', test: () => true },
  { label: 'Active', test: (mouse: MouseSummary) => hasRecentSession(mouse) },
  { label: 'Task', test: (mouse: MouseSummary, timeline: TimelineEvent[]) => mouseCategoryValue(mouse, timeline, 'Task') > 0 },
  { label: 'Recordings', test: (mouse: MouseSummary, timeline: TimelineEvent[]) => mouseCategoryValue(mouse, timeline, 'NP recording') > 0 },
] as const
type MouseFilter = typeof mouseFilters[number]['label']
type MouseSort = 'default' | 'recent' | 'name' | 'sessions'

export function HomePage({
  totals, timeline, timelineSource, mice, selected, onSelect, onNavigate,
}: {
  totals: HomeTotals
  timeline: TimelineEvent[]
  timelineSource: string
  mice: MouseSummary[]
  selected: string
  onSelect: (mouse: string) => void
  onNavigate: (page: PageId) => void
}) {
  const categoryTotals = lanes.map((lane) => ({
    ...lane,
    count: mice.reduce((total, mouse) => total + mouseCategoryValue(mouse, timeline, lane.name), 0),
  }))
  const totalSessions = categoryTotals.reduce((total, category) => total + category.count, 0)
  const [filter, setFilter] = useState<MouseFilter>('All')
  const [sort, setSort] = useState<MouseSort>('default')
  const [query, setQuery] = useState('')
  const needle = query.trim().toLowerCase()
  const totalOf = (mouse: MouseSummary) => lanes.reduce((total, lane) => total + mouseCategoryValue(mouse, timeline, lane.name), 0)
  const passes = (mouse: MouseSummary, label: MouseFilter) => mouseFilters.find((item) => item.label === label)!.test(mouse, timeline)
  const shownMice = mice.filter((mouse) => passes(mouse, filter) && (!needle || mouse.mouse.toLowerCase().includes(needle))).slice().sort((a, b) =>
    sort === 'recent' ? (b.latest_session ?? '').localeCompare(a.latest_session ?? '')
      : sort === 'name' ? a.mouse.localeCompare(b.mouse, undefined, { numeric: true })
        : sort === 'sessions' ? totalOf(b) - totalOf(a)
          : 0)
  const open = (mouse: MouseSummary, page: PageId) => {
    onSelect(mouse.mouse)
    onNavigate(page)
  }
  return (
    <section className="page home-page">
      <div className="home-summary">
        <div className="home-summary-item">
          <span className="home-summary-icon"><AppIcon name="mouse" /></span>
          <div><span>Mice</span><strong>{totals.mice}</strong></div>
        </div>
        <div className="home-summary-item">
          <span className="home-summary-icon"><AppIcon name="calendar" /></span>
          <div><span>Total sessions</span><strong>{totalSessions}</strong></div>
        </div>
        {([['Task', 'Task sessions', 'behavior'], ['NP recording', 'NP recordings', 'ephys'], ['Arena', 'Arena tests', 'arena']] as const).map(([lane, label, icon]) =>
          <div className="home-summary-item" key={lane}>
            <span className="home-summary-icon"><AppIcon name={icon} /></span>
            <div><span>{label}</span><strong>{categoryTotals.find((category) => category.name === lane)?.count ?? 0}</strong></div>
          </div>)}
      </div>

      <ActivityTimeline events={timeline} source={timelineSource} title="Timeline" />

      {!!mice.length && <div className="home-mouse-toolbar">
        <div className="home-mouse-filters" aria-label="Filter mice">
          {mouseFilters.map(({ label }) => (
            <button key={label} aria-pressed={filter === label} className={filter === label ? 'on' : ''} onClick={() => setFilter(label)}>
              {label}<b>{mice.filter((mouse) => passes(mouse, label)).length}</b>
            </button>
          ))}
        </div>
        <div className="home-mouse-tools">
        <input className="home-mouse-search" type="search" placeholder="Search mouse" aria-label="Search mouse" value={query} onChange={(event) => setQuery(event.target.value)} />
        <label className="home-mouse-sort">Sort by
          <select value={sort} onChange={(event) => setSort(event.target.value as MouseSort)}>
            <option value="default">Default</option>
            <option value="recent">Last session</option>
            <option value="name">Mouse</option>
            <option value="sessions">Total sessions</option>
          </select>
        </label>
        </div>
      </div>}

      {!mice.length ? <div className="empty-state">No data</div> : !shownMice.length ? <div className="empty-state">{needle ? `No mouse matches “${query.trim()}”.` : 'No mouse matches this filter.'}</div> : (
        <div className="home-mouse-scroll"><div className="home-mouse-rows">
          {shownMice.map((mouse) => (
            <div className={`home-mouse-row ${mouse.mouse === selected ? 'selected' : ''}`} key={mouse.mouse}>
              <button className="home-mouse-main" onClick={() => onSelect(mouse.mouse)}>
                <span className="home-mouse-identity"><strong>{mouse.mouse}</strong>{hasRecentSession(mouse) && <span className="home-recent-session" title="Session within the last 7 days" aria-label="Session within the last 7 days" />}{lastSessionLabel(mouse.latest_session) && <small className="home-last-session" title={`Last session: ${mouse.latest_session?.slice(0, 10)}`}>{lastSessionLabel(mouse.latest_session)}</small>}</span>
                <span className="home-mouse-stats">
                  {mouseCategories.map((category) => <span key={category.label} className={mouseCategoryValue(mouse, timeline, category.label) ? '' : 'zero'}><i style={{ background: category.color }} /><b>{mouseCategoryValue(mouse, timeline, category.label)}</b><small>{category.label}</small></span>)}
                  <span className={mouseCategoryValue(mouse, timeline, 'NP habituation') ? '' : 'zero'}><i style={{ background: '#94d4a9' }} /><b>{mouseCategoryValue(mouse, timeline, 'NP habituation')}</b><small>NP habituation</small></span>
                  <span className={mouseCategoryValue(mouse, timeline, 'NP recording') ? '' : 'zero'}><i style={{ background: '#2f7a4d' }} /><b>{mouseCategoryValue(mouse, timeline, 'NP recording')}</b><small>NP recording</small></span>
                  <span className={mouseCategoryValue(mouse, timeline, 'Arena') ? '' : 'zero'}><i style={{ background: '#4a85a6' }} /><b>{mouseCategoryValue(mouse, timeline, 'Arena')}</b><small>Arena</small></span>
                </span>
              </button>
              <div className="home-mouse-actions">
                <button title="Open Mouse data" disabled={!mouse.behavior_sessions} onClick={() => open(mouse, 'behavior')}><AppIcon name="behavior" /></button>
                <button title="Open Recordings" disabled={!mouse.ephys_sessions} onClick={() => open(mouse, 'electrophysiology')}><AppIcon name="ephys" /></button>
              </div>
            </div>
          ))}
        </div></div>
      )}
    </section>
  )
}
