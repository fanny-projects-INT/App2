import { viewportHeight as screenHeight } from '../appScale'
import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import type { Layout } from 'plotly.js'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import { AppIcon } from '../components/AppIcon'
import { BOUT_HINTS } from '../boutDefinitions'
import { BehaviorAnalysisCards, type AnalysisCards } from '../components/BehaviorAnalysisCards'
import { ActivityTimeline } from './HomePage'
import { EphysReplay, type EphysReplayData } from '../components/EphysReplay'
import type {
  AlyxData, AlyxSession, BehaviorOverview, BehaviorSessionDetail,
  BehaviorSessionOption, InfoCard, MouseSummary, TimelineEvent,
} from '../types'

export type MouseDataTab = 'Mouse overview' | 'VFT sessions' | 'Arena sessions' | 'Session viewer' | 'Behavior analysis' | 'Tracking'
const protocolColors: Record<number, string> = { 1: '#e8c766', 2: '#e0993c', 3: '#c46f5f', 4: '#7657c4' }
const protocolNames = ['Training 1', 'Training 2', 'Task', 'Flexifliping']

function interpolateTime(value: number, from: number[], to: number[]): number {
  if (from.length < 2 || from.length !== to.length) return value
  let low = 0, high = from.length - 1
  while (low < high) { const mid = Math.floor((low + high) / 2); if (from[mid] < value) low = mid + 1; else high = mid }
  const right = Math.max(1, low), left = right - 1
  const fraction = Math.max(0, Math.min(1, (value - from[left]) / (from[right] - from[left])))
  return Math.max(0, to[left] + fraction * (to[right] - to[left]))
}

function sessionPlotFigure(figure: PlotlyFigureJson, compact = false, hideVerticalGrid = false): PlotlyFigureJson {
  const layout = { ...figure.layout } as Record<string, unknown>
  for (const [name, value] of Object.entries(layout)) {
    if (!/^[xy]axis\d*$/.test(name) || !value || typeof value !== 'object') continue
    const axis = value as Record<string, unknown>
    if (hideVerticalGrid && name.startsWith('xaxis')) layout[name] = { ...axis, showgrid: false }
    if (!axis.title) continue
    const title = typeof axis.title === 'string' ? { text: axis.title } : axis.title as Record<string, unknown>
    layout[name] = {
      ...axis,
      ...(hideVerticalGrid && name.startsWith('xaxis') ? { showgrid: false } : {}),
      automargin: true,
      title: {
        ...title,
        font: { family: 'Inter, Segoe UI, sans-serif', size: 12, color: '#263548' },
        standoff: compact ? 8 : 14,
      },
    }
  }
  const margin = (layout.margin ?? {}) as Record<string, number>
  layout.margin = compact ? { ...margin, l: 50, b: 28, t: 6 } : { ...margin, l: Math.max(margin.l ?? 0, 58), b: Math.max(margin.b ?? 0, 48) }
  return { ...figure, layout: layout as Partial<Layout> }
}

function overviewFromSummary(summary: MouseSummary): BehaviorOverview {
  const latest = summary.latest_behavior_session
  return {
    mouse: summary.mouse,
    cards: [{ label: 'LATEST SESSION', value: latest
      ? new Date(`${latest}T00:00:00`).toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
      : '—' }],
    protocol_counts: protocolNames.map((label, index) => ({ protocol: index + 1, label, count: summary.protocol_counts[label] ?? 0 })),
    timeline: [],
  }
}

function Cards({ items }: { items: InfoCard[] }) {
  return <div className="info-card-row">{items.map((item) => <div className="info-card" key={item.label}><span>{item.label}</span><strong>{item.value}</strong></div>)}</div>
}

function OverviewTab({ overview, alyx, timeline }: { overview: BehaviorOverview; alyx: AlyxData | null; timeline: TimelineEvent[] }) {
  const profile = alyx?.available ? (alyx.profile ?? []) : []
  const alyxSessions = alyx?.available ? (alyx.sessions ?? []) : []
  const npRecordings = alyx?.np_recordings ?? alyxSessions.filter((session) => Number(session.recording_type_code) === 2).length
  const npHabituations = alyx?.np_habituations ?? alyxSessions.filter((session) => Number(session.recording_type_code) === 1).length
  const value = (items: InfoCard[], label: string, fallback = '—') => items.find((item) => item.label.toUpperCase() === label)?.value ?? fallback
  const profileValue = (label: string) => alyx === null ? '…' : value(profile, label)
  const orderedCards: InfoCard[] = [
    { label: 'MOUSE', value: overview.mouse },
    { label: 'SEX', value: profileValue('SEX') },
    { label: 'BIRTH DATE', value: profileValue('BIRTH DATE') },
    { label: 'LATEST SESSION', value: value(overview.cards, 'LATEST SESSION') },
    { label: 'RESPONSIBLE USER', value: profileValue('RESPONSIBLE USER') },
  ]
  return <>
    <div className="info-card-row">{orderedCards.map((item) => <div className="info-card" key={item.label}><span>{item.label}</span><strong>{item.value}</strong></div>)}
    <div className="protocol-card info-card">
      <span>SESSION HISTORY</span>
      <div>{overview.protocol_counts.map((item) => <span key={item.protocol}><i style={{ background: protocolColors[item.protocol] }} /><b>{item.count}</b>{item.label}</span>)}
        <span><i style={{ background: '#2f7a4d' }} /><b>{alyx === null ? '…' : npRecordings}</b>NP recordings</span>
        <span><i style={{ background: '#94d4a9' }} /><b>{alyx === null ? '…' : npHabituations}</b>NP habituation</span>
      </div>
    </div></div>
    <ActivityTimeline events={timeline} source="Alyx" title="Timeline" fromFirstSession daysOnly />
  </>
}

const text = (value: unknown, fallback = '—') => value === null || value === undefined || value === '' ? fallback : String(value)
// Error rate = error / valid = 1 - correct / valid; definitions in boutDefinitions.ts.
const errorRate = (correct: unknown, valid: unknown) => {
  const c = Number(correct), v = Number(valid)
  if (correct === null || correct === undefined || !Number.isFinite(c) || !Number.isFinite(v) || v <= 0) return '—'
  return `${(100 * (1 - c / v)).toFixed(1)}%`
}

const rounded = (value: unknown, decimals = 1, suffix = '') => {
  const parsed = Number(value)
  if (!Number.isFinite(parsed)) return '—'
  return `${parsed.toFixed(decimals).replace(/\.0+$/, '')}${suffix}`
}

// Table cells keep a constant number of decimals so the column lines up (2026-12-04).
const fixed = (value: unknown, decimals = 1, suffix = '') => {
  const parsed = Number(value)
  if (value === null || value === undefined || value === '' || !Number.isFinite(parsed)) return '—'
  return `${parsed.toFixed(decimals)}${suffix}`
}

const rigLabel = (value: unknown) => {
  const rendered = text(value, '').trim()
  const match = rendered.match(/(?:rig\s*)?([123])$/i)
  return match ? `Rig${match[1]}` : (rendered ? `Rig ${rendered}` : '—')
}

function DetailCard({ title, color, background, rows }: { title: string; color: string; background: string; rows: Array<[string, unknown]> }) {
  const visibleRows = rows.filter(([, value]) => value !== null && value !== undefined && value !== '' && value !== '—' && value !== '?')
  return <section className={`alyx-detail-card ${title === 'Session' ? 'session-detail-card' : ''}`} style={{ '--detail-color': color, '--detail-bg': background } as React.CSSProperties}>
    <h3>{title}</h3>{visibleRows.map(([label, value]) => <div key={label} title={BOUT_HINTS[label]}><span>{label}:</span><strong>{label.toLowerCase().includes('reward') && typeof value === 'string' ? value.replaceAll('?', '\u00B5') : text(value)}</strong></div>)}
  </section>
}

function CommentCard({ value }: { value: unknown }) {
  return <section className="alyx-detail-card alyx-comment-card" style={{ '--detail-color': '#d1833f', '--detail-bg': '#faeedf' } as React.CSSProperties}>
    <h3>Comments</h3><p>{text(value, 'No comment for this session.')}</p>
  </section>
}

function NeuropixelCard({ row }: { row: AlyxSession }) {
  const probes = Array.isArray(row.neuropixel) ? row.neuropixel as AlyxSession[] : []
  const valueText = (value: unknown) => {
    if (Array.isArray(value)) return value.map((item) => text(item, '')).filter(Boolean).join(', ') || '—'
    return text(value)
  }
  return <section className="alyx-detail-card alyx-neuropixel-card" style={{ '--detail-color': '#c45d67', '--detail-bg': '#f9e8eb' } as React.CSSProperties}>
    <h3>Neuropixel</h3>
    <div><span>Recording:</span><strong>{text(row.recording_type)}</strong></div>
    <div><span>Protocol:</span><strong>{text(row.protocol)}</strong></div>
    <div><span>Insertions:</span><strong>{probes.length}</strong></div>
    {probes.map((probe, index) => {
      const metadata = probe.json && typeof probe.json === 'object' ? probe.json as Record<string, unknown> : {}
      const fields: Array<[string, unknown]> = [
        ['x', metadata.x], ['y', metadata.y], ['z', metadata.z], ['phi', metadata.phi],
        ['beta', metadata.beta], ['theta', metadata.theta], ['depth', metadata.depth], ['port', metadata.port],
        ['Insertion comments', metadata.insertion_comments], ['Recording comments', metadata.recording_comments],
        ['Signal quality comments', metadata.signal_quality_comments],
      ]
      return <div className="neuropixel-probe" key={`${text(probe.id, '')}-${index}`}>
        <h4>{text(probe.name, `Probe ${index + 1}`)}</h4>
        <div className="neuropixel-fields">{fields.map(([label, value]) => <div key={label}><span>{label}</span><strong>{valueText(value)}</strong></div>)}</div>
      </div>
    })}
  </section>
}

function AlyxSessions({
  rows, arena, onOpenSession, onLoadDetail, onLoadMetrics,
}: {
  rows: AlyxSession[]; arena?: boolean; onOpenSession?: (date: string, version: string) => void
  onLoadDetail?: (sessionId: string, signal: AbortSignal) => Promise<AlyxSession>
  onLoadMetrics?: (sessionId: string, signal: AbortSignal) => Promise<Partial<AlyxSession>>
}) {
  const recordingLabel = (row: AlyxSession) => {
    if (row.recording_type_code === undefined || row.recording_type_code === null) return '—'
    const code = Number(row.recording_type_code)
    if (code === 1) return 'NP habituation'
    if (code === 2) return 'Neuropixel'
    return 'None'
  }
  const isFlexiflipping = (row: AlyxSession) => {
    const protocol = `${text(row.protocol, '')} ${text(row.task_protocol, '')} ${text(row.training_type, '')}`.toLowerCase()
    return protocol.includes('flexiflipping') || protocol.includes('flexifliping')
  }
  const [expanded, setExpanded] = useState<string | null>(null)
  const [detail, setDetail] = useState<AlyxSession | null>(null)
  const [metrics, setMetrics] = useState<Record<string, Partial<AlyxSession>>>({})
  const [detailLoading, setDetailLoading] = useState(false)
  const [detailError, setDetailError] = useState('')
  const detailRequest = useRef<AbortController | null>(null)
  useEffect(() => () => detailRequest.current?.abort(), [])
  useEffect(() => {
    if (!onLoadMetrics) return
    const controller = new AbortController()
    let nextIndex = 0
    const worker = async () => {
      while (!controller.signal.aborted && nextIndex < rows.length) {
        const summary = rows[nextIndex++]
        const id = text(summary.session_id, '')
        if (!id) continue
        try {
          const values = await onLoadMetrics(id, controller.signal)
          if (!controller.signal.aborted) setMetrics((current) => ({ ...current, [id]: values }))
        } catch { /* Keep the lightweight row when a detail read fails. */ }
      }
    }
    for (let index = 0; index < Math.min(4, rows.length); index++) void worker()
    return () => controller.abort()
  }, [rows])
  const toggleDetail = (key: string) => {
    detailRequest.current?.abort()
    setDetail(null)
    setDetailError('')
    if (expanded === key) { setExpanded(null); setDetailLoading(false); return }
    setExpanded(key)
    if (!onLoadDetail) return
    const controller = new AbortController()
    detailRequest.current = controller
    setDetailLoading(true)
    onLoadDetail(key, controller.signal).then((row) => {
      if (!controller.signal.aborted) setDetail(row)
    }).catch((reason: Error) => {
      if (!controller.signal.aborted) setDetailError(reason.message)
    }).finally(() => { if (!controller.signal.aborted) setDetailLoading(false) })
  }
  if (!rows.length) return <div className="empty-state">No data</div>
  // Column header (2026-12-04): sticky under the top bar, labels moved out of the rows.
  const columns = arena
    ? ['Date', 'Protocol', 'Duration', 'Experimentalist', '']
    : ['Date', 'Protocol', 'Recording', 'Duration', 'Correct bouts', 'Error rate', 'Bouts/min', 'Rewards/min', 'Total reward', 'Rig', 'Experimentalist', '', '']
  const numeric = new Set(['Duration', 'Correct bouts', 'Error rate', 'Bouts/min', 'Rewards/min', 'Total reward'])
  return <div className="alyx-session-list">
    <div className={`alyx-session-head alyx-session-columns ${arena ? 'arena' : ''}`} role="row">
      {columns.map((label, column) => <span key={column} role="columnheader" className={numeric.has(label) ? 'num' : ''} title={BOUT_HINTS[label]}>{label}</span>)}
    </div>
    <div className="alyx-session-rows">{rows.map((summary, index) => {
    const key = text(summary.session_id, `${summary.date}-${index}`)
    const open = expanded === key
    const row: AlyxSession = open && detail ? detail : { ...summary, ...(metrics[key] ?? {}) } as AlyxSession
    return <article className="alyx-session-card" key={key}>
      <div className={`alyx-session-head ${arena ? 'arena' : ''}`}>
        <div className="session-date"><strong title={text(row.date)}>{new Date(text(row.date)).toLocaleDateString('en-GB')}</strong></div>
        <div className="session-protocol"><strong title={text(row.protocol ?? row.task_protocol ?? row.training_type)}>{text(row.protocol ?? row.task_protocol ?? row.training_type)}</strong><em title={text(row.session_probabilities, '')}>{text(row.session_probabilities, '')}</em></div>
        {!arena && <div className="session-recording"><strong title={recordingLabel(row)}>{recordingLabel(row)}</strong></div>}
        <div className="session-duration num"><strong title={rounded(row.session_duration_min, 1, ' min')}>{rounded(row.session_duration_min, 1, ' min')}</strong></div>
        {!arena && <div className="session-metric" title={BOUT_HINTS['Correct bouts']}><b>{text(row.correct_bouts)}</b></div>}
        {!arena && <div className="session-metric" title={BOUT_HINTS['Error rate']}><b>{errorRate(row.correct_bouts, row.valid_bouts)}</b></div>}
        {!arena && <div className="session-metric"><b>{fixed(row.bout_rate_per_min)}</b></div>}
        {!arena && <div className="session-metric"><b>{fixed(row.reward_rate_per_min)}</b></div>}
        {!arena && <div className="session-metric"><b>{fixed(row.total_reward_ul, 0, ' µL')}</b></div>}
        {!arena && <div className="session-rig"><strong title={rigLabel(row.rig_number)}>{rigLabel(row.rig_number)}</strong></div>}
        <div className="session-user"><strong title={text(row.experimentalist)}>{text(row.experimentalist)}</strong></div>
        {!arena && <button className="session-open" disabled={!onOpenSession || (onLoadDetail && (row.version === undefined || row.version === null))} title="Open Behavior session" onClick={() => onOpenSession?.(text(row.date), text(row.version))}><AppIcon name="behavior" /></button>}
        <button className={`session-expand ${open ? 'open' : ''}`} title={open ? 'Collapse session details' : 'Expand session details'} onClick={() => toggleDetail(key)}><AppIcon name="chevron" /></button>
      </div>
      {open && detailLoading && <LoadingState />}
      {open && detailError && <ErrorState error={detailError} />}
      {open && (!onLoadDetail || detail) && <div className={`alyx-detail-grid ${String(row.recording_type ?? '').toLowerCase().includes('neuropixel') ? 'has-neuropixel' : ''}`}>
        <DetailCard title="Session" color="#4d9fc7" background="#e7f3f9" rows={[
          ['Mouse', row.mouse_id], ['Date', row.date], ['Start time', row.session_time],
          ['Protocol', row.protocol], ['Task protocol', row.task_protocol ?? row.protocol], ['Training', row.training_type],
          ['Recording type', row.recording_type_code ?? row.recording_type], ['Version', row.version],
          ['Probabilities', row.session_probabilities],
          ...(isFlexiflipping(row) ? [['Block probabilities', row.block_probabilities] as [string, unknown]] : [
            ['Reward probability', row.reward_probability], ['Switch probability', row.switch_probability],
          ] as Array<[string, unknown]>),
          ...(text(row.site_color, '').trim() && text(row.site_color, '').trim() !== '?' ? [['Site color', row.site_color] as [string, unknown]] : []),
          ['Experimentalist', row.experimentalist], ['Rig', rigLabel(row.rig_number)], ['Duration', rounded(row.session_duration_min, 1, ' min')],
          ['Poops', row.poops_number], ['Tube', row.tube], ['Headfix', row.headfix], ['Treadmill comfort', row.comfort_on_treadmill],
        ]} />
        {!arena && <DetailCard title="Performance" color="#3b9372" background="#e5f4ec" rows={[
          ['Correct bouts', row.correct_bouts], ['Valid bouts', row.valid_bouts], ['Error rate', errorRate(row.correct_bouts, row.valid_bouts)], ['Total bouts', row.total_bouts], ['Licks', row.licks],
          ['Rewarded licks', row.rewarded_licks], ['Unrewarded licks', row.unrewarded_licks],
          ['Bout rate / min', rounded(row.bout_rate_per_min)], ['Reward rate / min', rounded(row.reward_rate_per_min)],
          ['Reward', rounded(row.reward_ul, 1, ' \u00B5L')], ['Manual reward', rounded(row.manual_reward_ul, 1, ' \u00B5L')],
          ['Total reward', rounded(row.total_reward_ul, 1, ' \u00B5L')],
        ]} />}
        <CommentCard value={row.session_comments} />
        {String(row.recording_type ?? '').toLowerCase().includes('neuropixel') && <NeuropixelCard row={row} />}
      </div>}
    </article>
  })}</div>
  </div>
}

export function SessionFocus({ mouse, options, initial, sessionsLoading }: { mouse: string; options: BehaviorSessionOption[]; initial?: string; sessionsLoading: boolean }) {
  const [selection, setSelection] = useState(initial ?? '')
  const [detail, setDetail] = useState<BehaviorSessionDetail | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [replayTime, setReplayTime] = useState(0)
  const [replayPlaying, setReplayPlaying] = useState(false)
  const [replayRate, setReplayRate] = useState(1)
  const [viewportHeight, setViewportHeight] = useState(() => screenHeight())
  const iframeRef = useRef<HTMLIFrameElement | null>(null)
  const [ephysReplay, setEphysReplay] = useState<{ data: EphysReplayData | null; reason: string | null } | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const timelineCursorRef = useRef<HTMLSpanElement | null>(null)
  const strategyCursorRef = useRef<HTMLSpanElement | null>(null)
  useEffect(() => {
    const updateViewportHeight = () => setViewportHeight(screenHeight())
    window.addEventListener('resize', updateViewportHeight)
    return () => window.removeEventListener('resize', updateViewportHeight)
  }, [])
  useEffect(() => { setSelection(initial ?? ''); setDetail(null); setReplayTime(0); setReplayPlaying(false); setReplayRate(1) }, [mouse, initial])
  useEffect(() => {
    if (!mouse || !selection) return
    const option = options.find((item) => `${item.date}|${item.version}` === selection)
    if (!option) return
    const controller = new AbortController(); setDetail(null); setLoading(true); setError('')
    api.behaviorSession(mouse, option.date, option.version, controller.signal)
      .then((nextDetail) => {
        if (!controller.signal.aborted) setDetail(nextDetail)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Unable to load session.')
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [mouse, options, selection])
  useEffect(() => {
    const option = options.find((item) => `${item.date}|${item.version}` === selection)
    setEphysReplay(null)
    if (!option?.has_ephys) return
    const controller = new AbortController()
    api.behaviorEphysReplay(mouse, option.date, option.version, controller.signal)
      .then((value) => { if (!controller.signal.aborted) setEphysReplay(value) })
      .catch((reason: Error) => { if (!controller.signal.aborted) setEphysReplay({ data: null, reason: reason.message || 'Probe activity is unavailable.' }) })
    return () => controller.abort()
  }, [mouse, options, selection])
  const replayDuration = detail?.replay_duration ?? 0
  const sessionPlotHeight = Math.max(180, Math.floor((viewportHeight - 368) / 2))
  const sync = detail?.video_sync
  const videoTimeAt = (time: number) => sync ? interpolateTime(time, sync.behavior_times, sync.video_times) : time
  const behaviorTimeAt = (time: number) => sync ? interpolateTime(time, sync.video_times, sync.behavior_times) : time
  useEffect(() => {
    const showProgress = (time: number) => {
      const progress = Math.max(0, Math.min(1, time / replayDuration))
      const left = `calc(58px + ${progress * 100}% - ${progress * 76}px)`
      if (timelineCursorRef.current) timelineCursorRef.current.style.left = left
      if (strategyCursorRef.current) strategyCursorRef.current.style.left = left
    }
    const updateTimelineProgress = (event: MessageEvent) => {
      if (event.source !== iframeRef.current?.contentWindow || event.data?.type !== 'replayState') return
      if (videoRef.current) return
      const time = Number(event.data.time)
      if (!Number.isFinite(time) || replayDuration <= 0) return
      setReplayTime(time)
      setReplayPlaying(Boolean(event.data.playing))
      showProgress(time)
    }
    window.addEventListener('message', updateTimelineProgress)
    const video = videoRef.current
    if (!video) return () => window.removeEventListener('message', updateTimelineProgress)
    let lastUiUpdate = 0
    const updateFromVideo = (updateUi = true) => {
      const time = Math.max(0, Math.min(replayDuration, behaviorTimeAt(video.currentTime)))
      iframeRef.current?.contentWindow?.postMessage({ type: 'setReplayTime', time }, '*')
      if (updateUi && performance.now() - lastUiUpdate >= 100) {
        lastUiUpdate = performance.now()
        setReplayTime(time)
        showProgress(time)
      }
    }
    const updatePlaying = () => setReplayPlaying(!video.paused && !video.ended)
    const updateFromVideoEvent = () => updateFromVideo()
    const initializeVideo = () => { video.currentTime = videoTimeAt(0); updateFromVideo() }
    video.addEventListener('loadedmetadata', initializeVideo)
    if (video.readyState >= 1) initializeVideo()
    video.addEventListener('timeupdate', updateFromVideoEvent)
    video.addEventListener('seeked', updateFromVideoEvent)
    video.addEventListener('play', updatePlaying)
    video.addEventListener('pause', updatePlaying)
    video.addEventListener('ended', updatePlaying)
    let animationFrame = 0
    const followVideo = () => {
      if (!video.paused) updateFromVideo(performance.now() - lastUiUpdate >= 100)
      animationFrame = window.requestAnimationFrame(followVideo)
    }
    animationFrame = window.requestAnimationFrame(followVideo)
    return () => {
      window.removeEventListener('message', updateTimelineProgress)
      video.removeEventListener('loadedmetadata', initializeVideo)
      video.removeEventListener('timeupdate', updateFromVideoEvent)
      video.removeEventListener('seeked', updateFromVideoEvent)
      video.removeEventListener('play', updatePlaying)
      video.removeEventListener('pause', updatePlaying)
      video.removeEventListener('ended', updatePlaying)
      window.cancelAnimationFrame(animationFrame)
    }
  }, [replayDuration, sync])
  const timelineFigure = detail?.figures.session_timeline as PlotlyFigureJson | undefined
  const timelineWithCursor = timelineFigure ? sessionPlotFigure(timelineFigure) : null
  if (timelineWithCursor && replayDuration > 0) {
    timelineWithCursor.layout = {
      ...timelineWithCursor.layout,
      shapes: [{ type: 'line', xref: 'x', yref: 'paper', x0: replayTime, x1: replayTime, y0: 0, y1: 1, line: { color: '#111111', width: 2 } }],
    }
  }
  const replayCommand = (type: string, value?: number) => iframeRef.current?.contentWindow?.postMessage({ type, value }, '*')
  const replayClock = (time: number) => `${Math.floor(time / 60).toString().padStart(2, '0')}:${Math.floor(time % 60).toString().padStart(2, '0')}`
  const replayHtml = detail?.replay_html
    ?.replace(/<div class="timeline-card">\s*<div class="trace-title"><strong>Speed<\/strong><\/div>\s*<canvas class="timeline-canvas" id="speedTimeline"><\/canvas>\s*<\/div>/, '')
    .replace('drawSpeedTimeline(t);', '')
    .replace('else if(replayShell.classList.contains(\'compact\')) height=height===270?235:100;', 'else if(replayShell.classList.contains(\'compact\')) height=height===270?235:height===160?160:100;')
    .replace('canvasContext(eventTimeline,135)', 'canvasContext(eventTimeline,160)')
    .replace("ctx.font='700 9px Inter, sans-serif';ctx.textAlign='right';", "ctx.font='bold 11px Arial, sans-serif';ctx.textAlign='right';")
    // Style pass 2: grey legend labels with a small colour swatch instead of bold coloured text.
    .replace("ctx.fillStyle=lane[2];ctx.font='bold 11px Arial, sans-serif';ctx.textAlign='right';ctx.fillText(lane[0],left-9,y+laneH*.66);", "ctx.font='500 11px Inter, sans-serif';ctx.textAlign='right';ctx.fillStyle='#4a5663';ctx.fillText(lane[0],left-18,y+laneH*.62);ctx.fillStyle=lane[2];ctx.fillRect(left-13,y+laneH/2-3,6,6);")
    .replace("ctx.fillText('SITE '+String.fromCharCode(65+index),(left+right)/2,roadTop-13);", '')
    .replace('</style>', '.behavior-only.compact .behavior-side-slot .trace-title{display:none!important;}</style>')
    .replace('</style>', '.behavior-only.compact .top-grid{grid-template-columns:minmax(0,3fr) minmax(0,2fr)!important;grid-template-rows:repeat(2,minmax(0,1fr))!important;column-gap:8px!important;row-gap:4px!important;} .behavior-only.compact .video-item{grid-column:1!important;grid-row:1!important;} .behavior-only.compact .behavior-side-item{grid-column:1!important;grid-row:2!important;display:flex!important;} .behavior-only.compact .behavior-side-slot{width:100%!important;} .behavior-only.compact .behavior-side-slot .timeline-column{width:100%!important;}</style>')
    .replace('</style>', '.behavior-only.compact .video-item{transform:translateX(6px)!important;}</style>')
    .replace('</style>', '.behavior-only.compact .video-item>.trace-title{visibility:hidden!important;}</style>')
    .replace('</style>', 'html,body,.replay-shell{height:100%!important;overflow:hidden!important;} .behavior-only.compact .top-grid{height:100%!important;min-height:0!important;padding:4px 12px!important;align-items:stretch!important;} .behavior-only.compact .top-item:not(.histology-item),.behavior-only.compact .behavior-side-slot,.behavior-only.compact .behavior-side-slot .timeline-column,.behavior-only.compact .behavior-side-slot .timeline-card{height:100%!important;min-height:0!important;} .behavior-only.compact .top-item:not(.histology-item),.behavior-only.compact .behavior-side-slot .timeline-card{display:flex!important;flex-direction:column!important;} .behavior-only.compact .histology-item{display:none!important;} .behavior-only.compact .stage-card{height:auto!important;min-height:0!important;flex:1 1 auto!important;} .behavior-only.compact #scene{height:100%!important;} .behavior-only.compact .behavior-side-slot #eventTimeline{height:100%!important;min-height:0!important;flex:1 1 auto!important;} .behavior-only.compact .behavior-side-slot .trace-title{margin-bottom:4px!important;} .behavior-only .controls{display:none!important;}</style>')
    .replace('height=height===270?175:86;', 'height=height===270?175:height===160?160:86;')
    .replace('height=height===270?235:100;', 'height=height===270?235:height===160?160:100;')
    .replace('const width = Math.max(10, canvas.getBoundingClientRect().width);', 'const bounds = canvas.getBoundingClientRect(); if (canvas === scene || canvas === eventTimeline) height = Math.max(10, bounds.height); const width = Math.max(10, bounds.width);')
    .replace('const TIMELINE_LEFT=140, TIMELINE_RIGHT=14;', 'const TIMELINE_LEFT=120, TIMELINE_RIGHT=10;')
    .replace('</script>', "window.addEventListener('message',event=>{const data=event.data||{};if(data.type==='replayToggle')playButton.click();if(data.type==='replaySeek'){scrubber.value=String(data.value);scrubber.dispatchEvent(new Event('input'));}if(data.type==='replayRate')playbackRate.value=String(data.value);});</script>")
  // The slot lives in the top bar, rendered in the same commit as this component:
  // look it up after mount, not during render, or the portal never appears.
  const [selectorSlot, setSelectorSlot] = useState<HTMLElement | null>(null)
  useEffect(() => { setSelectorSlot(document.getElementById('session-selector-slot')) }, [])
  return <div className="session-focus">
    {selectorSlot && createPortal(
      <select className="session-header-select" aria-label="Select a session" value={selection} disabled={sessionsLoading} aria-busy={sessionsLoading} onChange={(event) => { setDetail(null); setLoading(Boolean(event.target.value)); setError(''); setSelection(event.target.value) }}><option value="">{sessionsLoading ? 'Loading sessions…' : 'Select a session'}</option>{options.map((option) => <option key={`${option.date}|${option.version}`} value={`${option.date}|${option.version}`}>{option.label}</option>)}</select>,
      selectorSlot,
    )}
    {loading && <LoadingState label="Loading session…" />}{error && <ErrorState error={error} />}
    {detail && <><Cards items={detail.cards} />
    <div className="session-reconstruction-row">
    <section className="session-reconstruction-block">
      <h3>Replay</h3>
      {replayHtml ? <iframe ref={iframeRef} key={`${detail.mouse}-${detail.date}-${detail.version}`} className="behavior-replay" title={`Behavior replay ${detail.date}`} srcDoc={replayHtml} sandbox="allow-scripts allow-same-origin" /> : <p className="quiet-caption">Behavior replay is unavailable for this session.</p>}
      {detail.has_video && <div className="behavior-video-block"><video ref={videoRef} aria-label="Mouse video" preload="metadata" playsInline src={`/api/mice/${encodeURIComponent(mouse)}/behavior/sessions/${encodeURIComponent(detail.date)}/${encodeURIComponent(detail.version)}/video`} /></div>}
      {!detail.has_video && <div className="behavior-video-empty">No video</div>}
    </section>
    <section className="session-ephys-block"><h3>Electrophysiology</h3>{ephysReplay?.data ? <EphysReplay data={ephysReplay.data} time={replayTime} /> : <p>{ephysReplay?.reason ?? (options.find((item) => `${item.date}|${item.version}` === selection)?.has_ephys ? 'Loading probe activity…' : 'No recording for this session')}</p>}</section>
    </div>
    <div className="session-plots">
      <div className="plot-panel timeline session-timeline-stack">
        <h3>Timeline</h3>
        {timelineWithCursor ? <PlotlyFigure figure={timelineWithCursor} height={sessionPlotHeight} fill /> : null}

      </div>
      <div className="session-analysis-group">
        <h3>Rewards and failures</h3>
        <div className="plot-panel fixed-session-plot">{detail.figures.session_rewards_failures ? <PlotlyFigure figure={sessionPlotFigure(detail.figures.session_rewards_failures as PlotlyFigureJson, false, true)} height={sessionPlotHeight} fill /> : null}</div>
        <div className="plot-panel fixed-session-plot">{detail.figures.session_failure_distribution ? <PlotlyFigure figure={sessionPlotFigure(detail.figures.session_failure_distribution as PlotlyFigureJson, false, true)} height={sessionPlotHeight} fill /> : null}</div>
      </div>
    </div>
    {replayHtml && replayDuration > 0 && <div className="session-replay-controls">
          <button type="button" aria-label={replayPlaying ? 'Pause' : 'Play'} onClick={() => { const video = videoRef.current; if (video) { video.playbackRate = replayRate; if (replayPlaying) video.pause(); else void video.play().catch(() => {}) } else { setReplayPlaying(!replayPlaying); replayCommand('replayToggle') } }}>
            <svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">{replayPlaying
              ? <><rect x="4.5" y="3.5" width="2.5" height="9" rx="0.6" /><rect x="9" y="3.5" width="2.5" height="9" rx="0.6" /></>
              : <path d="M5 3.5 12.5 8 5 12.5Z" />}</svg>
          </button>
          <input aria-label="Replay position" type="range" min="0" max={replayDuration} step="0.01" value={replayTime} onPointerDown={() => { if (videoRef.current) videoRef.current.pause(); else if (replayPlaying) { setReplayPlaying(false); replayCommand('replayToggle') } }} onPointerUp={() => { const video = videoRef.current; if (video) { video.playbackRate = replayRate; void video.play().catch(() => {}) } else if (replayHtml) { setReplayPlaying(true); replayCommand('replayToggle') } }} onKeyUp={() => { const video = videoRef.current; if (video) { video.playbackRate = replayRate; void video.play().catch(() => {}) } else if (replayHtml && !replayPlaying) { setReplayPlaying(true); replayCommand('replayToggle') } }} onChange={(event) => { const time = Number(event.target.value); setReplayTime(time); if (videoRef.current) { videoRef.current.currentTime = videoTimeAt(time); iframeRef.current?.contentWindow?.postMessage({ type: 'setReplayTime', time }, '*') } else replayCommand('replaySeek', time); const left = `calc(58px + ${time / replayDuration * 100}% - ${time / replayDuration * 76}px)`; if (timelineCursorRef.current) timelineCursorRef.current.style.left = left; if (strategyCursorRef.current) strategyCursorRef.current.style.left = left }} />
          <span>{replayClock(replayTime)} / {replayClock(replayDuration)}</span>
          <select aria-label="Playback speed" value={replayRate} onChange={(event) => { const rate = Number(event.target.value); setReplayRate(rate); if (videoRef.current) videoRef.current.playbackRate = rate; else replayCommand('replayRate', rate) }}>{[0.5, 1, 5].map((rate) => <option key={rate} value={rate}>{rate}×</option>)}</select>
        </div>}
  </>}
  </div>
}

export function MouseDataPage({ mouse, summary, cachedProfile, profilesStatus, timeline, tab, onTabChange }: {
  mouse: string; summary?: MouseSummary; cachedProfile?: AlyxData; profilesStatus: 'loading' | 'ready' | 'failed'
  timeline: TimelineEvent[]; tab: MouseDataTab; onTabChange: (tab: MouseDataTab) => void
}) {
  const [overview, setOverview] = useState<BehaviorOverview | null>(null)
  const [sessions, setSessions] = useState<BehaviorSessionOption[]>([])
  const [sessionsLoaded, setSessionsLoaded] = useState(false)
  const [sessionsMouse, setSessionsMouse] = useState('')
  const [sessionsError, setSessionsError] = useState(false)
  const [alyx, setAlyx] = useState<AlyxData | null>(null)
  const [vftList, setVftList] = useState<AlyxData | null>(null)
  const [alyxTracking, setAlyxTracking] = useState<AlyxData | null>(null)
  const [alyxProfile, setAlyxProfile] = useState<AlyxData | null>(null)
  const [analysis, setAnalysis] = useState<AnalysisCards | null>(null)
  const [jump, setJump] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const overviewData = summary ? overviewFromSummary(summary) : overview
  const profileData = profilesStatus === 'ready'
    ? { ...(cachedProfile ?? { available: false }),
        np_recordings: summary?.category_counts?.['NP recording'] ?? summary?.ephys_sessions ?? 0,
        np_habituations: summary?.category_counts?.['NP habituation'] ?? 0 }
    : alyxProfile

  useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError(''); setAnalysis(null); setJump(''); setAlyx(null); setVftList(null); setAlyxTracking(null); setAlyxProfile(null); setOverview(null); setSessions([]); setSessionsLoaded(false); setSessionsMouse(''); setSessionsError(false)
    if (!mouse) { setLoading(false); return () => controller.abort() }
    if (summary) { setLoading(false); return () => controller.abort() }
    api.behaviorOverview(mouse, controller.signal)
      .then((nextOverview) => {
        if (controller.signal.aborted) return
        setOverview(nextOverview)
      })
      .catch((reason: Error) => {
        if (!controller.signal.aborted) setError(reason.message)
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [mouse, summary?.mouse])

  useEffect(() => {
    if (!mouse || tab !== 'Mouse overview' || profilesStatus !== 'failed' || alyxProfile) return
    const controller = new AbortController()
    api.alyx(mouse, controller.signal, 'profile').then(setAlyxProfile).catch((reason: Error) => {
      if (!controller.signal.aborted) setAlyxProfile({ available: false, reason: reason.message })
    })
    return () => controller.abort()
  }, [alyxProfile, mouse, profilesStatus, tab])

  useEffect(() => {
    if (!mouse || tab !== 'VFT sessions') return
    const controller = new AbortController()
    setVftList(null)
    api.alyxSessionList(mouse, controller.signal).then(setVftList).catch((reason: Error) => {
      if (!controller.signal.aborted) setVftList({ available: false, reason: reason.message })
    })
    return () => controller.abort()
  }, [mouse, tab])

  useEffect(() => {
    if (!mouse || tab !== 'Arena sessions' || alyx) return
    const controller = new AbortController()
    api.alyx(mouse, controller.signal, 'sessions').then(setAlyx).catch((reason: Error) => {
      if (!controller.signal.aborted) setAlyx({ available: false, reason: reason.message })
    })
    return () => controller.abort()
  }, [alyx, mouse, tab])

  useEffect(() => {
    if (!mouse || tab !== 'Tracking' || alyxTracking) return
    const controller = new AbortController()
    api.alyx(mouse, controller.signal, 'tracking').then(setAlyxTracking).catch((reason: Error) => {
      if (!controller.signal.aborted) setAlyxTracking({ available: false, reason: reason.message })
    })
    return () => controller.abort()
  }, [alyxTracking, mouse, tab])

  useEffect(() => {
    if (!mouse || !['VFT sessions', 'Session viewer'].includes(tab) || (sessionsLoaded && sessionsMouse === mouse)) return
    const controller = new AbortController()
    api.behaviorSessions(mouse, controller.signal).then((items) => {
      if (controller.signal.aborted) return
      setSessions(items)
      setSessionsMouse(mouse)
      setSessionsError(false)
      setSessionsLoaded(true)
    }).catch(() => {
      if (controller.signal.aborted) return
      setSessions([])
      setSessionsMouse(mouse)
      setSessionsError(true)
      setSessionsLoaded(true)
    })
    return () => controller.abort()
  }, [mouse, sessionsLoaded, sessionsMouse, tab])

  useEffect(() => {
    if (!mouse || tab !== 'Behavior analysis' || analysis) return
    const controller = new AbortController(); setLoading(true); setError('')
    api.behaviorAnalysisCards(mouse, controller.signal).then(setAnalysis).catch((reason: Error) => { if (reason.name !== 'AbortError') setError(reason.message) }).finally(() => setLoading(false))
    return () => controller.abort()
  }, [analysis, mouse, tab])

  const openSession = (date: string, version: string) => {
    const match = sessions.find((item) => item.date === date && (
      item.version === version || (Number.isFinite(Number(item.version)) && Number(item.version) === Number(version))
    ))
    if (match) setJump(`${match.date}|${match.version}`)
    onTabChange('Session viewer')
  }
  if (!mouse) return <section className="page mouse-data-page"><div className="empty-state">Select a mouse.</div></section>
  if (error && !overviewData) return <ErrorState error={error} />
  return <section className="page mouse-data-page">
    {loading && !overviewData ? <LoadingState /> : <>
      {tab === 'Mouse overview' && overviewData && <OverviewTab overview={overviewData} alyx={profileData} timeline={timeline.filter((event) => event.mouse === mouse)} />}
      {tab === 'VFT sessions' && (vftList === null ? <LoadingState /> : vftList.available ? <AlyxSessions key={`${mouse}-vft`} rows={vftList.sessions ?? []} onOpenSession={openSession} onLoadDetail={async (id, signal) => {
        const result = await api.alyxSessionDetail(mouse, id, signal)
        if (!result.available || !result.session) throw new Error(result.reason ?? 'Session unavailable.')
        return result.session
      }} onLoadMetrics={async (id, signal) => {
        const result = await api.alyxSessionMetrics(mouse, id, signal)
        if (!result.available || !result.metrics) throw new Error(result.reason ?? 'Metrics unavailable.')
        return result.metrics
      }} /> : <div className="empty-state">{vftList.reason ?? 'Alyx data unavailable.'}</div>)}
      {tab === 'Arena sessions' && (alyx === null ? <LoadingState label="Loading Alyx…" /> : alyx.available ? <AlyxSessions key={`${mouse}-arena`} rows={alyx.arena ?? []} arena /> : <div className="empty-state">{alyx.reason ?? 'Alyx data unavailable.'}</div>)}
      {tab === 'Behavior analysis' && (analysis ? <BehaviorAnalysisCards cards={analysis} /> : <LoadingState label="Preparing behavior analysis…" />)}
      {tab === 'Tracking' && (alyxTracking === null
        ? <LoadingState label="Loading Alyx…" />
        : alyxTracking.tracking_figure
          ? <div className="tracking-plot"><PlotlyFigure figure={alyxTracking.tracking_figure as PlotlyFigureJson} /></div>
          : <div className="empty-state">{alyxTracking.reason ?? 'Tracking unavailable.'}</div>)}
      {tab === 'Session viewer' && <SessionFocus key={mouse} mouse={mouse} options={sessionsMouse === mouse ? sessions : []} initial={jump} sessionsLoading={!sessionsLoaded || sessionsMouse !== mouse} />}
      {tab === 'Session viewer' && sessionsMouse === mouse && sessionsError && <ErrorState error="Unable to load sessions." />}
    </>}
  </section>
}
