import { useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { MouseSelector } from '../components/MouseSelector'
import type { MouseSummary, RecordingRow, RecordingsAtlas } from '../types'
import { AutoAlignmentCard } from './AutoAlignmentCard'
import { ActivityView, UnitsView } from './NeuralTabs'
import { SessionFocus } from './MouseDataPage'
import type { BehaviorSessionOption } from '../types'
import { ShankStrip, fmtDate } from './RecordingsCatalog'
import type { RecordingTab } from './recordingTabs'

/** Recording picker drawn like the MouseSelector (white menu), instead of a native select. */
function RecordingSelector({ options, selected, onChange }: {
  options: Array<{ value: string, label: string }>
  selected: string
  onChange: (value: string) => void
}) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  useEffect(() => {
    const close = (event: MouseEvent) => { if (!rootRef.current?.contains(event.target as Node)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])
  const current = options.find((option) => option.value === selected)
  return (
    <div className="mouse-selector rec-session-selector" ref={rootRef}>
      <button type="button" className="mouse-selector-trigger" onClick={() => setOpen(!open)} disabled={!options.length} aria-label="Select a recording" aria-expanded={open}>{current?.label ?? 'No recording'}</button>
      {open && <div className="mouse-selector-menu">
        <div className="mouse-selector-options">{options.map((option) => <button type="button" key={option.value} className={option.value === selected ? 'selected' : ''} onClick={() => { onChange(option.value); setOpen(false) }}>{option.label}</button>)}</div>
      </div>}
    </div>
  )
}

type HistologyMode = 'split' | 'merge' | '0' | '1'
const HISTOLOGY_MODES: Array<[HistologyMode, string]> = [['split', 'C0 | C1'], ['merge', 'Merge']]

/**
 * The latest image of ``src`` that finished loading. One request at a time: while one is in flight, a new
 * ``src`` waits and only the newest is fetched next, so a fast slider never piles up requests.
 */
function useLatestImage(src: string) {
  const [shown, setShown] = useState('')
  const wanted = useRef(src)
  const busy = useRef(false)
  wanted.current = src
  useEffect(() => {
    if (!src || busy.current) return
    const load = (target: string) => {
      busy.current = true
      const image = new Image()
      image.onload = image.onerror = () => {
        busy.current = false
        if (image.naturalWidth) setShown(target)
        if (wanted.current && wanted.current !== target) load(wanted.current)
      }
      image.src = target
    }
    load(src)
  }, [src])
  return shown
}

/**
 * One slice: a light preview that follows the slider, and the full-quality image once the slider is
 * released (neighbouring slices are prefetched so ‹ › are instant).
 */
function HistologyImage({ base, index, count, channel, dragging, label }: {
  base: string; index: number; count: number; channel: string; dragging: boolean; label: string
}) {
  const url = (slice: number, preview: boolean) => `${base}/${slice}.png?channel=${channel}${preview ? '&preview=1' : ''}`
  const previewSrc = url(index, true), fullSrc = url(index, false)
  const preview = useLatestImage(previewSrc)
  const full = useLatestImage(dragging ? '' : fullSrc)
  useEffect(() => {
    if (dragging || full !== fullSrc) return
    for (const next of [index + 1, index - 1]) if (next >= 0 && next < count) new Image().src = url(next, false)
  }, [dragging, full, fullSrc, index, count]) // eslint-disable-line react-hooks/exhaustive-deps
  const sharp = !dragging && full === fullSrc
  const waiting = !sharp && preview !== previewSrc
  return <figure className="histology-figure">
    {null}
    <div className="histology-frame">
      {preview && <img src={preview} alt={label} />}
      {sharp && <img src={full} alt={label} />}
      {waiting && <span className="histology-loading"><span className="spinner" aria-hidden="true" /> Loading…</span>}
    </div>
  </figure>
}

/**
 * Native light-sheet slices of the mouse (fiji/brain_C0.tif, brain_C1.tif), cropped to the brain, with one
 * contrast per channel for the whole volume so slices compare. Both channels side by side, merged
 * (C0 green, C1 magenta) or one at a time.
 */
function HistologyView({ mouse }: { mouse: string }) {
  const [info, setInfo] = useState<{ available: boolean; count: number; channels: number[] } | null>(null)
  const [index, setIndex] = useState(0)
  const [mode, setMode] = useState<HistologyMode>('split')
  // While the slider is held, only previews load; the full image comes on release.
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => {
    const controller = new AbortController()
    setInfo(null); setError('')
    api.histology(mouse, controller.signal).then((value) => {
      setInfo(value)
      setIndex(Math.max(0, Math.floor(value.count / 2)))
    }).catch((reason: Error) => { if (reason.name !== 'AbortError') setError(reason.message) })
    return () => controller.abort()
  }, [mouse])
  if (error) return <ErrorState error={error} />
  if (!info) return <LoadingState label="Loading histology…" />
  if (!info.available || !info.count) return <div className="empty-state">No light-sheet histology is available for this mouse.</div>
  const both = info.channels.length === 2
  const shown = both ? mode : String(info.channels[0]) as HistologyMode
  const base = `/api/mice/${encodeURIComponent(mouse)}/ephys/histology`
  const image = (channel: string, label: string) => <HistologyImage key={channel} base={base} index={index} count={info.count} channel={channel} dragging={dragging} label={label} />
  return <section className="histology-view">
    <div className="histology-toolbar">
      <input type="range" min={0} max={info.count - 1} value={index} onChange={(event) => setIndex(Number(event.target.value))} aria-label="Slice"
        onPointerDown={() => setDragging(true)} onPointerUp={() => setDragging(false)} onPointerCancel={() => setDragging(false)} onBlur={() => setDragging(false)} />
      {both && <div className="rec-segmented light" role="radiogroup" aria-label="Channels">
        {HISTOLOGY_MODES.map(([value, label]) => <button key={value} type="button" role="radio" aria-checked={mode === value} className={mode === value ? 'on' : ''} onClick={() => setMode(value)}>{label}</button>)}
      </div>}
    </div>
    <div className={`histology-images ${shown === 'split' ? 'two' : 'one'}`}>
      {shown === 'split'
        ? <>{image('0', '')}{image('1', '')}</>
        : image(shown, '')}
    </div>
  </section>
}

/** The Mouse data session viewer, on the behavior session of this recording's day (the one with ephys). */
function RecordingSessionReplay({ row }: { row: RecordingRow }) {
  const [state, setState] = useState<{ mouse: string; options: BehaviorSessionOption[] | null; error: string }>({ mouse: '', options: null, error: '' })
  useEffect(() => {
    const controller = new AbortController()
    api.behaviorSessions(row.mouse, controller.signal)
      .then((options) => setState({ mouse: row.mouse, options, error: '' }))
      .catch((reason: Error) => { if (reason.name !== 'AbortError') setState({ mouse: row.mouse, options: null, error: reason.message }) })
    return () => controller.abort()
  }, [row.mouse])
  if (state.error && state.mouse === row.mouse) return <ErrorState error={state.error} />
  if (!state.options || state.mouse !== row.mouse) return <LoadingState label="Loading the behavior session…" />
  const sameDay = state.options.filter((option) => option.date === row.date)
  const option = sameDay.find((item) => item.has_ephys) ?? sameDay[sameDay.length - 1]
  if (!option) return <div className="empty-state">No behavior session on {fmtDate(row.date)} for {row.mouse}.</div>
  const key = `${option.date}|${option.version}`
  return <div className="rec-session-replay"><SessionFocus key={`${row.mouse}|${key}`} mouse={row.mouse} options={[option]} initial={key} sessionsLoading={false} /></div>
}

const RESULTS_TEXT: Record<string, [string, string]> = {
  reprocessed: ['reprocessed', 'Spike sorting from the corrected pipeline (ephys/): units, depths, waveforms, Bombcell labels and RMS are reliable.'],
  original: ['sorted before Sep 17', 'Spike sorting from before the unfiltered-analyzer bug: reliable.'],
  outdated: ['outdated sorting', 'Sorted between Sep 17 and the fix: unit channels, depths, waveforms, amplitudes, Bombcell labels and the saved RMS are wrong until this probe is reprocessed. Spike times, raw data, histology and auto-alignment are fine.'],
  missing: ['no sorting', 'No spike-sorting results for this probe.'],
}

function ResultsBadge({ status }: { status?: string }) {
  // Only what needs attention: reprocessed results, or sorting still affected by the analyzer bug.
  if (!status || status === 'original' || !RESULTS_TEXT[status]) return null
  const [label, help] = RESULTS_TEXT[status]
  return <span className={`rec-results-badge ${status}`} title={help}>{status === 'outdated' ? '⚠ ' : ''}{label}</span>
}

export function RecordingPage({ row, rows, atlas, atlasError, tab, onRowChange, onBack, onStep, onPick, position }: {
  row: RecordingRow; rows: RecordingRow[]; atlas: RecordingsAtlas | null; atlasError: string
  tab: RecordingTab; onTab?: (tab: RecordingTab) => void; onRowChange?: (row: RecordingRow) => void; onBack: () => void; onStep: (delta: number) => void; onPick: (id: string) => void
  position: { index: number; total: number }
}) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) return
      if (event.key === 'Escape') onBack()
      if (event.key === 'ArrowLeft') onStep(-1)
      if (event.key === 'ArrowRight') onStep(1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onBack, onStep])

  // The picker lives in the top bar slot (same pattern as the Mouse data session viewer).
  const [slot, setSlot] = useState<HTMLElement | null>(null)
  useEffect(() => { setSlot(document.getElementById('recording-selector-slot')) }, [])
  const byMouse = useMemo(() => {
    const groups = new Map<string, RecordingRow[]>()
    for (const item of [...rows].sort((a, b) => a.mouse.localeCompare(b.mouse) || b.date.localeCompare(a.date) || a.probe.localeCompare(b.probe))) {
      groups.set(item.mouse, [...(groups.get(item.mouse) ?? []), item])
    }
    return groups
  }, [rows])
  const mice = useMemo(() => [...byMouse.keys()].map((mouse) => ({ mouse }) as MouseSummary), [byMouse])
  const sameMouse = byMouse.get(row.mouse) ?? [row]

  return <section className="rec-detail">
    {slot && createPortal(<div className="rec-picker">
      <MouseSelector mice={mice} selected={row.mouse} onChange={(mouse) => { const first = byMouse.get(mouse)?.[0]; if (first) onPick(first.id) }} />
      <button type="button" className="rec-icon-button" onClick={() => onStep(-1)} disabled={position.index <= 0} aria-label="Previous recording" title="Previous (←)">‹</button>
      <RecordingSelector options={sameMouse.map((item) => ({ value: item.id, label: `${fmtDate(item.date)} · ${item.probe}` }))} selected={row.id} onChange={onPick} />
      <button type="button" className="rec-icon-button" onClick={() => onStep(1)} disabled={position.index >= position.total - 1} aria-label="Next recording" title="Next (→)">›</button>
      <ResultsBadge status={row.results} />
    </div>, slot)}

    <div className="rec-detail-body">

      {tab === 'Alignment' && <div className="rec-align-page">
        {row.auto_alignment.available ? <AutoAlignmentCard row={row} className="onepage" onRowChange={onRowChange} />
          : <section className="rec-card rec-summary-strip">
            <div className="rec-card-head"><h3>Along the probe</h3><span>No auto-alignment has been run for this probe</span></div>
            <ShankStrip row={row} />
          </section>}
      </div>}

      {tab === 'Session replay' && <RecordingSessionReplay row={row} />}
      {tab === 'Activity' && <ActivityView row={row} />}
      {tab === 'Units' && <UnitsView row={row} />}

      {tab === 'Histology' && <HistologyView mouse={row.mouse} />}
    </div>
  </section>
}
