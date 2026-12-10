import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import { MouseSelector } from '../components/MouseSelector'
import type { EphysAnalysis, MouseSummary, RecordingRow, RecordingsAtlas } from '../types'
import { AutoAlignmentCard } from './AutoAlignmentCard'
import { ActivityView, UnitsView } from './NeuralTabs'
import { SessionFocus } from './MouseDataPage'
import type { BehaviorSessionOption } from '../types'
import { AtlasStage, RecordingSummary, ShankStrip, fmtDate } from './RecordingsCatalog'
import type { RecordingTab } from './recordingTabs'

type HistologyMode = 'split' | 'merge' | '0' | '1'
const HISTOLOGY_MODES: Array<[HistologyMode, string]> = [['split', 'C0 | C1'], ['merge', 'Merge'], ['0', 'C0'], ['1', 'C1']]

/** One slice image; keeps a spinner over it until the new slice has arrived. */
function HistologyImage({ src, label }: { src: string; label: string }) {
  const [state, setState] = useState<{ src: string; status: 'loading' | 'ready' | 'error' }>({ src, status: 'loading' })
  const status = state.src === src ? state.status : 'loading'
  return <figure className="histology-figure">
    <figcaption>{label}</figcaption>
    <div className="histology-frame">
      <img src={src} alt={label} onLoad={() => setState({ src, status: 'ready' })} onError={() => setState({ src, status: 'error' })} />
      {status === 'loading' && <span className="histology-loading"><span className="spinner" aria-hidden="true" /> Loading…</span>}
      {status === 'error' && <span className="histology-loading">Unable to load this slice.</span>}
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
  const url = (channel: string) => `/api/mice/${encodeURIComponent(mouse)}/ephys/histology/${index}.png?channel=${channel}`
  const step = (delta: number) => setIndex((value) => Math.max(0, Math.min(info.count - 1, value + delta)))
  return <section className="histology-view">
    <div className="histology-toolbar">
      <span className="histology-count">Slice <strong>{index + 1}</strong> / {info.count}</span>
      <button type="button" className="rec-icon-button" onClick={() => step(-10)} disabled={index <= 0} title="10 slices back">«</button>
      <button type="button" className="rec-icon-button" onClick={() => step(-1)} disabled={index <= 0} title="Previous slice">‹</button>
      <input type="range" min={0} max={info.count - 1} value={index} onChange={(event) => setIndex(Number(event.target.value))} aria-label="Slice" />
      <button type="button" className="rec-icon-button" onClick={() => step(1)} disabled={index >= info.count - 1} title="Next slice">›</button>
      <button type="button" className="rec-icon-button" onClick={() => step(10)} disabled={index >= info.count - 1} title="10 slices forward">»</button>
      {both && <div className="rec-segmented light" role="radiogroup" aria-label="Channels">
        {HISTOLOGY_MODES.map(([value, label]) => <button key={value} type="button" role="radio" aria-checked={mode === value} className={mode === value ? 'on' : ''} onClick={() => setMode(value)}>{label}</button>)}
      </div>}
    </div>
    <div className={`histology-images ${shown === 'split' ? 'two' : 'one'}`}>
      {shown === 'split'
        ? <><HistologyImage src={url('0')} label="Channel 0" /><HistologyImage src={url('1')} label="Channel 1" /></>
        : <HistologyImage src={url(shown)} label={shown === 'merge' ? 'C0 green · C1 magenta' : `Channel ${shown}`} />}
    </div>
  </section>
}

function plot(figure: unknown, empty: string) {
  return figure ? <PlotlyFigure figure={figure as PlotlyFigureJson} /> : <div className="empty-state">{empty}</div>
}

/** Behavior replay, activity and QC all come from the same per-probe analysis request. */
function useAnalysis(row: RecordingRow, needed: boolean, profileMetric: string) {
  const key = `${row.id}|${profileMetric}`
  const [result, setResult] = useState<{ key: string; data: EphysAnalysis | null; error: string }>({ key: '', data: null, error: '' })
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    if (!needed || result.key === key) return
    const controller = new AbortController()
    setLoading(true)
    api.ephysAnalysis(row.mouse, row.date, row.probe, true, controller.signal, profileMetric)
      .then((data) => setResult({ key, data, error: '' }))
      .catch((reason: Error) => { if (reason.name !== 'AbortError') setResult({ key, data: null, error: reason.message }) })
      .finally(() => { if (!controller.signal.aborted) setLoading(false) })
    return () => controller.abort()
  }, [key, needed, profileMetric, result.key, row])
  // While another profile metric loads, keep showing the same recording's previous analysis.
  const sameRecording = result.key.startsWith(`${row.id}|`)
  return { data: sameRecording ? result.data : null, error: result.key === key ? result.error : '', loading: loading || (needed && !sameRecording) }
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
  const [profileMetric, setProfileMetric] = useState('')
  useEffect(() => setProfileMetric(''), [row.id])
  const analysis = useAnalysis(row, tab === 'Quality control', profileMetric)
  const data = analysis.data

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
      <select className="session-header-select" aria-label="Select a recording" value={row.id} onChange={(event) => onPick(event.target.value)}>
        {sameMouse.map((item) => <option key={item.id} value={item.id}>{fmtDate(item.date)} · {item.probe}</option>)}
      </select>
      <button type="button" className="rec-icon-button" onClick={() => onStep(1)} disabled={position.index >= position.total - 1} aria-label="Next recording" title="Next (→)">›</button>
      <ResultsBadge status={row.results} />
    </div>, slot)}

    <div className="rec-detail-body">
      {tab === 'Summary' && <div className="rec-summary-page">
        <AtlasStage atlas={atlas} atlasError={atlasError} rows={rows} selected={row} className="full" />
        <div className="rec-onepage-col">
          <section className="rec-card rec-summary-strip">
            <div className="rec-card-head"><h3>Along the probe</h3><span>tip at the bottom</span></div>
            <ShankStrip row={row} />
          </section>
          <RecordingSummary row={row} only={['insertion', 'alignment']} />
        </div>
        <div className="rec-onepage-col">
          <RecordingSummary row={row} only={['units', 'motion']} />
        </div>
      </div>}

      {tab === 'Alignment' && <div className="rec-align-page">
        {row.auto_alignment.available ? <AutoAlignmentCard row={row} className="onepage" onRowChange={onRowChange} />
          : <section className="rec-card rec-summary-strip">
            <div className="rec-card-head"><h3>Along the probe</h3><span>No auto-alignment has been run for this probe</span></div>
            <ShankStrip row={row} />
          </section>}
      </div>}

      {tab === 'Quality control' && <>
        {analysis.loading && !data && <LoadingState label="Loading electrophysiology analysis…" />}
        {analysis.error && <ErrorState error={analysis.error} />}
      </>}

      {tab === 'Session replay' && <RecordingSessionReplay row={row} />}
      {tab === 'Activity' && <ActivityView row={row} />}
      {tab === 'Units' && <UnitsView row={row} />}

      {data && tab === 'Quality control' && <div className="ephys-page">
        <div className="ephys-two-columns">
          <section><h3>Bombcell classification</h3>{plot(data.quality_figure, 'QC metrics are unavailable for this probe.')}</section>
          <section><h3>QC criterion selectivity</h3>{plot(data.selectivity_figure, 'QC metrics are unavailable for this probe.')}</section>
        </div>
        <h3 className="subplot-heading">RMS over time</h3>
        {data.raw_qc_figure ? <PlotlyFigure figure={data.raw_qc_figure as PlotlyFigureJson} /> : <div className="empty-state">{data.raw_qc_error ?? 'Saved RMS is not available for this probe.'}</div>}
        <div className="profile-heading">
          <h3 className="subplot-heading">Probe profile</h3>
          <select value={data.profile_metric} onChange={(event) => setProfileMetric(event.target.value)}>{data.profile_metrics.map((metric) => <option value={metric} key={metric}>{metric.replaceAll('_', ' ')}</option>)}</select>
        </div>
        {plot(data.profile_figure, 'Channel depths are not available for this probe.')}
      </div>}

      {tab === 'Histology' && <HistologyView mouse={row.mouse} />}
    </div>
  </section>
}
