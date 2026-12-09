import { useEffect, useMemo, useState } from 'react'
import { createPortal } from 'react-dom'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import { MouseSelector } from '../components/MouseSelector'
import type { EphysAnalysis, MouseSummary, RecordingRow, RecordingsAtlas } from '../types'
import { AutoAlignmentCard } from './AutoAlignmentCard'
import { AtlasStage, RecordingSummary, ShankStrip, fmtDate } from './RecordingsCatalog'
import type { RecordingTab } from './recordingTabs'

function HistologyView({ mouse }: { mouse: string }) {
  const [info, setInfo] = useState<{ available: boolean; count: number; channels: number[] } | null>(null)
  const [index, setIndex] = useState(0)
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
  if (!info.available || !info.count) return <div className="empty-state">No Brainreg histology images are available for this mouse.</div>
  const image = `/api/mice/${encodeURIComponent(mouse)}/ephys/histology/${index}.png`
  return <section className="histology-view">
    <div className="histology-toolbar">
      <label>Native slice <strong>{index + 1} / {info.count}</strong></label>
      <input type="range" min={0} max={info.count - 1} value={index} onChange={(event) => setIndex(Number(event.target.value))} />
      <span>{info.channels.length === 2 ? 'C0 + C1' : `C${info.channels[0]}`}</span>
    </div>
    <img key={image} src={image} loading="eager" onError={() => setError('Unable to load this histology slice.')} alt={`Native histology slice ${index + 1}`} />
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

export function RecordingPage({ row, rows, atlas, atlasError, tab, onRowChange, onBack, onStep, onPick, position }: {
  row: RecordingRow; rows: RecordingRow[]; atlas: RecordingsAtlas | null; atlasError: string
  tab: RecordingTab; onTab?: (tab: RecordingTab) => void; onRowChange?: (row: RecordingRow) => void; onBack: () => void; onStep: (delta: number) => void; onPick: (id: string) => void
  position: { index: number; total: number }
}) {
  const [profileMetric, setProfileMetric] = useState('')
  useEffect(() => setProfileMetric(''), [row.id])
  const analysis = useAnalysis(row, tab === 'Session replay' || tab === 'Activity' || tab === 'Quality control', profileMetric)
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

      {tab !== 'Summary' && tab !== 'Alignment' && tab !== 'Histology' && <>
        {analysis.loading && !data && <LoadingState label="Loading electrophysiology analysis…" />}
        {analysis.error && <ErrorState error={analysis.error} />}
      </>}

      {data && tab === 'Session replay' && <div className="ephys-page">
        {data.replay?.replay_html ? <iframe className="ephys-replay" title="Ephys replay" srcDoc={data.replay.replay_html} sandbox="allow-scripts" /> : <p className="quiet-caption">Position and speed signals are not available for this session.</p>}
        {data.replay && <div className="session-plots">
          <div className="plot-panel timeline"><h3>Behavioral timeline</h3>{data.replay.figures.session_timeline ? <PlotlyFigure figure={data.replay.figures.session_timeline as PlotlyFigureJson} /> : null}</div>
          <div className="plot-panel"><h3>Rewards vs consecutive failures</h3>{data.replay.figures.session_rewards_failures ? <PlotlyFigure figure={data.replay.figures.session_rewards_failures as PlotlyFigureJson} /> : null}</div>
          <div className="plot-panel"><h3>Failure distribution</h3>{data.replay.figures.session_failure_distribution ? <PlotlyFigure figure={data.replay.figures.session_failure_distribution as PlotlyFigureJson} /> : null}</div>
        </div>}
      </div>}

      {data && tab === 'Activity' && <div className="ephys-two-columns activity-row">
        <section><h3>Good-unit activity</h3>{plot(data.activity_figure, 'Good-unit spike clusters are not available for this probe.')}</section>
        <section><h3>Arrival on site</h3>{plot(data.peri_bout_figure, 'Arrival-aligned activity is unavailable for this probe.')}</section>
      </div>}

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
        <h3 className="subplot-heading">Unit explorer <small>({data.units.length} / {data.unit_count})</small></h3>
        <div className="unit-table-wrap"><table><thead><tr>{Object.keys(data.units[0] ?? {}).map((column) => <th key={column}>{column}</th>)}</tr></thead>
          <tbody>{data.units.map((unit, index) => <tr key={index}>{Object.keys(data.units[0] ?? {}).map((column) => <td key={column}>{unit[column] === null ? '—' : String(unit[column])}</td>)}</tr>)}</tbody></table></div>
      </div>}

      {tab === 'Histology' && <HistologyView mouse={row.mouse} />}
    </div>
  </section>
}
