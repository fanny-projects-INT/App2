/**
 * Activity and Units tabs of a recording, aligned on the arrival on site. Each fits on one screen:
 * Activity shows the response by region (correct bouts), the RMS and a raw-data view that opens full screen;
 * Units lists the spikepack units and shows the selected one.
 */
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import type { NeuralUnit, PopulationResponse, RecordingRow, UnitResponse, UnitWaveformResponse } from '../types'

const EVENT = 'arrival'

/** Fetch ``load(signal)`` whenever ``key`` changes; ``dataKey`` says which key the data belongs to. */
function useFetch<T>(key: string, load: (signal: AbortSignal) => Promise<T>) {
  const [state, setState] = useState<{ key: string; data: T | null; error: string }>({ key: '', data: null, error: '' })
  useEffect(() => {
    const controller = new AbortController()
    load(controller.signal)
      .then((data) => setState({ key, data, error: '' }))
      .catch((reason: Error) => { if (reason.name !== 'AbortError') setState({ key, data: null, error: reason.message }) })
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return { data: state.data, dataKey: state.key, error: state.key === key ? state.error : '' }
}

/** A card whose plot fills the card (the page is a fixed grid, nothing scrolls). */
function Panel({ title, note, children, className = '' }: { title: string; note?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`rec-card neural-panel ${className}`}>
    <div className="rec-card-head"><h3>{title}</h3>{note && <span>{note}</span>}</div>
    <div className="neural-panel-body">{children}</div>
  </section>
}

function Fill({ figure, empty }: { figure: unknown; empty: string }) {
  return figure ? <PlotlyFigure figure={figure as PlotlyFigureJson} fill /> : <div className="empty-state">{empty}</div>
}

const OUTCOME_COLORS: Record<string, string> = { Correct: '#3E9B6E', Error: '#E39B3B', Missed: '#D2504C' }

function TrialCounts({ trials }: { trials: Record<string, number> }) {
  return <span className="neural-trials">{Object.entries(trials).map(([name, count]) =>
    <span key={name}><i style={{ background: OUTCOME_COLORS[name] }} />{name} {count}</span>)}</span>
}

export function ActivityView({ row }: { row: RecordingRow }) {
  const population = useFetch<PopulationResponse>(row.id, (signal) => api.ephysPopulation(row.mouse, row.date, row.probe, EVENT, signal))
  const rms = useFetch<{ figure: unknown; units_figure: unknown; units_error: string | null }>(row.id, (signal) => api.ephysRms(row.mouse, row.date, row.probe, signal))
  const shown = population.dataKey === row.id ? population.data : null
  const body = (content: (data: PopulationResponse) => ReactNode) => population.error ? <ErrorState error={population.error} />
    : shown ? content(shown) : <LoadingState label="Loading spikes and bouts…" />
  return <div className="neural-grid">
    <Panel title="Response to the arrival on site" note={shown ? <><TrialCounts trials={{ Correct: shown.trials.Correct ?? 0 }} /> bouts · z-score vs before −0.5 s</> : undefined}>
      {body((data) => <Fill figure={data.regions_figure} empty="No region has at least 3 good units." />)}
    </Panel>
    <Panel title="RMS over time" note="AP band, per channel">
      {rms.error ? <div className="empty-state">{rms.error}</div> : rms.dataKey === row.id && rms.data ? <Fill figure={rms.data.figure} empty="No saved RMS." /> : <LoadingState label="Loading RMS…" />}
    </Panel>
    <RawView row={row} />
    <Panel title="Good units over time" note="rate vs the unit's mean · 30 s bins">
      {rms.error ? <div className="empty-state">{rms.error}</div> : rms.dataKey === row.id && rms.data
        ? <Fill figure={rms.data.units_figure} empty={rms.data.units_error ?? 'No good units.'} /> : <LoadingState label="Loading units…" />}
    </Panel>
  </div>
}

/** Raw AP band (high-passed, destriped), one second at a time, like IBL's viewephys; opens full screen. */
function RawView({ row }: { row: RecordingRow }) {
  const duration = Math.max(1, Math.floor((row.duration_min ?? 60) * 60) - 1)
  const [start, setStart] = useState(() => Math.floor(duration / 2))
  const [large, setLarge] = useState(false)
  useEffect(() => { setStart(Math.floor(duration / 2)); setLarge(false) }, [row.id, duration])
  const go = (value: number) => setStart(Math.max(0, Math.min(duration, value)))
  const note = `${start} – ${start + 1} s · destriped AP band · ±100 µV`
  return <Panel title="Raw data" note={<>{note}<button type="button" className="neural-expand" onClick={() => setLarge(true)} title="Open full screen" aria-label="Open the raw data full screen">⤢</button></>}>
    <RawPicture row={row} start={start} duration={duration} onGo={go} columns={1000} />
    {large && createPortal(<RawOverlay title={`${row.mouse} · ${row.date} · ${row.probe} · ${note}`} onClose={() => setLarge(false)}>
      <RawPicture row={row} start={start} duration={duration} onGo={go} columns={2400} />
    </RawOverlay>, document.body)}
  </Panel>
}

function RawPicture({ row, start, duration, onGo, columns }: { row: RecordingRow; start: number; duration: number; onGo: (value: number) => void; columns: number }) {
  const [draft, setDraft] = useState(start)
  const [state, setState] = useState<{ loading: boolean; error: string }>({ loading: true, error: '' })
  useEffect(() => setDraft(start), [start])
  const src = `/api/mice/${encodeURIComponent(row.mouse)}/ephys/sessions/${row.date}/${encodeURIComponent(row.probe)}/raw.png?t=${start}&w=${columns}`
  useEffect(() => setState({ loading: true, error: '' }), [src])
  return <div className="neural-raw">
    <div className="neural-raw-image">
      {state.error ? <div className="empty-state">{state.error}</div> : <img src={src} alt={`Raw AP band from ${start} s`}
        onLoad={() => setState({ loading: false, error: '' })}
        onError={() => setState({ loading: false, error: 'The raw recording (rec/<probe>/*.ap.cbin) is not available.' })} />}
      {state.loading && !state.error && <span className="neural-raw-loading">Loading…</span>}
      <span className="neural-raw-axis top">surface</span><span className="neural-raw-axis bottom">tip</span>
    </div>
    <div className="neural-raw-controls">
      <button type="button" onClick={() => onGo(start - 1)} disabled={start <= 0} aria-label="One second back">‹</button>
      <input type="range" min={0} max={duration} step={1} value={draft} aria-label="Time in the recording (s)"
        onChange={(event) => setDraft(Number(event.target.value))}
        onPointerUp={() => onGo(draft)} onKeyUp={() => onGo(draft)} />
      <button type="button" onClick={() => onGo(start + 1)} disabled={start >= duration} aria-label="One second forward">›</button>
    </div>
  </div>
}

/** Full-screen layer; Escape or the backdrop closes it (without leaving the recording). */
function RawOverlay({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])
  return <div className="neural-overlay" role="dialog" aria-modal="true" aria-label="Raw data" onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <div className="neural-overlay-box">
      <div className="neural-overlay-head"><strong>Raw data</strong><span>{title}</span><button type="button" onClick={onClose} aria-label="Close">✕</button></div>
      {children}
    </div>
  </div>
}

type SortKey = 'unit_id' | 'region' | 'depth_um' | 'num_spikes' | 'firing_rate' | 'snr' | 'amplitude_median'
const COLUMNS: Array<[SortKey, string, (unit: NeuralUnit) => string]> = [
  ['unit_id', 'Unit', (unit) => String(unit.unit_id)],
  ['region', 'Region', (unit) => unit.brain_region ?? '—'],
  ['depth_um', 'Depth', (unit) => unit.depth_um == null ? '—' : `${Math.round(unit.depth_um)} µm`],
  ['num_spikes', 'Spikes', (unit) => unit.num_spikes == null ? '—' : unit.num_spikes.toLocaleString('en-US')],
  ['firing_rate', 'Rate', (unit) => unit.firing_rate == null ? '—' : `${unit.firing_rate.toFixed(1)} Hz`],
  ['snr', 'SNR', (unit) => unit.snr == null ? '—' : unit.snr.toFixed(1)],
  ['amplitude_median', 'Amp.', (unit) => unit.amplitude_median == null ? '—' : `${Math.round(Math.abs(unit.amplitude_median))} µV`],
]

export function UnitsView({ row }: { row: RecordingRow }) {
  const list = useFetch(row.id, (signal) => api.ephysUnits(row.mouse, row.date, row.probe, signal))
  const [region, setRegion] = useState('all')
  const [sort, setSort] = useState<{ key: SortKey; down: boolean }>({ key: 'depth_um', down: true })
  const [selected, setSelected] = useState<number | null>(null)
  useEffect(() => { setSelected(null); setRegion('all') }, [row.id])

  const units = useMemo(() => list.dataKey === row.id ? list.data?.units ?? [] : [], [list.data, list.dataKey, row.id])
  const regions = useMemo(() => [...new Set(units.map((unit) => unit.region ?? 'Unknown'))].sort(), [units])
  const shown = useMemo(() => {
    const value = (unit: NeuralUnit) => sort.key === 'region' ? (unit.region ?? '') : (unit[sort.key] ?? -Infinity)
    return units
      .filter((unit) => region === 'all' || unit.region === region)
      .sort((a, b) => {
        const left = value(a), right = value(b)
        const order = typeof left === 'string' ? left.localeCompare(String(right)) : (left as number) - (right as number)
        return sort.down ? -order : order
      })
  }, [units, region, sort])
  const current = selected ?? shown[0]?.unit_id ?? null
  const unit = units.find((item) => item.unit_id === current) ?? null
  const step = (delta: number) => {
    const index = shown.findIndex((item) => item.unit_id === current)
    const next = shown[Math.max(0, Math.min(shown.length - 1, index + delta))]
    if (next) setSelected(next.unit_id)
  }
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null
      if (target && (target.tagName === 'INPUT' || target.tagName === 'SELECT' || target.tagName === 'TEXTAREA')) return
      if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); event.stopPropagation(); step(event.key === 'ArrowDown' ? 1 : -1) }
    }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  })
  useEffect(() => { document.querySelector('.neural-table tr.on')?.scrollIntoView({ block: 'nearest' }) }, [current])

  if (list.error) return <ErrorState error={list.error} />
  if (!list.data || list.dataKey !== row.id) return <LoadingState label="Loading units…" />
  return <div className="neural-units">
    <section className="rec-card neural-list">
      <div className="neural-list-tools">
        <select value={region} onChange={(event) => setRegion(event.target.value)} aria-label="Region">
          <option value="all">All regions</option>
          {regions.map((name) => <option key={name} value={name}>{name}</option>)}
        </select>
        <span title="The spikepack keeps the spikes of the good units only (good and non-somatic good)">{shown.length} good units · ↑ ↓</span>
      </div>
      <div className="neural-table">
        <table>
          <thead><tr>{COLUMNS.map(([key, label]) => <th key={key} onClick={() => setSort((value) => ({ key, down: value.key === key ? !value.down : key !== 'region' && key !== 'unit_id' }))} className={sort.key === key ? 'on' : ''}>
            {label}{sort.key === key ? (sort.down ? ' ↓' : ' ↑') : ''}
          </th>)}</tr></thead>
          <tbody>{shown.map((item) => <tr key={item.unit_id} className={item.unit_id === current ? 'on' : ''} onClick={() => setSelected(item.unit_id)}>
            {COLUMNS.map(([key, , format]) => <td key={key}>{key === 'unit_id' ? <><i className={`neural-label ${item.bombcell_label}`} title={item.bombcell_label} />{format(item)}</> : format(item)}</td>)}
          </tr>)}</tbody>
        </table>
      </div>
    </section>
    {unit ? <UnitDetail row={row} unit={unit} /> : <div className="empty-state">No unit in this region.</div>}
  </div>
}

function UnitDetail({ row, unit }: { row: RecordingRow; unit: NeuralUnit }) {
  const key = `${row.id}|${unit.unit_id}`
  const { data, dataKey, error } = useFetch<UnitResponse>(key, (signal) => api.ephysUnit(row.mouse, row.date, row.probe, unit.unit_id, EVENT, signal))
  const shown = dataKey === key ? data : null
  // The raw spikes take a few seconds to read: the mean waveform shows first, then is replaced.
  const rawFetch = useFetch<UnitWaveformResponse>(key, (signal) => api.ephysUnitWaveform(row.mouse, row.date, row.probe, unit.unit_id, signal))
  const raw = rawFetch.dataKey === key ? rawFetch.data : null
  const body = (figure: (value: UnitResponse) => unknown, empty: string) => error ? <ErrorState error={error} />
    : shown ? <Fill figure={figure(shown)} empty={empty} /> : <LoadingState label="Loading unit…" />
  const title = `Unit ${unit.unit_id} · ${unit.brain_region ?? '—'} · ${unit.depth_um == null ? '—' : `${Math.round(unit.depth_um)} µm`}${unit.firing_rate != null ? ` · ${unit.firing_rate.toFixed(1)} Hz` : ''}`
  return <div className="neural-unit-grid">
    <Panel title="Waveform" note={raw ? `${title} · mean and ${raw.raw_spikes} single spikes` : shown ? `${title} · loading single spikes…` : title}>{body((value) => raw?.waveform_figure ?? value.waveform_figure, 'No waveform saved for this unit.')}</Panel>
    <Panel title="Autocorrelogram" note="±50 ms · red: ±1.5 ms">{body((value) => value.acg_figure, 'Not enough spikes.')}</Panel>
    <Panel title="Raster · arrival on site" note={shown ? `Valid bouts · ${shown.valid_trials} · −5 to +5 s` : undefined}>{body((value) => value.raster_figure, 'No bout.')}</Panel>
    <Panel title="Firing rate · arrival on site" note={shown ? `Valid bouts · ${shown.valid_trials} · mean ± SEM` : undefined}>{body((value) => value.psth_figure, 'No bout.')}</Panel>
  </div>
}
