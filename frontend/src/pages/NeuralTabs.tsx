/**
 * Population and Units tabs of a recording: responses of the good units around a behavioral event
 * (arrival, first lick, first reward, leaving), split by bout outcome, by region or one unit at a time.
 */
import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import type { NeuralEvent, NeuralUnit, PopulationResponse, RecordingRow, UnitResponse } from '../types'

const DEFAULT_EVENTS: NeuralEvent[] = [
  { key: 'arrival', label: 'Arrival on site' }, { key: 'first_lick', label: 'First lick' },
  { key: 'first_reward', label: 'First reward' }, { key: 'leave', label: 'Leaving the site' },
]

/** Fetch ``load(signal)`` whenever ``key`` changes, keeping the last result of the same recording on screen. */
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
  return { data: state.data, dataKey: state.key, error: state.key === key ? state.error : '', loading: state.key !== key }
}

function EventPicker({ events, value, onChange }: { events: NeuralEvent[]; value: string; onChange: (value: string) => void }) {
  return <div className="rec-segmented light" role="radiogroup" aria-label="Align on">
    {events.map((item) => <button key={item.key} type="button" role="radio" aria-checked={value === item.key} className={value === item.key ? 'on' : ''} onClick={() => onChange(item.key)}>{item.label}</button>)}
  </div>
}

function Figure({ figure, empty }: { figure: unknown; empty: string }) {
  return figure ? <PlotlyFigure figure={figure as PlotlyFigureJson} /> : <div className="empty-state">{empty}</div>
}

const OUTCOME_COLORS: Record<string, string> = { Correct: '#3E9B6E', Error: '#E39B3B', Missed: '#D2504C' }

function TrialCounts({ trials }: { trials: Record<string, number> }) {
  return <span className="neural-trials">{Object.entries(trials).map(([name, count]) =>
    <span key={name}><i style={{ background: OUTCOME_COLORS[name] }} />{name} <b>{count}</b></span>)}</span>
}

export function PopulationView({ row, activity }: { row: RecordingRow; activity?: unknown }) {
  const [event, setEvent] = useState('arrival')
  const key = `${row.id}|${event}`
  const { data, dataKey, error, loading } = useFetch<PopulationResponse>(key, (signal) => api.ephysPopulation(row.mouse, row.date, row.probe, event, signal))
  // While another event loads, keep showing the same recording's previous one.
  const shown = data && dataKey.startsWith(`${row.id}|`) ? data : null
  return <div className="neural-page">
    <div className="neural-toolbar">
      <EventPicker events={shown?.events ?? DEFAULT_EVENTS} value={event} onChange={setEvent} />
      {shown && <TrialCounts trials={shown.trials} />}
      {shown && <span className="neural-note">{shown.good_units} good units · z-score vs the baseline before −0.5 s</span>}
      {loading && shown && <span className="neural-note">Updating…</span>}
    </div>
    {error && <ErrorState error={error} />}
    {!shown && !error && <LoadingState label="Loading spikes and bouts…" />}
    {shown && <>
      <section className="rec-card neural-card">
        <div className="rec-card-head"><h3>Mean response by region</h3><span>Good units, mean ± SEM across units, per bout outcome</span></div>
        <Figure figure={shown.regions_figure} empty="No region has at least 3 good units." />
      </section>
      <section className="rec-card neural-card">
        <div className="rec-card-head"><h3>Every good unit, by depth</h3><span>All bouts with this event · surface at the top</span></div>
        <Figure figure={shown.units_figure} empty="No good unit on this probe." />
      </section>
    </>}
    {activity !== undefined && <section className="rec-card neural-card">
      <div className="rec-card-head"><h3>Activity over the session</h3><span>Good units per channel, normalised per channel</span></div>
      <Figure figure={activity} empty="Good-unit spike clusters are not available for this probe." />
    </section>}
  </div>
}

type SortKey = 'unit_id' | 'region' | 'depth_um' | 'firing_rate' | 'snr' | 'presence_ratio' | 'rp_contamination' | 'amplitude_median'
const COLUMNS: Array<[SortKey, string, (unit: NeuralUnit) => string]> = [
  ['unit_id', 'Unit', (unit) => String(unit.unit_id)],
  ['region', 'Region', (unit) => unit.brain_region ?? '—'],
  ['depth_um', 'Depth', (unit) => unit.depth_um == null ? '—' : `${Math.round(unit.depth_um)} µm`],
  ['firing_rate', 'Rate', (unit) => unit.firing_rate == null ? '—' : `${unit.firing_rate.toFixed(1)} Hz`],
  ['snr', 'SNR', (unit) => unit.snr == null ? '—' : unit.snr.toFixed(1)],
  ['presence_ratio', 'Presence', (unit) => unit.presence_ratio == null ? '—' : unit.presence_ratio.toFixed(2)],
  ['rp_contamination', 'RPV', (unit) => unit.rp_contamination == null ? '—' : unit.rp_contamination.toFixed(2)],
  ['amplitude_median', 'Amp.', (unit) => unit.amplitude_median == null ? '—' : `${Math.round(Math.abs(unit.amplitude_median))} µV`],
]

export function UnitsView({ row }: { row: RecordingRow }) {
  const list = useFetch(row.id, (signal) => api.ephysUnits(row.mouse, row.date, row.probe, signal))
  const [onlyGood, setOnlyGood] = useState(true)
  const [region, setRegion] = useState('all')
  const [sort, setSort] = useState<{ key: SortKey; down: boolean }>({ key: 'depth_um', down: true })
  const [event, setEvent] = useState('arrival')
  const [selected, setSelected] = useState<number | null>(null)
  useEffect(() => { setSelected(null); setRegion('all') }, [row.id])

  const units = useMemo(() => list.dataKey === row.id ? list.data?.units ?? [] : [], [list.data, list.dataKey, row.id])
  const regions = useMemo(() => [...new Set(units.filter((unit) => !onlyGood || unit.bombcell_label === 'good').map((unit) => unit.region ?? 'Unknown'))].sort(), [units, onlyGood])
  const shown = useMemo(() => {
    const value = (unit: NeuralUnit) => sort.key === 'region' ? (unit.region ?? '') : (unit[sort.key] ?? -Infinity)
    return units
      .filter((unit) => (!onlyGood || unit.bombcell_label === 'good') && (region === 'all' || unit.region === region))
      .sort((a, b) => {
        const left = value(a), right = value(b)
        const order = typeof left === 'string' ? left.localeCompare(String(right)) : (left as number) - (right as number)
        return sort.down ? -order : order
      })
  }, [units, onlyGood, region, sort])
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

  if (list.error) return <ErrorState error={list.error} />
  if (!list.data || list.dataKey !== row.id) return <LoadingState label="Loading units…" />
  return <div className="neural-units">
    <section className="rec-card neural-list">
      <div className="neural-list-tools">
        <label><input type="checkbox" checked={onlyGood} onChange={(event) => setOnlyGood(event.target.checked)} /> Good only</label>
        <select value={region} onChange={(event) => setRegion(event.target.value)} aria-label="Region">
          <option value="all">All regions</option>
          {regions.map((name) => <option key={name} value={name}>{name}</option>)}
        </select>
        <span>{shown.length} units · ↑ ↓</span>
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
    {unit ? <UnitDetail row={row} unit={unit} event={event} events={list.data.events ?? DEFAULT_EVENTS} onEvent={setEvent} />
      : <div className="empty-state">No unit matches these filters.</div>}
  </div>
}

function UnitDetail({ row, unit, event, events, onEvent }: { row: RecordingRow; unit: NeuralUnit; event: string; events: NeuralEvent[]; onEvent: (value: string) => void }) {
  const key = `${row.id}|${unit.unit_id}|${event}`
  const { data, error, loading } = useFetch<UnitResponse>(key, (signal) => api.ephysUnit(row.mouse, row.date, row.probe, unit.unit_id, event, signal))
  return <div className="neural-detail">
    <div className="neural-toolbar">
      <h3>Unit {unit.unit_id} <span>{unit.brain_region ?? '—'} · {unit.depth_um == null ? '—' : `${Math.round(unit.depth_um)} µm`} · {unit.bombcell_label}{unit.firing_rate != null ? ` · ${unit.firing_rate.toFixed(1)} Hz` : ''}</span></h3>
      <EventPicker events={events} value={event} onChange={onEvent} />
      {loading && data && <span className="neural-note">Updating…</span>}
    </div>
    {error && <ErrorState error={error} />}
    {!data && !error && <LoadingState label="Loading unit…" />}
    {data && <>
      <div className="neural-detail-row">
        <section className="rec-card neural-card"><div className="rec-card-head"><h3>Waveform</h3><span>Peak channel</span></div><Figure figure={data.waveform_figure} empty="No waveform saved for this unit." /></section>
        <section className="rec-card neural-card"><div className="rec-card-head"><h3>Autocorrelogram</h3><span>±50 ms · red: ±1.5 ms</span></div><Figure figure={data.acg_figure} empty="Not enough spikes." /></section>
      </div>
      <section className="rec-card neural-card"><div className="rec-card-head"><h3>Raster</h3><span>{data.trials} bouts, grouped by outcome</span></div><Figure figure={data.raster_figure} empty="No bout with this event." /></section>
      <section className="rec-card neural-card"><div className="rec-card-head"><h3>Firing rate</h3><span>Mean ± SEM across bouts</span></div><Figure figure={data.psth_figure} empty="No bout with this event." /></section>
    </>}
  </div>
}
