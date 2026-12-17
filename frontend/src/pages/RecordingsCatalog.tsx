import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent, type MouseEvent as ReactMouseEvent, type ReactNode } from 'react'
import Plot from 'react-plotly.js'
import { Unzoomed, useAppZoom } from '../components/Unzoomed'
import Plotly from 'plotly.js/dist/plotly'
import type { Data, Layout } from 'plotly.js'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import type { AtlasMesh, RecordingRow, RecordingSegment, RecordingsAtlas, RecordingsCatalog as Catalog } from '../types'
import { RecordingPage } from './RecordingPage'
import { FIRST_RECORDING, type RecordingTab } from './recordingTabs'
import './recordings.css'
import { ScrollArea } from '../components/ScrollArea'
export { ScrollArea }

const TARGETS = ['ALM', 'CP', 'ORB'] as const
type Target = typeof TARGETS[number]
const TARGET_LABEL: Record<Target, string> = { ALM: 'ALM (MOs, AP +2.5 / ML ±1.5 mm, r 1 mm)', CP: 'CP', ORB: 'ORB' }
/** Target colours: ALM red, CP blue, ORB green (same as the 3D volumes). */
export const TARGET_RGB: Record<Target, [number, number, number]> = { ALM: [229, 72, 77], CP: [59, 130, 246], ORB: [47, 163, 107] }
/** Colours of the areas added with "+ Areas" (chip, table column and 3D atlas), in the order they were added. */
const AREA_RGB: Array<[number, number, number]> = [[139, 92, 246], [217, 119, 6], [13, 148, 136], [219, 39, 119], [100, 116, 139], [161, 98, 7]]
export const areaRgb = (index: number) => AREA_RGB[index % AREA_RGB.length]
/** Tinted chip / cell colours of an area: light fill, darker text. */
const tint = (rgb: [number, number, number], border = false) => ({
  background: `rgb(${rgb.join(' ')} / 16%)`, color: `rgb(${rgb.map((c) => Math.round(c * 0.62)).join(' ')})`,
  ...(border ? { borderColor: `rgb(${rgb.join(' ')} / 55%)` } : {}),
})

/** All recordings filters (2026-12-14). Areas: every chosen area needs at least `minPerArea` good units. */
type Filters = {
  mouse: string
  areas: Target[]
  /** Other brain areas (layers grouped, see areaOf), each needing `minPerArea` good units too. */
  otherAreas: string[]
  minPerArea: number
  minGood: number | null
  minBouts: number | null
  maxDrift: number | null
  histology: 'all' | 'complete' | 'missing'
  /** Hand-rated alignment confidence; 'unrated' = not rated yet. */
  confidence: 'all' | 'high' | 'medium+' | 'medium' | 'low' | 'unrated'
  syncPass: boolean
  /** probe: each probe is judged alone; session: the probes of a session are judged together and stay side by side. */
  scope: 'probe' | 'session'
}
/** "Good recording" fills these filters: good units and bouts at least this, alignment rated medium or high. */
const GOOD_RECORDING = { good: 100, bouts: 100, confidence: 'medium+' } as const
const NO_FILTERS: Filters = { scope: 'probe', mouse: 'all', areas: [], otherAreas: [], minPerArea: 1, minGood: null, minBouts: null, maxDrift: null, histology: 'all', confidence: 'all', syncPass: false }

/** Allen acronym -> area: cortical layers grouped (MOs5 -> MOs, ORBl2/3 -> ORBl); fibre tracts (lower case) and void dropped. */
function areaOf(acronym: string) {
  if (!acronym || acronym === 'void' || /^[a-z]/.test(acronym)) return null
  const area = acronym.replace(/(1|2\/3|4|5|6a|6b)$/, '')
  return area.length >= 2 ? area : acronym
}

/** Good units per area of one recording. */
function goodByArea(row: RecordingRow) {
  const out: Record<string, number> = {}
  for (const region of row.units.regions ?? []) {
    const area = areaOf(region.acronym)
    if (area && region.good > 0) out[area] = (out[area] ?? 0) + region.good
  }
  return out
}

const RATING_ORDER = { low: 1, medium: 2, high: 3 } as const

/** Session of a probe: same mouse and day. */
const sessionKey = (row: RecordingRow) => `${row.mouse}|${row.date}`

/**
 * One row standing for all the probes of a session, so filters and sorting judge the session:
 * good units (in total, per target and per area) are summed; drift and sync residual take the worst probe;
 * histology, sync QC and the alignment confidence hold only when every probe has them (the lowest rating).
 */
function combineSession(probes: RecordingRow[], areaGood: Map<string, Record<string, number>>): { row: RecordingRow; areas: Record<string, number> } {
  if (probes.length === 1) return { row: probes[0], areas: areaGood.get(probes[0].id) ?? {} }
  const [first] = probes
  const sum = (values: Array<number | null | undefined>) => values.some((value) => value != null) ? values.reduce<number>((total, value) => total + (value ?? 0), 0) : null
  const max = (values: Array<number | null | undefined>) => { const known = values.filter((value): value is number => value != null); return known.length ? Math.max(...known) : null }
  const targets: Record<string, number | null> = {}
  for (const probe of probes) for (const [target, value] of Object.entries(probe.units.targets)) targets[target] = (targets[target] ?? 0) + (value ?? 0)
  const areas: Record<string, number> = {}
  for (const probe of probes) for (const [area, value] of Object.entries(areaGood.get(probe.id) ?? {})) areas[area] = (areas[area] ?? 0) + value
  const ratings = probes.map((probe) => probe.alignment?.confidence)
  const confidence = ratings.every(Boolean) ? ratings.reduce((low, value) => RATING_ORDER[value!] < RATING_ORDER[low!] ? value : low) : undefined
  const row: RecordingRow = {
    ...first,
    id: sessionKey(first),
    duration_min: max(probes.map((probe) => probe.duration_min)),
    sorted_at: probes.map((probe) => probe.sorted_at ?? '').sort().pop() || null,
    histology: { ...first.histology, has_xyz_picks: probes.every((probe) => probe.histology.has_xyz_picks), has_channel_locations: probes.every((probe) => probe.histology.has_channel_locations) },
    units: { ...first.units, good: sum(probes.map((probe) => probe.units.good)), total: sum(probes.map((probe) => probe.units.total)), targets },
    behavior: probes.find((probe) => probe.behavior)?.behavior ?? first.behavior,
    motion: { ...first.motion, drift_um: max(probes.map((probe) => probe.motion.drift_um)) },
    sync: { ...first.sync, available: probes.every((probe) => probe.sync.available), qc_pass: probes.every((probe) => probe.sync.qc_pass), residual_ms: max(probes.map((probe) => probe.sync.residual_ms)) },
    geometry: first.geometry ? { ...first.geometry, depth_mm: max(probes.map((probe) => probe.geometry?.depth_mm)) ?? first.geometry.depth_mm, theta_deg: max(probes.map((probe) => probe.geometry?.theta_deg)) ?? first.geometry.theta_deg } : first.geometry,
    alignment: first.alignment ? { ...first.alignment, confidence } : first.alignment,
  }
  return { row, areas }
}

function passes(row: RecordingRow, filters: Filters, areaGood: Record<string, number>) {
  const u = row.units
  if (filters.otherAreas.some((area) => (areaGood[area] ?? 0) < filters.minPerArea)) return false
  if (filters.mouse !== 'all' && row.mouse !== filters.mouse) return false
  if (filters.areas.some((area) => (u.targets[area] ?? 0) < filters.minPerArea)) return false
  if (filters.minGood !== null && (u.good ?? 0) < filters.minGood) return false
  if (filters.minBouts !== null && (row.behavior?.correct_bouts ?? 0) < filters.minBouts) return false
  if (filters.maxDrift !== null && (row.motion.drift_um == null || row.motion.drift_um > filters.maxDrift)) return false
  const histology = Boolean(row.histology.has_xyz_picks) && Boolean(row.histology.has_channel_locations)
  if (filters.histology === 'complete' && !histology) return false
  if (filters.histology === 'missing' && histology) return false
  const rating = row.alignment?.confidence ?? 'unrated'
  if (filters.confidence === 'medium+' ? rating !== 'medium' && rating !== 'high' : filters.confidence !== 'all' && rating !== filters.confidence) return false
  if (filters.syncPass && !(row.sync.available && row.sync.qc_pass)) return false
  return true
}

/** A small number box: empty means no limit. */
function NumberFilter({ label, value, onChange, unit, hint }: { label: string; value: number | null; onChange: (value: number | null) => void; unit?: string; hint: string }) {
  return <label className={`rec-filter-num ${value !== null ? 'on' : ''}`} title={hint}>
    <span>{label}</span>
    <input type="number" min={0} inputMode="numeric" value={value ?? ''} placeholder="any" aria-label={hint}
      onWheel={(event) => event.currentTarget.blur()}
      onChange={(event) => onChange(event.target.value === '' ? null : Math.max(0, Number(event.target.value)))} />
    {unit && <small>{unit}</small>}
  </label>
}

/** "+ Areas" picker: every area with good units somewhere, most recorded first; chosen ones show as removable chips. */
function AreaPicker({ areas, chosen, onChange }: { areas: Array<{ area: string; recordings: number }>; chosen: string[]; onChange: (value: string[]) => void }) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!open) return
    const close = (event: MouseEvent) => { if (!box.current?.contains(event.target as Node)) setOpen(false) }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [open])
  const needle = query.trim().toLowerCase()
  const toggle = (area: string) => onChange(chosen.includes(area) ? chosen.filter((item) => item !== area) : [...chosen, area])
  return <div className="rec-area-picker" ref={box}>
    {chosen.map((area, index) => <button key={area} type="button" className="active" title={`Remove ${area}`} style={tint(areaRgb(index), true)} onClick={() => toggle(area)}>{area}<b aria-hidden="true">×</b></button>)}
    <button type="button" className="rec-area-add" aria-expanded={open} onClick={() => setOpen((value) => !value)}>+ Areas</button>
    {open && <div className="rec-area-menu" role="dialog" aria-label="Other areas">
      <input autoFocus value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Find an area…" aria-label="Find an area" />
      <div className="rec-area-list">
        {areas.filter((item) => !needle || item.area.toLowerCase().includes(needle)).map((item) => <label key={item.area}>
          <input type="checkbox" checked={chosen.includes(item.area)} onChange={() => toggle(item.area)} />
          <span>{item.area}</span><small>{item.recordings} rec.</small>
        </label>)}
      </div>
    </div>}
  </div>
}

/** A segmented choice: the first option means no filter. */
function ChoiceFilter<T extends string>({ label, value, options, onChange }: { label: string; value: T; options: Array<[T, string]>; onChange: (value: T) => void }) {
  return <div className={`rec-filter-choice ${value !== options[0][0] ? 'on' : ''}`} role="group" aria-label={label}>
    <span>{label}</span>
    {options.map(([key, text]) => <button key={key} type="button" className={value === key ? 'active' : ''} aria-pressed={value === key} onClick={() => onChange(key)}>{text}</button>)}
  </div>
}

/** Sorted units at which the Good units bar reaches the full cell width. */
const UNITS_FULL_BAR = 1000

type SortKey = `area:${string}` | 'recording' | 'duration' | 'bouts' | 'alignment' | 'good' | 'ALM' | 'CP' | 'ORB' | 'drift' | 'sorted' | 'offset' | 'confidence' | 'histology' | 'sync' | 'depth' | 'theta' | 'rating' | 'uptodate'

/** Up to date = sorted again with the corrected pipeline (results in ephys/); everything else is still to do. */
const UP_TO_DATE_HELP: Record<string, string> = {
  reprocessed: 'Reprocessed with the corrected pipeline',
  original: 'Original sorting (before Sep 17), not reprocessed yet',
  outdated: 'Sorted with the unfiltered-analyzer bug: units, depths, waveforms and Bombcell labels are wrong until reprocessed',
  missing: 'No spike-sorting results',
}
type View = '3d' | 'coronal' | 'top'

export const fmtDate = (value: string) => new Date(`${value}T00:00:00`).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
export const signed = (value: number, digits = 2) => `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(digits)}`
export const dash = '—'

export function driftLevel(value: number | null | undefined) {
  if (value === null || value === undefined) return 'na'
  return value < 50 ? 'ok' : value < 100 ? 'warn' : 'bad'
}
/** Auto-alignment confidence (mean p(good)): ≥ 0.7 solid, 0.5–0.7 check, < 0.5 doubtful. */
export const confidenceLevel = (value: number | null | undefined) => value == null ? 'na' : value >= 0.7 ? 'ok' : value >= 0.5 ? 'warn' : 'bad'
export function offsetLevel(value: number | null | undefined) {
  if (value === null || value === undefined) return 'na'
  const size = Math.abs(value)
  return size < 150 ? 'ok' : size < 600 ? 'warn' : 'bad'
}

function sortValue(row: RecordingRow, key: SortKey, areas: Record<string, number> = {}): number | string | null {
  if (key.startsWith('area:')) return areas[key.slice(5)] ?? 0
  switch (key) {
    case 'recording': return `${row.date}|${row.mouse}|${row.probe}`
    case 'duration': return row.duration_min
    case 'good': return row.units.good
    case 'bouts': return row.behavior?.correct_bouts ?? null
    case 'ALM': case 'CP': case 'ORB': return row.units.targets[key] ?? null
    case 'drift': return row.motion.drift_um ?? null
    case 'sorted': return row.sorted_at ? Date.parse(row.sorted_at) : null
    case 'offset': return row.alignment?.delta_um == null ? null : Math.abs(row.alignment.delta_um)
    case 'sync': return row.sync.residual_ms ?? null
    case 'confidence': return row.auto_alignment.p_good ?? null
    case 'histology': return Number(Boolean(row.histology.has_xyz_picks)) + Number(Boolean(row.histology.has_channel_locations))
    case 'depth': return row.geometry?.depth_mm ?? null
    case 'theta': return row.geometry?.theta_deg ?? null
    case 'alignment': return row.alignment?.used ?? 'manual'
    case 'rating': return row.alignment?.confidence ? { high: 3, medium: 2, low: 1 }[row.alignment.confidence] : null
    case 'uptodate': return row.results ? Number(row.results === 'reprocessed') : null
  }
  return null
}

/* ---------------------------------------------------------------- table scroll area */

/* ---------------------------------------------------------------- 3D atlas view */

/** Label of the alignment a recording's track comes from: manual, manual with its shift, or auto. */
export function alignmentLabel(row: RecordingRow) {
  if (row.alignment?.used === 'auto') return 'auto'
  const shift = row.alignment?.manual_shift_um
  return shift ? `manual, shift ${signed(shift, 0)} µm` : 'manual'
}

/** Track drawn for a recording: the alignment in use (manual, shifted manual or auto), as the catalog row carries it. */
function trackOf(row: RecordingRow) {
  const ends = row.geometry ? [row.geometry.entry_ccf, row.geometry.tip_ccf]
    : row.shank_ccf.length > 1 ? [row.shank_ccf[row.shank_ccf.length - 1], row.shank_ccf[0]] : null
  if (!ends) return null
  return { entry: ends[0], tip: ends[1], shank: row.shank_ccf, regions: row.shank_regions, colors: row.shank_colors }
}

/** The track cut at the brain surface: drawn from the entry point (cross) to the tip, without the channels left outside the brain. */
function surfaceTrack(row: RecordingRow) {
  const track = trackOf(row)
  if (!track) return null
  const surface = row.geometry?.entry_ccf ?? track.entry
  const axis = [0, 1, 2].map((k) => track.tip[k] - surface[k])
  const norm = Math.hypot(...axis) || 1
  const depth = (point: number[]) => [0, 1, 2].reduce((sum, k) => sum + (point[k] - surface[k]) * axis[k], 0) / norm
  const keep = track.shank.map((point) => depth(point) >= 0)
  return {
    ...track, surface,
    shank: track.shank.filter((_, order) => keep[order]),
    regions: track.regions.length === track.shank.length ? track.regions.filter((_, order) => keep[order]) : track.regions,
    colors: track.colors.length === track.shank.length ? track.colors.filter((_, order) => keep[order]) : track.colors,
  }
}


/** Framing of the 3D brain beside the table: far enough to fit whole in its frame, a little low under the probe band. */
const SIDE_DISTANCE = 1.08, SIDE_LIFT = 0.02

export type ExtraRegion = { mesh: AtlasMesh; color: string }
const NO_EXTRA: ExtraRegion[] = []

export function AtlasScene({ atlas, rows, selected, onSelect, showRegions, extraRegions = NO_EXTRA, distance = 1, lift = 0, spin = false }: {
  atlas: RecordingsAtlas; rows: RecordingRow[]; selected: RecordingRow | null; onSelect: (id: string) => void; showRegions: Record<Target, boolean>
  /** Areas added with "+ Areas", drawn like the targets in their own colour. */
  extraRegions?: ExtraRegion[]
  /** Camera distance factor (1 = the table's side viewer). */
  distance?: number
  /** Camera aim raised by this much (scene units), so the brain sits lower in its frame. */
  lift?: number
  /** Home: the brain turns slowly, each mouse's insertions in its own colour; a drag pauses the turn for a few seconds. */
  spin?: boolean
}) {
  const [graph, setGraph] = useState<HTMLElement | null>(null)
  useEffect(() => {
    if (!spin || !graph) return
    let frame = 0, last = 0, angle = Math.atan2(-1.0, 0.7)
    const radius = 1.46 * distance, height = 0.4 * distance
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick)
      if (now - last < 40) return
      angle += (last ? now - last : 40) / 1000 * 0.2
      last = now
      Plotly.relayout(graph, { 'scene.camera': { eye: { x: radius * Math.cos(angle), y: radius * Math.sin(angle), z: height }, center: { x: 0, y: 0, z: 0.05 }, up: { x: 0, y: 0, z: 1 } } })
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [spin, graph, distance])
  const box = useRef<HTMLDivElement | null>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const zoom = useAppZoom()
  useEffect(() => {
    const element = box.current
    if (!element) return
    const measure = () => setSize({ width: Math.floor(element.clientWidth), height: Math.floor(element.clientHeight) })
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    measure()
    return () => observer.disconnect()
  }, [zoom])

  const data = useMemo(() => {
    const traces: Data[] = []
    const mesh = (item: NonNullable<RecordingsAtlas['brain']>, color: string, opacity: number, hover: boolean): Data => ({
      type: 'mesh3d', x: item.ml, y: item.ap, z: item.dv, i: item.i, j: item.j, k: item.k,
      color, opacity, flatshading: false, name: item.name,
      hoverinfo: hover ? 'name' : 'skip', hovertemplate: hover ? `<b>${item.acronym}</b> · ${item.name}<extra></extra>` : undefined,
      lighting: { ambient: 0.7, diffuse: 0.6, specular: 0.15, roughness: 0.8, fresnel: 0.2 },
      lightposition: { x: 9000, y: -12000, z: 6000 },
    } as Data)
    if (spin) {
      // Home: a glassy brain and every insertion in one colour; nothing else.
      if (atlas.brain) traces.push({
        type: 'mesh3d', x: atlas.brain.ml, y: atlas.brain.ap, z: atlas.brain.dv, i: atlas.brain.i, j: atlas.brain.j, k: atlas.brain.k,
        color: '#bcd0e8', opacity: 0.22, flatshading: false, hoverinfo: 'skip',
        lighting: { ambient: 0.6, diffuse: 0.7, specular: 0.25, roughness: 0.6, fresnel: 0.6 },
        lightposition: { x: 6000, y: -14000, z: 12000 },
      } as Data)
      const x: Array<number | null> = [], y: Array<number | null> = [], z: Array<number | null> = []
      for (const row of rows) {
        const track = surfaceTrack(row)
        if (!track) continue
        for (const point of [track.surface, track.tip]) { x.push(point[2]); y.push(point[0]); z.push(point[1]) }
        x.push(null); y.push(null); z.push(null)
      }
      traces.push({ type: 'scatter3d', mode: 'lines', x, y, z, hoverinfo: 'skip', showlegend: false, line: { color: '#5b9bd5', width: 5 } } as Data)
      return traces
    }
    if (atlas.brain) traces.push(mesh(atlas.brain, '#8a9bb0', 0.09, false))
    for (const target of TARGETS) {
      const region = atlas.regions[target]
      if (region && showRegions[target]) traces.push(mesh(region, region.color, 0.16, true))
    }
    for (const region of extraRegions) traces.push(mesh(region.mesh, region.color, 0.18, true))
    const line = (rowsToDraw: RecordingRow[], color: string, width: number, markers = false) => {
      const x: Array<number | null> = [], y: Array<number | null> = [], z: Array<number | null> = []
      const ids: Array<string | null> = [], text: Array<string | null> = []
      for (const row of rowsToDraw) {
        const track = surfaceTrack(row)
        if (!track) continue
        const label = `<b>${row.mouse}</b> · ${fmtDate(row.date)} · ${row.probe}<br>${row.units.good ?? dash} good units`
        for (const point of [track.surface, track.tip]) { x.push(point[2]); y.push(point[0]); z.push(point[1]); ids.push(row.id); text.push(label) }
        x.push(null); y.push(null); z.push(null); ids.push(null); text.push(null)
      }
      // A cross on the surface point of each line (every third point: surface, tip, gap).
      const size = x.map((_, order) => order % 3 === 0 ? (markers ? 1.6 : 1.2) : 0)
      return { type: 'scatter3d', mode: 'lines+markers', x, y, z, customdata: ids, text, hovertemplate: '%{text}<extra></extra>', line: { color, width },
        marker: { size, color, symbol: 'x', line: { width: 0 } }, showlegend: false } as Data
    }
    // Skull landmarks (flat skull: bregma and lambda are level).
    const landmarks = ([['Bregma', atlas.bregma], ['Lambda', atlas.lambda]] as Array<[string, RecordingsAtlas['bregma'] | undefined]>)
      .filter((item): item is [string, RecordingsAtlas['bregma']] => !!item[1])
    traces.push({
      type: 'scatter3d', mode: 'markers', x: landmarks.map(([, p]) => p.ml), y: landmarks.map(([, p]) => p.ap), z: landmarks.map(([, p]) => p.dv),
      text: landmarks.map(([name]) => name), textposition: 'top center', hovertemplate: '%{text}<extra></extra>', showlegend: false,
      marker: { size: 3, color: '#b7791f', line: { width: 0 } }, textfont: { color: '#b7791f', size: 11, family: 'Inter, system-ui, sans-serif' },
    } as Data)
    const others = rows.filter((row) => row.id !== selected?.id)
    traces.push(line(others.filter((row) => row.mouse !== selected?.mouse), 'rgba(10,14,20,0.62)', 1.4))
    traces.push(line(others.filter((row) => row.mouse === selected?.mouse), 'rgba(10,14,20,0.9)', 1.6, true))
    const track = selected ? surfaceTrack(selected) : null
    if (track && selected) {
      // One trace for the selected probe: the channel track (auto-alignment position when shown) from the tip up to the brain surface, in white.
      const path = [...(track.shank.length > 1 ? track.shank : [track.tip]), track.surface]
      const named = track.regions.length === path.length - 1
      traces.push({
        type: 'scatter3d', mode: 'lines', x: path.map((q) => q[2]), y: path.map((q) => q[0]), z: path.map((q) => q[1]),
        text: named ? [...track.regions, 'surface'] : undefined, line: { color: '#1b2a3a', width: 10 },
        hovertemplate: named ? `<b>%{text}</b> · ${selected.probe}<extra></extra>` : `${selected.probe}<extra></extra>`, showlegend: false,
      } as Data)
      const top = track.surface
      traces.push({
        type: 'scatter3d', mode: 'markers', x: [top[2]], y: [top[0]], z: [top[1]], hoverinfo: 'skip', showlegend: false,
        marker: { size: 3.6, color: '#1b2a3a', symbol: 'x', line: { width: 0 } },
      } as Data)
    }
    return traces
  }, [atlas, rows, selected, showRegions, extraRegions, spin])

  // Fixed axis ranges (brain bounds) so the camera can be aimed at the selected probe in normalized scene units.
  const bounds = useMemo(() => {
    const brain = atlas.brain
    const extent = (values: number[] | undefined, fallback: [number, number]): [number, number] => {
      if (!values?.length) return fallback
      let lo = Infinity, hi = -Infinity
      for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v }
      return [lo, hi]
    }
    return { x: extent(brain?.ml, [0, 11400]), y: extent(brain?.ap, [0, 13200]), z: extent(brain?.dv, [0, 8000]) }
  }, [atlas])

  // Same brain-centred view for every probe: the axis ranges are the brain bounds, so (0, 0, 0) is the brain centre.
  const camera = useMemo(() => spin
    ? { center: { x: 0, y: 0, z: 0.05 }, eye: { x: 1.46 * distance * Math.cos(Math.atan2(-1, 0.7)), y: 1.46 * distance * Math.sin(Math.atan2(-1, 0.7)), z: 0.4 * distance }, up: { x: 0, y: 0, z: 1 } }
    : { center: { x: 0, y: 0, z: lift }, eye: { x: 0.7 * distance, y: -1.0 * distance, z: 0.78 * distance }, up: { x: 0, y: 0, z: 1 } }, [distance, lift, spin])

  const layout = useMemo(() => ({
    width: size.width, height: size.height, autosize: false,
    margin: { l: 0, r: 0, t: 0, b: 0 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', showlegend: false,
    // Keyed to the selection: each new probe returns to the same brain-centred view; user rotation is kept while it stays selected.
    uirevision: selected?.id ?? 'none', hoverlabel: { bgcolor: '#ffffff', bordercolor: '#d3d8de', font: { family: 'Inter, system-ui, sans-serif', color: '#16202b', size: 12 } },
    scene: {
      aspectmode: 'data', bgcolor: 'rgba(0,0,0,0)', dragmode: 'turntable',
      xaxis: { visible: false, showbackground: false, range: bounds.x, autorange: false },
      yaxis: { visible: false, showbackground: false, range: bounds.y, autorange: false },
      zaxis: { visible: false, showbackground: false, range: [bounds.z[1], bounds.z[0]], autorange: false },
      camera,
    },
  }) as Partial<Layout>, [size, selected?.id, bounds, camera])

  return <div className="rec-scene" ref={box}>
    {size.width > 0 && <Unzoomed height={size.height}><Plot data={data} layout={layout} config={{ displayModeBar: false, displaylogo: false, scrollZoom: !spin, responsive: false }}
      style={{ width: size.width, height: size.height }}
      onInitialized={(_, element) => setGraph(element as HTMLElement)}
      onClick={(event) => { const id = event.points?.[0]?.customdata; if (typeof id === 'string') onSelect(id) }} /></Unzoomed>}
  </div>
}

/* ---------------------------------------------------------------- coronal section */

/**
 * Wheel to zoom (around the cursor), drag to pan, double-click to reset. Applied to the image and its
 * overlay together, so probes stay on the atlas.
 */
function useZoomPan() {
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 })
  const ref = useRef<HTMLDivElement | null>(null)
  const drag = useRef<{ x: number; y: number; vx: number; vy: number } | null>(null)
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      const box = element.getBoundingClientRect()
      const cx = event.clientX - box.left, cy = event.clientY - box.top
      setView((current) => {
        const scale = Math.min(8, Math.max(1, current.scale * Math.exp(-event.deltaY * 0.0015)))
        if (scale === 1) return { scale: 1, x: 0, y: 0 }
        const k = scale / current.scale
        return { scale, x: cx - (cx - current.x) * k, y: cy - (cy - current.y) * k }
      })
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [])
  const moved = useRef(false)
  const handlers = {
    ref,
    onPointerDown: (event: ReactPointerEvent<HTMLDivElement>) => {
      moved.current = false
      if (view.scale === 1 || event.button !== 0) return
      drag.current = { x: event.clientX, y: event.clientY, vx: view.x, vy: view.y }
    },
    onPointerMove: (event: ReactPointerEvent<HTMLDivElement>) => {
      const start = drag.current
      if (!start) return
      const dx = event.clientX - start.x, dy = event.clientY - start.y
      if (!moved.current && Math.hypot(dx, dy) < 4) return
      if (!moved.current) { moved.current = true; event.currentTarget.setPointerCapture(event.pointerId) }
      setView((current) => ({ ...current, x: start.vx + dx, y: start.vy + dy }))
    },
    onPointerUp: () => { drag.current = null },
    // A drag must not also click the probe it ends on.
    onClickCapture: (event: ReactMouseEvent) => { if (moved.current) { event.stopPropagation(); moved.current = false } },
    onDoubleClick: () => setView({ scale: 1, x: 0, y: 0 }),
  }
  const style = { transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`, transformOrigin: '0 0' }
  return { handlers, style, zoomed: view.scale > 1, reset: () => setView({ scale: 1, x: 0, y: 0 }) }
}

function ZoomBox({ className, children, label }: { className: string; children: ReactNode; label?: ReactNode }) {
  const { handlers, style, zoomed, reset } = useZoomPan()
  return <div className={`${className} rec-zoom ${zoomed ? 'zoomed' : ''}`} {...handlers} title="Scroll to zoom · drag to move · double-click to reset">
    <div className="rec-zoom-layer" style={style}>{children}</div>
    {label}
    {zoomed && <button type="button" className="rec-zoom-reset" onClick={reset} onPointerDown={(event) => event.stopPropagation()}>Reset</button>}
  </div>
}

function CoronalView({ atlas, rows, selected, autoAlign = false }: { atlas: RecordingsAtlas; rows: RecordingRow[]; selected: RecordingRow | null; autoAlign?: boolean }) {
  const resolution = atlas.resolution_um || 25
  const [width, height] = [atlas.shape?.[2] ?? 456, atlas.shape?.[1] ?? 320]
  const frames = atlas.shape?.[0] ?? 528
  const track = selected ? surfaceTrack(selected) : null
  const shank = track ? [...track.shank, track.surface] : selected?.shank_ccf ?? []
  // The section through the middle of the probe (mean AP of its sites): the one that shows it best.
  // With no probe selected: the median section of all the probes.
  const mids = rows.filter((row) => row.geometry).map((row) => (row.geometry!.entry_ccf[0] + row.geometry!.tip_ccf[0]) / 2 / resolution).sort((a, b) => a - b)
  const index = shank.length ? Math.round(shank.reduce((sum, point) => sum + point[0], 0) / shank.length / resolution)
    : mids.length ? Math.round(mids[Math.floor(mids.length / 2)]) : Math.round(frames / 3)
  const apMm = (atlas.bregma.ap - index * resolution) / 1000
  const path = (points: number[][]) => points.map((point, order) => `${order ? 'L' : 'M'}${(point[2] / resolution).toFixed(1)},${(point[1] / resolution).toFixed(1)}`).join(' ')
  const nearby = rows.filter((row) => row.id !== selected?.id && row.geometry && Math.abs((row.geometry.entry_ccf[0] + row.geometry.tip_ccf[0]) / 2 / resolution - index) < 16)
  const names = track?.regions ?? selected?.shank_regions ?? []
  const coronalSrc = `/api/recordings/atlas/coronal/${index}.png?v=flat3`
  const coronalBox = useBrainBox(coronalSrc, width, height)
  return <div className={`rec-coronal ${autoAlign ? 'compact' : ''}`}>
    <ZoomBox key={selected?.id ?? 'none'} className="rec-coronal-stage" >
      <svg viewBox={coronalBox.join(' ')} preserveAspectRatio="xMidYMid meet" role="img" aria-label={`Flat-skull coronal section at AP ${signed(apMm)} mm`}>
        <image href={coronalSrc} x={0} y={0} width={width} height={height} />
        {nearby.map((row) => <line key={row.id} x1={row.geometry!.entry_ccf[2] / resolution} y1={row.geometry!.entry_ccf[1] / resolution} x2={row.geometry!.tip_ccf[2] / resolution} y2={row.geometry!.tip_ccf[1] / resolution} className="rec-coronal-other"><title>{`${row.mouse} · ${row.date} · ${row.probe}`}</title></line>)}
        {shank.slice(1).map((point, order) => {
          const previous = shank[order]
          return <line key={order} x1={previous[2] / resolution} y1={previous[1] / resolution} x2={point[2] / resolution} y2={point[1] / resolution} stroke="#1b2a3a" className="rec-coronal-shank"><title>{names[order + 1]}</title></line>
        })}
        {track && <path d={`M${track.surface[2] / resolution - 3.5},${track.surface[1] / resolution - 3.5}l7,7m0,-7l-7,7`} className="rec-coronal-entry" />}
      </svg>
    </ZoomBox>
    {!autoAlign && <p className="rec-caption">Flat-skull coronal plane (atlas turned 5° nose-up around bregma). Probe projected on it. Other insertions within ±0.4 mm are drawn in grey.</p>}
  </div>
}


/** Bounding box of the drawn (non-transparent) part of an atlas image, in atlas units, padded; cached per image. */
const brainBoxCache = new Map<string, [number, number, number, number]>()
function useBrainBox(src: string, width: number, height: number, pad = 0.05): [number, number, number, number] {
  const [box, setBox] = useState<[number, number, number, number]>(() => brainBoxCache.get(src) ?? [0, 0, width, height])
  useEffect(() => {
    const cached = brainBoxCache.get(src)
    if (cached) { setBox(cached); return }
    let alive = true
    const image = new Image()
    image.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = image.naturalWidth; canvas.height = image.naturalHeight
      const context = canvas.getContext('2d', { willReadFrequently: true })
      if (!context) return
      context.drawImage(image, 0, 0)
      const { data } = context.getImageData(0, 0, canvas.width, canvas.height)
      let [x0, y0, x1, y1] = [canvas.width, canvas.height, -1, -1]
      for (let y = 0; y < canvas.height; y += 2) for (let x = 0; x < canvas.width; x += 2) {
        if (data[(y * canvas.width + x) * 4 + 3] > 20) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y }
      }
      if (x1 < 0) return
      const [sx, sy] = [width / canvas.width, height / canvas.height]
      const [bw, bh] = [(x1 - x0) * sx, (y1 - y0) * sy]
      const padding = Math.max(bw, bh) * pad
      const result: [number, number, number, number] = [x0 * sx - padding, y0 * sy - padding, bw + 2 * padding, bh + 2 * padding]
      brainBoxCache.set(src, result)
      if (alive) setBox(result)
    }
    image.src = src
    return () => { alive = false }
  }, [src, width, height, pad])
  return box
}

/* ---------------------------------------------------------------- top view */

const TOP_SRC = '/api/recordings/atlas/dorsal.png?v=flat3'

/** Flat-skull view from above: dorsal brain map, bregma, lambda and every insertion point (for craniotomies). */
function TopView({ atlas, rows, selected, onSelect }: { atlas: RecordingsAtlas; rows: RecordingRow[]; selected: RecordingRow | null; onSelect?: (id: string) => void }) {
  const resolution = atlas.resolution_um || 25
  const [width, height] = [atlas.shape?.[2] ?? 456, atlas.shape?.[0] ?? 528]
  const at = (point: number[]) => ({ x: point[2] / resolution, y: point[0] / resolution })
  const entries = rows.filter((row) => row.geometry && row.id !== selected?.id)
  const own = selected?.geometry ? at(selected.geometry.entry_ccf) : null
  const landmarks = ([['Bregma', atlas.bregma], ['Lambda', atlas.lambda]] as Array<[string, RecordingsAtlas['bregma'] | undefined]>)
    .filter((item): item is [string, RecordingsAtlas['bregma']] => !!item[1])
  const topBox = useBrainBox(TOP_SRC, width, height, 0.03)
  return <div className="rec-coronal compact rec-top">
    <ZoomBox className="rec-coronal-stage rec-top-stage">
      <svg viewBox={topBox.join(' ')} preserveAspectRatio="xMidYMid meet" role="img" aria-label="Flat-skull dorsal view of the brain">
        <image href={TOP_SRC} x={0} y={0} width={width} height={height} />
        {entries.map((row) => {
          const p = at(row.geometry!.entry_ccf)
          return <circle key={row.id} cx={p.x} cy={p.y} r={4} className={`rec-top-entry ${row.mouse === selected?.mouse ? 'same' : ''}`} onClick={() => onSelect?.(row.id)}>
            <title>{`${row.mouse} · ${row.date} · ${row.probe}\nAP ${signed(row.geometry!.entry.ap)} · ML ${signed(row.geometry!.entry.ml)} mm`}</title>
          </circle>
        })}
        {landmarks.map(([name, p]) => <g key={name} className="rec-top-landmark">
          <path d={`M${p.ml / resolution - 6},${p.ap / resolution}h12M${p.ml / resolution},${p.ap / resolution - 6}v12`} />
        </g>)}
        {own && selected && <circle cx={own.x} cy={own.y} r={6.5} className="rec-top-selected"><title>{`${selected.probe} · AP ${signed(selected.geometry!.entry.ap)} · ML ${signed(selected.geometry!.entry.ml)} mm`}</title></circle>}
      </svg>
    </ZoomBox>
  </div>
}

/* ---------------------------------------------------------------- shank strip */

export function ShankStrip({ row }: { row: RecordingRow }) {
  const proposal = row.auto_alignment.segments ?? []
  const top = Math.max(3840, ...row.segments.map((item) => item.to_um), ...proposal.map((item) => item.to_um))
  const [height, padTop, padBottom] = [330, 22, 22]
  const y = (depth: number) => padTop + (1 - depth / top) * (height - padTop - padBottom)
  const colorOf = new Map(row.segments.map((item) => [item.acronym, item.color]))
  const fr = (value: number | null) => 228 + (Math.log10(Math.max(0.05, value ?? 0.05)) + 1.3) / 3.3 * 90
  const bar = (segments: RecordingSegment[], x: number, label: string) => <g>
    <text x={x + 17} y={12} className="rec-strip-head">{label}</text>
    {segments.length ? segments.map((item, order) => {
      const y1 = y(item.to_um), y2 = y(item.from_um), tall = y2 - y1 > 11
      return <g key={order}>
        <rect x={x} y={y1} width={34} height={Math.max(0.6, y2 - y1)} fill={item.color} className={item.target ? 'target' : ''}><title>{`${item.acronym} · ${item.name}\n${Math.round(item.from_um)}–${Math.round(item.to_um)} µm from tip`}</title></rect>
        {tall && <text x={x + 17} y={(y1 + y2) / 2 + 3} className="rec-strip-label">{item.acronym.length > 6 ? item.acronym.slice(0, 5) + '…' : item.acronym}</text>}
      </g>
    }) : <text x={x + 17} y={height / 2} className="rec-strip-empty" transform={`rotate(-90 ${x + 17} ${height / 2})`}>not available</text>}
  </g>
  const ticks = [0, 1000, 2000, 3000].filter((value) => value <= top)
  return <svg className="rec-strip" viewBox={`0 0 330 ${height}`} role="img" aria-label="Regions and good units along the probe">
    {ticks.map((value) => <g key={value}>
      <line x1={36} x2={326} y1={y(value)} y2={y(value)} className="rec-strip-grid" />
      <text x={32} y={y(value) + 3} className="rec-strip-tick">{value / 1000} mm</text>
    </g>)}
    {bar(row.segments, 44, row.alignment?.used === 'auto' ? 'In use' : 'Histology')}
    {bar(proposal, 92, 'Auto')}
    <text x={273} y={12} className="rec-strip-head">Good units · firing rate</text>
    {[0.1, 1, 10].map((value) => <g key={value}>
      <line x1={fr(value)} x2={fr(value)} y1={padTop} y2={height - padBottom} className="rec-strip-grid" />
      <text x={fr(value)} y={height - 8} className="rec-strip-tick mid">{value} Hz</text>
    </g>)}
    {row.units.good_units.map(([unit, depth, rate, amplitude, region]) => <circle key={unit} cx={fr(rate)} cy={y(depth)} r={amplitude ? Math.min(4.4, 1.8 + Math.abs(amplitude) / 80) : 2.2} fill={colorOf.get(region) ?? '#8a97a5'} className="rec-strip-unit">
      <title>{`Unit ${unit} · ${region}\n${Math.round(depth)} µm · ${rate === null ? '—' : rate.toFixed(2)} Hz${amplitude ? ` · ${Math.round(Math.abs(amplitude))} µV` : ''}`}</title>
    </circle>)}
    {!row.units.good_units.length && <text x={273} y={height / 2} className="rec-strip-empty">No Bombcell units</text>}
  </svg>
}

/* ---------------------------------------------------------------- drift sparkline */

export function DriftTrace({ row }: { row: RecordingRow }) {
  const { time_min: time = [], traces = [], depths_um: depths = [] } = row.motion
  if (!row.motion.available || !time.length) return <p className="rec-caption">No motion estimate for this recording.</p>
  const values = traces.flat()
  const low = Math.min(...values), high = Math.max(...values), span = Math.max(high - low, 1)
  const end = time[time.length - 1] || 1
  const path = (trace: number[]) => trace.map((value, order) => `${order ? 'L' : 'M'}${(time[order] / end * 300).toFixed(1)},${(64 - (value - low) / span * 58).toFixed(1)}`).join(' ')
  return <div className="rec-drift">
    <svg viewBox="0 0 300 68" preserveAspectRatio="none" aria-label="Estimated probe motion over time">
      {traces.map((trace, order) => <path key={order} d={path(trace)} style={{ stroke: `hsl(${205 + order * 9} 55% ${62 - order * 3}%)` }}><title>{`${depths[order] ?? ''} µm`}</title></path>)}
    </svg>
    <div className="rec-drift-axis"><span>0</span><span>{Math.round(low)} → {Math.round(high)} µm</span><span>{Math.round(end)} min</span></div>
  </div>
}

/* ---------------------------------------------------------------- shared detail pieces */

export function Fact({ label, value, hint, level }: { label: string; value: string; hint?: string; level?: string }) {
  return <div className="rec-fact" title={hint}><span>{label}</span><strong className={level ? `lvl-${level}` : ''}>{value}</strong></div>
}

/** Dark atlas stage: 3D scene or coronal section. */
export function AtlasStage({ atlas, atlasError, rows, selected, onSelect, className = '', autoAlign = false, fixedView, plain = false, extraRegions }: {
  atlas: RecordingsAtlas | null; atlasError: string; rows: RecordingRow[]; selected: RecordingRow | null; onSelect?: (id: string) => void; className?: string
  extraRegions?: ExtraRegion[]
  /** Show only this view, without the 3D / coronal switch. */
  fixedView?: View
  /** 3D only, every probe drawn at its auto-alignment position (side viewer of the table). */
  autoAlign?: boolean
  /** 3D / coronal / top switch, without region toggles or caption (recording Summary tab). */
  plain?: boolean
}) {
  const [chosenView, setView] = useState<View>('3d')
  const view = fixedView ?? (autoAlign ? '3d' : chosenView)
  const [showRegions, setShowRegions] = useState<Record<Target, boolean>>({ ALM: true, CP: true, ORB: true })
  const current = view
  return <div className={`rec-stage ${className} ${plain ? 'plain' : ''}`}>
    <div className="rec-stage-bar">
      {autoAlign || fixedView ? null : <div className="rec-segmented" role="tablist">
        {((plain ? [['3d', '3D'], ['coronal', 'Coronal'], ['top', 'Top']] : [['3d', '3D atlas'], ['coronal', 'Coronal']]) as Array<[View, string]>).map(([key, label]) =>
          <button key={key} role="tab" aria-selected={current === key} className={current === key ? 'on' : ''} onClick={() => setView(key)}>{label}</button>)}
      </div>}
      {current === '3d' && atlas && !autoAlign && !plain && <div className="rec-region-toggles">{TARGETS.map((target) => atlas.regions[target] && <button key={target} type="button" className={showRegions[target] ? 'on' : ''} onClick={() => setShowRegions((value) => ({ ...value, [target]: !value[target] }))}>
        <i style={{ background: atlas.regions[target].color }} />{target}
      </button>)}</div>}
    </div>
    {atlasError ? <div className="rec-stage-empty">{atlasError}</div>
      : !atlas ? <div className="rec-stage-empty"><span className="spinner" aria-hidden="true" />Loading Allen atlas…</div>
        : current === '3d' ? <AtlasScene atlas={atlas} rows={rows} selected={selected} onSelect={onSelect ?? (() => undefined)} showRegions={showRegions} extraRegions={extraRegions} distance={plain ? 1.2 : SIDE_DISTANCE} lift={plain ? 0 : SIDE_LIFT} />
          : current === 'top' ? <TopView atlas={atlas} rows={rows} selected={selected} onSelect={onSelect} />
            : <CoronalView atlas={atlas} rows={rows} selected={selected} autoAlign={autoAlign || plain} />}
  </div>
}

const isTargetArea = (name: string) => name === 'MOs' || name === 'CP' || name.startsWith('ORB')

/** Areas crossed from brain entry to tip, layers merged (MOs5 + MOs6a -> MOs). */
function traversed(row: RecordingRow) {
  const names: string[] = []
  for (const item of [...row.segments].reverse()) {
    const name = item.acronym.replace(/[0-9/]+[ab]?$/, '')
    if (!name || name === 'void' || name === 'root' || /^[a-z]/.test(name)) continue
    if (names[names.length - 1] !== name) names.push(name)
  }
  return names
}

/** All the per-recording detail cards, shown on the recording page. */
type SummaryPart = 'insertion' | 'units' | 'motion' | 'alignment'

/** Info cards of a recording; ``only`` picks some of them (the summary page splits them over two columns). */
export function RecordingSummary({ row, only }: { row: RecordingRow; only?: SummaryPart[] }) {
  const show = (part: SummaryPart) => !only || only.includes(part)
  const g = row.geometry
  const u = row.units
  const aa = row.auto_alignment
  const sync = row.sync
  const regions = u.regions.filter((item) => item.good > 0).sort((a, b) => b.good - a.good).slice(0, 9)
  const maxRegion = Math.max(1, ...regions.map((item) => item.good))
  const regionColor = new Map(row.segments.map((item) => [item.acronym, item.color]))
  return <div className="rec-summary-cards">
    {show('insertion') && <section className="rec-card">
      <h3>Insertion</h3>
      <div className="rec-facts">
        <Fact label="Entry AP" value={g ? `${signed(g.entry.ap)} mm` : dash} hint="Brain entry, relative to bregma" />
        <Fact label="Entry ML" value={g ? `${signed(g.entry.ml)} mm` : dash} hint="Brain entry, relative to bregma (+ = right)" />
        <Fact label="Depth in brain" value={g ? `${g.depth_mm.toFixed(2)} mm` : dash} hint="Distance from brain entry to the deepest site" />
        <Fact label="Tip DV" value={g ? `${signed(g.tip.dv)} mm` : dash} hint="Deepest site, relative to bregma" />
        <Fact label="Angle" value={g ? `${g.theta_deg.toFixed(0)}° · az ${g.phi_deg.toFixed(0)}°` : dash} hint="Flat skull (bregma and lambda level): tilt from vertical, and azimuth from the bregma → lambda axis (0° towards lambda, +90° left, −90° right)" />
        <Fact label="Histology" value={row.histology.aligned ? 'IBL aligned' : 'Brainreg only'} hint={row.histology.aligned_at ? `Last alignment ${row.histology.aligned_at}` : undefined} level={row.histology.aligned ? 'ok' : 'warn'} />
      </div>
    </section>}
    {show('units') && <section className="rec-card">
      <div className="rec-card-head"><h3>Good units by region</h3><span>{u.good ?? dash} good · {u.mua ?? dash} MUA · {u.noise ?? dash} noise</span></div>
      {regions.length ? <div className="rec-region-bars">{regions.map((item) => <div key={item.acronym} className={item.target ? 'target' : ''}>
        <span><i style={{ background: regionColor.get(item.acronym) ?? '#8a97a5' }} />{item.acronym}</span>
        <div><b style={{ width: `${item.good / maxRegion * 100}%` }} /></div>
        <strong>{item.good}</strong>
      </div>)}</div> : <p className="rec-caption">No good units for this recording.</p>}
      <div className="rec-facts compact">
        <Fact label="Median FR" value={u.medians.firing_rate != null ? `${u.medians.firing_rate} Hz` : dash} />
        <Fact label="Median amplitude" value={u.medians.amplitude_median != null ? `${Math.round(Math.abs(u.medians.amplitude_median))} µV` : dash} />
        <Fact label="Median presence" value={u.medians.presence_ratio != null ? `${Math.round(u.medians.presence_ratio * 100)}%` : dash} />
      </div>
    </section>}
    {show('motion') && <section className="rec-card">
      <div className="rec-card-head"><h3>Motion</h3><span>DREDge displacement per depth window</span></div>
      <DriftTrace row={row} />
      <div className="rec-facts compact">
        <Fact label="Drift (median P1–P99)" value={row.motion.drift_um != null ? `${row.motion.drift_um} µm` : dash} level={driftLevel(row.motion.drift_um)} />
        <Fact label="Drift (worst window)" value={row.motion.drift_max_um != null ? `${row.motion.drift_max_um} µm` : dash} />
        <Fact label="Unit drift (median)" value={u.medians.drift_ptp != null ? `${u.medians.drift_ptp} µm` : dash} />
      </div>
    </section>}
    {show('alignment') && <section className="rec-card">
      <h3>Alignment</h3>
      <div className="rec-facts">
        <Fact label="Δ alignment" value={row.alignment?.delta_um != null ? `${signed(row.alignment.delta_um, 0)} µm` : dash} level={offsetLevel(row.alignment?.delta_um)} hint="Median move of the channels along the track, alignment in use vs the initial manual alignment (+ = towards the surface)" />
        <Fact label="Auto-align offset" value={aa.offset_um != null ? `${signed(aa.offset_um, 0)} µm` : dash} level={offsetLevel(aa.offset_um)} hint="Shift proposed by the auto-alignment relative to the initial manual alignment" />
        <Fact label="Confidence" value={aa.p_good != null ? `${Math.round(aa.p_good * 100)}%` : dash} hint="Mean p(good) of the auto-alignment" />
        <Fact label="Review" value={!aa.available ? dash : aa.review_required ? 'Required' : 'Not needed'} level={!aa.available ? undefined : aa.review_required ? 'warn' : 'ok'} />
        <Fact label="Behavior sync" value={!sync.available ? dash : sync.qc_pass ? 'QC pass' : 'QC fail'} level={!sync.available ? undefined : sync.qc_pass ? 'ok' : 'bad'} hint={sync.qc_reasons?.join(', ')} />
        <Fact label="Sync residual" value={sync.residual_ms != null ? `${sync.residual_ms.toFixed(2)} ms` : dash} hint={sync.residual_p95_ms != null ? `P95 ${sync.residual_p95_ms.toFixed(2)} ms` : undefined} />
        <Fact label="Clock drift" value={sync.drift_ppm != null ? `${sync.drift_ppm.toFixed(1)} ppm` : dash} hint={sync.match_fraction != null ? `${Math.round(sync.match_fraction * 100)}% of events matched` : undefined} />
      </div>
    </section>}
  </div>
}

/* ---------------------------------------------------------------- slim side viewer */

function Viewer({ atlas, atlasError, rows, selected, onSelect, extraRegions }: {
  atlas: RecordingsAtlas | null; atlasError: string; rows: RecordingRow[]; selected: RecordingRow | null; onSelect: (id: string) => void
  extraRegions: ExtraRegion[]
}) {
  const g = selected?.geometry
  return <aside className="rec-viewer twin">
    <div className="rec-viewer-frame">
      <div className="rec-insertion band" title="Histology track (flat skull): depth from the brain surface, angles, and entry point relative to bregma">
        {([
          ['θ', g ? g.theta_deg.toFixed(1) : null, '°'],
          ['φ', g ? g.phi_deg.toFixed(0) : null, '°'],
          ['Depth', g ? String(Math.round(g.depth_mm * 1000)) : null, 'µm'],
          ['AP', g ? signed(g.entry.ap) : null, 'mm'],
          ['ML', g ? signed(g.entry.ml) : null, 'mm'],
          ['DV', g ? signed(g.entry.dv) : null, 'mm'],
        ] as Array<[string, string | null, string]>).map(([name, value, unit]) =>
          <div key={name}><span>{name}</span><b>{value ?? dash}{value && <small>{unit}</small>}</b></div>)}
      </div>
      <AtlasStage atlas={atlas} atlasError={atlasError} rows={rows} selected={selected} onSelect={onSelect} className="half" autoAlign fixedView="3d" extraRegions={extraRegions} />
      <div className="rec-viewer-pair">
        <AtlasStage atlas={atlas} atlasError={atlasError} rows={rows} selected={selected} className="half" autoAlign fixedView="coronal" />
        <AtlasStage atlas={atlas} atlasError={atlasError} rows={rows} selected={selected} onSelect={onSelect} className="half" autoAlign fixedView="top" />
      </div>
    </div>
  </aside>
}

/* ---------------------------------------------------------------- page */

export function RecordingsCatalog({ selectedId, onSelect, openId, onOpenChange, tab, onTab }: {
  selectedId: string; onSelect: (id: string) => void; openId: string | null; onOpenChange: (id: string | null) => void
  /** Section of the open recording, chosen in the top bar. */
  tab: RecordingTab; onTab: (tab: RecordingTab) => void
}) {
  const onOpen = useCallback((row: RecordingRow) => { onSelect(row.id); onOpenChange(row.id) }, [onSelect, onOpenChange])
  const closeDetail = useCallback(() => onOpenChange(null), [onOpenChange])
  const [catalog, setCatalog] = useState<Catalog | null>(null)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const [atlas, setAtlas] = useState<RecordingsAtlas | null>(null)
  const [atlasError, setAtlasError] = useState('')
  const [filters, setFilters] = useState<Filters>(NO_FILTERS)
  const setFilter = <K extends keyof Filters>(key: K, value: Filters[K]) => setFilters((current) => ({ ...current, [key]: value }))
  const [areaMeshes, setAreaMeshes] = useState<Record<string, AtlasMesh | null>>({})
  useEffect(() => {
    const missing = filters.otherAreas.filter((area) => !(area in areaMeshes))
    if (!missing.length) return
    for (const area of missing) {
      setAreaMeshes((current) => ({ ...current, [area]: null }))
      api.recordingsAtlasRegion(area).then((mesh) => setAreaMeshes((current) => ({ ...current, [area]: mesh }))).catch(() => undefined)
    }
  }, [filters.otherAreas, areaMeshes])
  const extraRegions = useMemo(() => filters.otherAreas.flatMap((area, index) => {
    const mesh = areaMeshes[area]
    return mesh ? [{ mesh, color: `rgb(${areaRgb(index).join(',')})` }] : []
  }), [filters.otherAreas, areaMeshes])
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean }>({ key: 'recording', desc: true })
  // Sorted by an area that was just removed: back to the default order.
  useEffect(() => {
    if (sort.key.startsWith('area:') && !filters.otherAreas.includes(sort.key.slice(5))) setSort({ key: 'recording', desc: true })
  }, [filters.otherAreas, sort.key])
  const rowRefs = useRef(new Map<string, HTMLTableRowElement>())

  useEffect(() => {
    const controller = new AbortController()
    setError('')
    api.recordings(controller.signal).then(setCatalog).catch((reason: Error) => { if (reason.name !== 'AbortError') setError(reason.message) })
    return () => controller.abort()
  }, [reload])
  /** A row recomputed by the server (e.g. after choosing its alignment) replaces the old one. */
  const replaceRow = useCallback((next: RecordingRow) => setCatalog((value) => value && { ...value, items: value.items.map((item) => item.id === next.id ? { ...next, behavior: next.behavior ?? item.behavior } : item) }), [])
  useEffect(() => {
    const controller = new AbortController()
    api.recordingsAtlas(controller.signal).then((value) => value.available ? setAtlas(value) : setAtlasError('Allen atlas meshes are not installed on the server.'))
      .catch((reason: Error) => { if (reason.name !== 'AbortError') setAtlasError(reason.message) })
    return () => controller.abort()
  }, [])

  const items = useMemo(() => catalog?.items ?? [], [catalog])
  const mice = useMemo(() => [...new Set(items.map((row) => row.mouse))].sort(), [items])
  const areaGood = useMemo(() => new Map(items.map((row) => [row.id, goodByArea(row)])), [items])
  /** Areas with good units in at least one recording, most recorded first. */
  const areaList = useMemo(() => {
    const counts = new Map<string, number>()
    areaGood.forEach((areas) => Object.keys(areas).forEach((area) => counts.set(area, (counts.get(area) ?? 0) + 1)))
    return [...counts].map(([area, recordings]) => ({ area, recordings })).sort((a, b) => b.recordings - a.recordings || a.area.localeCompare(b.area))
  }, [areaGood])
  const rows = useMemo(() => {
    const compare = (a: RecordingRow, b: RecordingRow, areasA = areaGood.get(a.id), areasB = areaGood.get(b.id)) => {
      const left = sortValue(a, sort.key, areasA), right = sortValue(b, sort.key, areasB)
      if (left === null && right === null) return 0
      if (left === null) return 1
      if (right === null) return -1
      const order = left < right ? -1 : left > right ? 1 : 0
      return sort.desc ? -order : order
    }
    if (filters.scope === 'probe') return items.filter((row) => passes(row, filters, areaGood.get(row.id) ?? {})).sort((a, b) => compare(a, b))
    // Session: filter and sort the sessions, then list their probes side by side (P00 before P01).
    const groups = new Map<string, RecordingRow[]>()
    for (const row of items) groups.set(sessionKey(row), [...(groups.get(sessionKey(row)) ?? []), row])
    return [...groups.values()]
      .map((probes) => ({ probes: [...probes].sort((a, b) => a.probe.localeCompare(b.probe)), ...combineSession(probes, areaGood) }))
      .filter((group) => passes(group.row, filters, group.areas))
      .sort((a, b) => compare(a.row, b.row, a.areas, b.areas))
      .flatMap((group) => group.probes)
  }, [items, filters, sort, areaGood])
  const goodRecording = filters.minGood === GOOD_RECORDING.good && filters.minBouts === GOOD_RECORDING.bouts && filters.confidence === GOOD_RECORDING.confidence
  const sessions = useMemo(() => new Set(rows.map(sessionKey)).size, [rows])
  /** Probes sharing a session with the row above, drawn as one block in session mode. */
  const continued = useMemo(() => new Set(filters.scope === 'session' ? rows.filter((row, index) => index > 0 && sessionKey(rows[index - 1]) === sessionKey(row)).map((row) => row.id) : []), [rows, filters.scope])
  // No probe is selected until the user picks one.
  const selected = rows.find((row) => row.id === selectedId) ?? null

  useEffect(() => { if (selected) rowRefs.current.get(selected.id)?.scrollIntoView({ block: 'nearest' }) }, [selected])

  const step = useCallback((delta: number) => {
    if (!rows.length) return
    const found = rows.findIndex((row) => row.id === selected?.id)
    onSelect(rows[found < 0 ? 0 : Math.min(rows.length - 1, Math.max(0, found + delta))].id)
  }, [rows, selected, onSelect])
  const onKey = (event: KeyboardEvent) => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') { event.preventDefault(); step(event.key === 'ArrowDown' ? 1 : -1) }
    if (event.key === 'Enter' && selected) onOpen(selected)
  }


  if (error && !catalog) return <ErrorState error={error} retry={() => setReload((value) => value + 1)} />
  if (!catalog) return <LoadingState label="Loading recordings…" />

  const header = (key: SortKey, label: string, numeric = true, hint?: string, extra = '') => <th key={key} className={`${numeric ? 'num' : ''} ${sort.key === key ? 'sorted' : ''} ${extra}`} title={hint}
    aria-sort={sort.key === key ? (sort.desc ? 'descending' : 'ascending') : 'none'}>
    <button type="button" onClick={() => setSort((current) => ({ key, desc: current.key === key ? !current.desc : true }))}>
      {label}<i aria-hidden="true">{sort.key === key ? (sort.desc ? '↓' : '↑') : ''}</i>
    </button>
  </th>

  if (openId === FIRST_RECORDING) {
    const first = rows[0] ?? items[0]
    if (first) queueMicrotask(() => { onSelect(first.id); onOpenChange(first.id) })
    else queueMicrotask(() => onOpenChange(null))
    return <LoadingState label="Loading recording…" />
  }
  const openRow = openId ? rows.find((row) => row.id === openId) ?? items.find((row) => row.id === openId) ?? null : null
  if (openRow) {
    const order = rows.some((row) => row.id === openRow.id) ? rows : items
    const index = order.findIndex((row) => row.id === openRow.id)
    const stepDetail = (delta: number) => {
      const next = order[index + delta]
      if (next) { onSelect(next.id); onOpenChange(next.id) }
    }
    return <RecordingPage row={openRow} rows={items} atlas={atlas} atlasError={atlasError} tab={tab} onTab={onTab} onRowChange={replaceRow}
      onBack={closeDetail} onStep={stepDetail} onPick={(id) => { onSelect(id); onOpenChange(id) }} position={{ index, total: order.length }} />
  }

  return <section className="rec-page">
    <div className="rec-layout">
      <div className="rec-table-card">
        <div className="rec-toolbar rec-filters">
          <div className="rec-filter-row">
            <label className={`rec-mouse-select ${filters.mouse !== 'all' ? 'on' : ''}`}>
              <span>Mouse</span>
              <select value={filters.mouse} onChange={(event) => setFilter('mouse', event.target.value)} aria-label="Filter by mouse">
                <option value="all">All mice ({mice.length})</option>
                {mice.map((mouse) => <option key={mouse} value={mouse}>{mouse} ({items.filter((row) => row.mouse === mouse).length})</option>)}
              </select>
            </label>
            <div className={`rec-filter-areas ${filters.areas.length || filters.otherAreas.length ? 'on' : ''}`} role="group" aria-label="Areas: probes with good units in each chosen area" title="Probes with good units in each chosen area (minimum in the ≥ box); added areas also get a table column and are drawn on the 3D atlas">
              <span>Areas</span>
              {TARGETS.map((target) => {
                const on = filters.areas.includes(target)
                return <button key={target} type="button" className={on ? 'active' : ''} aria-pressed={on}
                  style={on ? { background: `rgb(${TARGET_RGB[target].join(' ')} / 16%)`, borderColor: `rgb(${TARGET_RGB[target].join(' ')} / 55%)`, color: `rgb(${TARGET_RGB[target].map((c) => Math.round(c * 0.62)).join(' ')})` } : undefined}
                  onClick={() => setFilter('areas', on ? filters.areas.filter((area) => area !== target) : [...filters.areas, target])}>
                  <i style={{ background: `rgb(${TARGET_RGB[target].join(' ')})` }} />{target}
                </button>
              })}
              <AreaPicker areas={areaList} chosen={filters.otherAreas} onChange={(value) => setFilter('otherAreas', value)} />
              {filters.areas.length + filters.otherAreas.length > 0 && <label className="rec-filter-min" title="Good units needed in each chosen area">≥
                <input type="number" min={1} value={filters.minPerArea} aria-label="Good units needed in each chosen area"
                  onChange={(event) => setFilter('minPerArea', Math.max(1, Number(event.target.value) || 1))} /></label>}
            </div>
            <button type="button" className={`rec-good-recording ${goodRecording ? 'on' : ''}`} aria-pressed={goodRecording}
              title={`Good recording: fills Good units ≥ ${GOOD_RECORDING.good}, Bouts ≥ ${GOOD_RECORDING.bouts} and Align conf. Medium or High`}
              onClick={() => setFilters((current) => goodRecording
                ? { ...current, minGood: null, minBouts: null, confidence: 'all' }
                : { ...current, minGood: GOOD_RECORDING.good, minBouts: GOOD_RECORDING.bouts, confidence: GOOD_RECORDING.confidence })}>Good recording</button>
            {JSON.stringify(filters) !== JSON.stringify(NO_FILTERS) && <button type="button" className="rec-filter-reset" onClick={() => setFilters(NO_FILTERS)}>Reset</button>}
          </div>
          <div className="rec-filter-row">
            <ChoiceFilter label="Filter by" value={filters.scope} onChange={(value) => setFilter('scope', value)} options={[['probe', 'Probe'], ['session', 'Session']]} />
            <NumberFilter label="Good units ≥" value={filters.minGood} onChange={(value) => setFilter('minGood', value)} hint="Minimum good units on the probe" />
            <NumberFilter label="Bouts ≥" value={filters.minBouts} onChange={(value) => setFilter('minBouts', value)} hint="Minimum correct bouts on the recording day" />
            <NumberFilter label="Drift ≤" value={filters.maxDrift} onChange={(value) => setFilter('maxDrift', value)} unit="µm" hint="Maximum motion drift (recordings without a drift value are hidden)" />
            <label className={`rec-mouse-select rec-conf-select ${filters.confidence !== 'all' ? 'on' : ''}`} title="Alignment confidence, rated in the Alignment tab">
              <span>Align conf.</span>
              <select value={filters.confidence} onChange={(event) => setFilter('confidence', event.target.value as Filters['confidence'])} aria-label="Filter by alignment confidence">
                <option value="all">All</option>
                <option value="high">High</option>
                <option value="medium+">Med. or High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
                <option value="unrated">Not rated</option>
              </select>
            </label>
            <span className="rec-count" title={`${items.length} probes · ${new Set(items.map(sessionKey)).size} sessions in all`}>{rows.length} probe{rows.length === 1 ? '' : 's'} · {sessions} session{sessions === 1 ? '' : 's'}</span>
          </div>
        </div>
        <ScrollArea onKeyDown={onKey} thumbLength={36} className="slim">
          <table className="rec-table">
            <colgroup>
              <col className="w-recording" /><col className="w-good" />
              {TARGETS.map((target) => <col key={target} className="w-target" />)}
              {filters.otherAreas.map((area) => <col key={area} className="w-target w-area" />)}
              <col className="w-drift" /><col className="w-depth" /><col className="w-theta" /><col className="w-confidence" /><col className="w-sync" /><col className="w-bouts" /><col className="w-uptodate" />
            </colgroup>
            <thead><tr>
              {header('recording', 'Recording', false)}
              {header('good', 'Good units', false, 'Good units / all sorted units; bar: good · MUA · noise')}
              {TARGETS.map((target) => header(target, target, true, `Good units in ${TARGET_LABEL[target]}`, 'target-col'))}
              {filters.otherAreas.map((area) => header(`area:${area}`, area, true, `Good units in ${areaMeshes[area]?.name ?? area} (layers grouped)`, 'target-col rec-area-col'))}
              {header('drift', 'Drift', true, 'Motion drift, median P1–P99 range across depth windows')}
              {header('depth', 'Depth (µm)', true, 'Brain surface to the deepest site (histology track)')}
              {header('theta', 'θ °', true, 'Probe angle from vertical, flat skull (bregma and lambda level)')}
              {header('rating', 'Align conf.', false, 'Alignment confidence, rated by hand in the Alignment tab: how coherent histology, decoders, units and RMS are', 'rec-conf-col')}
              {header('sync', 'Δ sync', true, 'Behavior sync residual: gap left between the ephys and behavior sync pulses after the clock conversion (median, ms). Hover a cell for P95 and QC.')}
              {header('bouts', 'Bouts', true, 'Correct bouts (licked and deactivated the site) of the VFT session(s) of the recording day', 'rec-bouts-col')}
              {header('uptodate', 'Up to date', false, 'Green: reprocessed with the corrected pipeline. Orange: not reprocessed yet. Hover a cell for details.')}
            </tr></thead>
            <tbody>
              {rows.map((row) => {
                const u = row.units
                const total = u.total ?? 0
                return <tr key={row.id} ref={(node) => { if (node) rowRefs.current.set(row.id, node); else rowRefs.current.delete(row.id) }}
                  className={`${row.id === selected?.id ? 'selected' : ''} ${continued.has(row.id) ? 'rec-session-cont' : ''}`} onClick={() => onSelect(row.id)} onDoubleClick={() => onOpen(row)}>
                  <td className="rec-id">
                    <div><strong>{row.mouse}</strong><span className="rec-probe">{row.probe.replace('probe', 'P')}</span><small>{fmtDate(row.date)}</small></div>
                  </td>
                  <td className="rec-units">
                    {u.available ? <div className="rec-split" title={`${u.good} good · ${u.mua} MUA · ${u.noise} noise · ${total} units sorted`}>
                      <div className="rec-split-top"><b>{u.good}</b><span>/ {total}</span></div>
                      {/* Bar length ∝ number of sorted units, full width at 1000 or more. */}
                      <div className="rec-split-track">
                        <div className="rec-split-bar" style={{ width: `${Math.max(2, Math.min(1, (total ?? 0) / UNITS_FULL_BAR) * 100)}%` }}>
                          <i className="good" style={{ flexGrow: u.good ?? 0 }} />
                          <i className="mua" style={{ flexGrow: u.mua ?? 0 }} />
                          <i className="noise" style={{ flexGrow: u.noise ?? 0 }} />
                        </div>
                      </div>
                    </div> : <span className="rec-muted">no sorting</span>}
                  </td>
                  {TARGETS.map((target) => {
                    const value = u.targets[target]
                    return <td key={target} className="num rec-heat">
                      {value === null || value === undefined ? <span className="rec-muted">{dash}</span>
                        : <span className={value ? '' : 'zero'} style={value ? { background: `rgb(${TARGET_RGB[target].join(' ')} / 16%)`, color: `rgb(${TARGET_RGB[target].map((c) => Math.round(c * 0.62)).join(' ')})` } : undefined}>{value}</span>}
                    </td>
                  })}
                  {filters.otherAreas.map((area, index) => {
                    const value = areaGood.get(row.id)?.[area] ?? (u.available ? 0 : null)
                    return <td key={area} className="num rec-heat">
                      {value === null ? <span className="rec-muted">{dash}</span>
                        : <span className={value ? '' : 'zero'} style={value ? tint(areaRgb(index)) : undefined}>{value}</span>}
                    </td>
                  })}
                  <td className="num"><span className={`rec-level lvl-${driftLevel(row.motion.drift_um)}`}>{row.motion.drift_um != null ? `${Math.round(row.motion.drift_um)} µm` : dash}</span></td>
                  <td className="num">{row.geometry ? Math.round(row.geometry.depth_mm * 1000) : <span className="rec-muted">{dash}</span>}</td>
                  <td className="num">{row.geometry ? row.geometry.theta_deg.toFixed(1) : <span className="rec-muted">{dash}</span>}</td>
                  <td className="rec-conf-col">{row.alignment?.confidence
                    ? <span className={`rec-conf-tag ${row.alignment.confidence}`} title={[row.alignment.confidence_note, row.alignment.confidence_by && `${row.alignment.confidence_by}${row.alignment.confidence_at ? ` · ${row.alignment.confidence_at.slice(0, 10)}` : ''}`].filter(Boolean).join('\n')}>
                      {row.alignment.confidence === 'high' ? 'High' : row.alignment.confidence === 'medium' ? 'Med.' : 'Low'}{row.alignment.confidence_note ? <i aria-hidden="true">•</i> : null}</span>
                    : <span className="rec-muted" title="Not rated yet">{dash}</span>}</td>
                  <td className="num" title={row.sync.available ? `${row.sync.qc_pass ? 'QC pass' : 'QC fail'}${row.sync.residual_p95_ms != null ? ` · P95 ${row.sync.residual_p95_ms.toFixed(2)} ms` : ''}` : 'No behavior sync'}>
                    {row.sync.residual_ms != null ? `${row.sync.residual_ms.toFixed(2)} ms` : <span className="rec-muted">{dash}</span>}</td>
                  <td className="num rec-bouts-col">{row.behavior?.correct_bouts != null ? <span className="rec-bouts">{row.behavior.correct_bouts}</span> : <span className="rec-muted">{dash}</span>}</td>
                  <td title={UP_TO_DATE_HELP[row.results ?? 'missing']}>
                    <span className={`rec-uptodate ${row.results === 'reprocessed' ? 'yes' : 'no'}`}>{row.results === 'reprocessed' ? 'Yes' : 'No'}</span></td>
                </tr>
              })}
              {!rows.length && <tr><td colSpan={2 + TARGETS.length + filters.otherAreas.length + 7} className="rec-no-rows">No recording matches these filters.</td></tr>}
            </tbody>
          </table>
        </ScrollArea>
        {catalog.errors.length > 0 && <div className="rec-errors" title={catalog.errors.map((item) => `${item.id}: ${item.error}`).join('\n')}>{catalog.errors.length} recording folder(s) could not be read.</div>}
      </div>
      <Viewer atlas={atlas} atlasError={atlasError} rows={rows} selected={selected} onSelect={onSelect} extraRegions={extraRegions} />
    </div>
  </section>
}
