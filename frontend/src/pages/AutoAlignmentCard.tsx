/**
 * Alignment card of the recording page, along the probe from left to right: the histology alignment as
 * traced, the auto-alignment and its p(good), the two region decoders (which read the electrophysiology
 * only), then the alignment in use next to the data it is checked against: saved AP RMS and good units.
 * The plot is drawn at the size of its box, so the card can fill whatever height the page gives it.
 */
import { useEffect, useRef, useState } from 'react'
import { api } from '../api'
import type { AlignmentKind, AlignmentPlacement, AutoAlignmentProfile, CosmosSegment, DecoderProfile, RecordingRow, RecordingSegment, AlignmentConfidence } from '../types'

const PAD_TOP = 34
const PAD_BOTTOM = 30
const AXIS = 40
const GAP = 12
/** Anatomical order of the decoder classes in the stacked plot (outside the brain first). */
const CLASS_ORDER = ['void', 'Isocortex', 'OLF', 'HPF', 'CTXsp', 'CNU', 'TH', 'HY', 'MB', 'HB', 'CB', 'root']

const SHIFT_STEP = 50
const SHIFT_MAX = 3000
const fmtShift = (value: number) => `${value > 0 ? '+' : value < 0 ? '−' : '±'}${Math.abs(Math.round(value))} µm`

/**
 * Preview of the manual alignment moved by ``delta`` µm towards the surface: the channel at depth d now
 * sits where depth d + delta was, so every region moves down by ``delta``. The regions beyond both ends
 * of the probe (``context``, read by the server along the same straight track) slide into view.
 */
function shiftPlacement(placement: AlignmentPlacement, delta: number): AlignmentPlacement {
  if (!delta) return placement
  const all = [...placement.segments, ...placement.cosmos]
  if (!all.length) return placement
  const low = Math.min(...all.map((item) => item.from_um)), high = Math.max(...all.map((item) => item.to_um))
  const move = <T extends { from_um: number; to_um: number }>(items: T[]) => items
    .map((item) => ({ ...item, from_um: Math.max(low, item.from_um - delta), to_um: Math.min(high, item.to_um - delta) }))
    .filter((item) => item.to_um > item.from_um)
  const merge = <T extends { acronym: string; from_um: number; to_um: number }>(items: T[]) => items
    .sort((a, b) => a.from_um - b.from_um)
    .reduce<T[]>((out, item) => {
      const last = out[out.length - 1]
      if (last && last.acronym === item.acronym && item.from_um - last.to_um < 1) last.to_um = Math.max(last.to_um, item.to_um)
      else out.push({ ...item })
      return out
    }, [])
  const context = placement.context
  return {
    ...placement,
    segments: merge(move([...placement.segments, ...(context?.segments ?? [])])),
    cosmos: merge(move([...placement.cosmos, ...(context?.cosmos ?? [])])),
  }
}

function useBoxSize() {
  const ref = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  useEffect(() => {
    const element = ref.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect
      setSize((value) => Math.abs(value.width - width) < 1 && Math.abs(value.height - height) < 1 ? value : { width, height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])
  return [ref, size] as const
}

export function AutoAlignmentCard({ row, className = '', onRowChange }: { row: RecordingRow; className?: string; onRowChange?: (row: RecordingRow) => void }) {
  const [state, setState] = useState<{ id: string; data: AutoAlignmentProfile | null; error: string }>({ id: '', data: null, error: '' })
  const [box, size] = useBoxSize()
  // Reload the profile only when what it draws changes (probe, alignment in use, manual shift),
  // not when another field of the row does (the confidence, for instance).
  const profileKey = `${row.id}|${row.alignment?.used ?? 'manual'}|${row.alignment?.manual_shift_um ?? 0}`
  useEffect(() => {
    if (!row.auto_alignment.available) return
    const controller = new AbortController()
    api.recordingAutoAlignment(row.mouse, row.date, row.probe, controller.signal)
      .then((data) => setState({ id: row.id, data, error: '' }))
      .catch((reason: Error) => { if (reason.name !== 'AbortError') setState({ id: row.id, data: null, error: reason.message }) })
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [profileKey])

  const data = state.id === row.id ? state.data : null
  const error = state.id === row.id ? state.error : ''
  const classes = data ? legendClasses(data) : []
  const savedShift = row.alignment?.manual_shift_um ?? 0
  const [shift, setShift] = useState(savedShift)
  useEffect(() => setShift(savedShift), [row.id, savedShift])
  // The profile's manual column already carries the saved shift: preview only the change not yet applied.
  const shown = data && shift !== savedShift ? { ...data, current: shiftPlacement(data.current, shift - savedShift) } : data
  const used = row.alignment?.used ?? 'manual'
  // The column next to the data: the auto-alignment when it is in use, else the manual one with its
  // shift (previewed live while − / + are pressed, until Apply).
  const inUse = !shown ? null : used === 'auto' && shift === savedShift
    ? { placement: shown.auto, label: 'auto' }
    : { placement: shown.current, label: shift !== savedShift ? `manual ${fmtShift(shift)} · preview` : shift ? `manual ${fmtShift(shift)}` : 'manual' }
  // After a save the new row changes profileKey, which reloads the profile (manual column, decoder scores).
  const onSaved = (next: RecordingRow) => onRowChange?.(next)

  return <section className={`rec-card rec-autoalign ${className}`}>
    <div className="rec-card-head rec-aa-head-row">
      <span />
      <AlignmentChoice row={row} shift={shift} onShift={setShift} onSaved={onSaved} />
    </div>
    <div className="rec-aa-box" ref={box}>
      {!row.auto_alignment.available ? <p className="rec-caption">No auto-alignment has been run for this probe.</p>
        : error ? <p className="rec-caption">{error}</p>
          : !shown ? <p className="rec-caption"><span className="spinner" aria-hidden="true" /> Loading…</p>
            : size.width > 0 && size.height > 0 && <AlignmentPlot data={shown} row={row} inUse={inUse!} width={size.width} height={size.height} />}
    </div>
    {data && <div className="rec-aa-legend">
      {classes.map((item) => <span key={item.acronym}><i style={{ background: item.color }} />{item.acronym === 'void' ? 'outside brain' : item.acronym === 'root' ? 'root (fibres, ventricles)' : item.acronym}</span>)}
    </div>}
  </section>
}

const CONFIDENCE_LEVELS: Array<[AlignmentConfidence, string, string]> = [
  ['low', 'Low', 'The views disagree: regions are uncertain'],
  ['medium', 'Medium', 'Mostly coherent, with a doubtful part'],
  ['high', 'High', 'Histology, decoders, units and RMS agree'],
]

/**
 * Hand rating of how coherent the Alignment tab is for this probe. Saved with the manual / auto choice
 * (auto_alignment/probeXX/alignment_choice.json); clicking the level in use clears it.
 */
function ConfidenceRating({ row, onSaved }: { row: RecordingRow; onSaved: (row: RecordingRow) => void }) {
  const saved = row.alignment?.confidence ?? null
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => setError(''), [row.id])
  const save = (level: AlignmentConfidence | null) => {
    if (saving) return
    setSaving(true); setError('')
    api.setAlignmentConfidence(row.mouse, row.date, row.probe, level)
      .then(onSaved)
      .catch((reason: Error) => setError(reason.message))
      .finally(() => setSaving(false))
  }
  const by = row.alignment?.confidence_by
  const at = row.alignment?.confidence_at?.slice(0, 10)
  return <div className="rec-aa-group">
    {error && <span className="rec-aa-choice-note lvl-bad">{error}</span>}
    <span className="rec-aa-group-label" title={saved && by ? `Rated by ${by}${at ? ` · ${at}` : ''}` : 'How coherent this tab is: histology, decoders, units and RMS'}>Confidence</span>
    <div className="rec-segmented light" role="radiogroup" aria-label="Alignment confidence">
      {CONFIDENCE_LEVELS.map(([level, label, hint]) => <button key={level} type="button" role="radio" aria-checked={saved === level}
        className={`conf-${level} ${saved === level ? 'on' : ''}`} title={saved === level ? 'Click again to clear' : hint} disabled={saving}
        onClick={() => save(saved === level ? null : level)}>{label}</button>)}
    </div>
  </div>
}

/**
 * Which alignment the probe uses downstream (regions, unit counts, 3D track, snippet extraction), and the
 * shift of the manual one along the track, in steps of 50 µm (> 0 towards the surface, like the auto offset).
 * Saved on the NAS next to the proposal (auto_alignment/probeXX/alignment_choice.json).
 */
function AlignmentChoice({ row, shift, onShift, onSaved }: {
  row: RecordingRow; shift: number; onShift: (value: number) => void; onSaved: (row: RecordingRow) => void
}) {
  const [saving, setSaving] = useState<string | null>(null)
  const [error, setError] = useState('')
  useEffect(() => { setError(''); setSaving(null) }, [row.id])
  const used = row.alignment?.used ?? 'manual'
  const savedShift = row.alignment?.manual_shift_um ?? 0
  const save = (choice: AlignmentKind, manualShift: number | undefined, label: string) => {
    if (saving) return
    setSaving(label); setError('')
    api.setAlignmentChoice(row.mouse, row.date, row.probe, choice, manualShift)
      .then(onSaved)
      .catch((reason: Error) => setError(reason.message))
      .finally(() => setSaving(null))
  }
  const choose = (choice: AlignmentKind) => {
    if (choice === used && row.alignment?.choice === choice) return
    save(choice, undefined, choice)
  }
  const step = (delta: number) => onShift(Math.max(-SHIFT_MAX, Math.min(SHIFT_MAX, shift + delta)))
  const pending = shift !== savedShift
  return <div className="rec-aa-choice">
    {error && <span className="rec-aa-choice-note lvl-bad">{error}</span>}
    <ConfidenceRating row={row} onSaved={onSaved} />
    <div className={`rec-aa-group rec-aa-shift ${pending ? 'pending' : ''}`} title="Move the manual alignment along the track (+ = towards the surface, the sign of the auto offset)">
      <span className="rec-aa-group-label">Manual shift</span>
      <div className="rec-segmented light rec-aa-shift-steps">
        <button type="button" onClick={() => step(-SHIFT_STEP)} disabled={!!saving || shift <= -SHIFT_MAX} aria-label="Shift the manual alignment 50 µm deeper">−</button>
        <b>{fmtShift(shift)}</b>
        <button type="button" onClick={() => step(SHIFT_STEP)} disabled={!!saving || shift >= SHIFT_MAX} aria-label="Shift the manual alignment 50 µm towards the surface">+</button>
      </div>
      {/* Always shown (greyed out when nothing is pending) so the buttons never move. */}
      <span className={`rec-aa-shift-actions ${pending ? '' : 'idle'}`}>
        <button type="button" className="apply" onClick={() => save('manual', shift, 'shift')} disabled={!!saving || !pending}>{saving === 'shift' ? 'Saving…' : 'Apply'}</button>
        <button type="button" className="reset" onClick={() => onShift(savedShift)} disabled={!!saving || !pending}>Cancel</button>
      </span>
    </div>
    <div className="rec-segmented light" role="radiogroup" aria-label="Alignment used for this probe">
      {(['manual', 'auto'] as const).map((kind) => <button key={kind} type="button" role="radio" aria-checked={used === kind} className={used === kind ? 'on' : ''} disabled={!!saving} onClick={() => choose(kind)}>
        {saving === kind ? 'Saving…' : kind === 'manual' ? 'Manual' : 'Auto'}
      </button>)}
    </div>
  </div>
}

/** Classes worth a legend entry: those reaching 10% somewhere along the probe. */
function legendClasses(data: AutoAlignmentProfile) {
  const best = new Map<string, { acronym: string; color: string; p: number }>()
  for (const decoder of Object.values(data.decoders)) {
    if (!decoder) continue
    decoder.classes.forEach((item, index) => {
      const p = Math.max(0, ...decoder.stack.map(([, values]) => values[index] ?? 0))
      const known = best.get(item.acronym)
      if (!known || known.p < p) best.set(item.acronym, { ...item, p })
    })
  }
  return CLASS_ORDER.map((name) => best.get(name)).filter((item): item is { acronym: string; color: string; p: number } => !!item && item.p >= 0.1)
}

type Box = { x: number; w: number }

/** Light background colours get dark text. */
function isLight(color: string) {
  const value = /^#([0-9a-f]{6})$/i.exec(color)
  if (!value) return false
  const n = parseInt(value[1], 16)
  return (0.299 * (n >> 16) + 0.587 * ((n >> 8) & 255) + 0.114 * (n & 255)) > 150
}

function AlignmentPlot({ data, row, inUse, width, height }: {
  data: AutoAlignmentProfile; row: RecordingRow; inUse: { placement: AlignmentPlacement; label: string }; width: number; height: number
}) {
  const all = [...data.histology.segments, ...data.auto.segments, ...inUse.placement.segments].map((item) => item.to_um)
  const top = Math.max(3840, ...all)
  const bottom = height - PAD_BOTTOM
  const y = (depth: number) => PAD_TOP + (1 - depth / top) * (bottom - PAD_TOP)
  const { xgb, tf } = data.decoders

  // Column widths: relative weights shared out over the measured width.
  const panels: Array<[string, number]> = [
    ['histology', 1], ['auto', 1], ['pgood', 0.6],
    ...(xgb ? [['xgb', 0.4], ['xgb-all', 1.1]] as Array<[string, number]> : []),
    ...(tf ? [['tf', 0.4], ['tf-all', 1.1]] as Array<[string, number]> : []),
    ['used', 1.15], ['rms', 1.1], ['units', 0.95],
  ]
  const free = width - AXIS - GAP * panels.length
  const total = panels.reduce((sum, [, weight]) => sum + weight, 0)
  const place = new Map<string, Box>()
  let cursor = AXIS + GAP
  for (const [key, weight] of panels) {
    const w = free * weight / total
    place.set(key, { x: cursor, w })
    cursor += w + GAP
  }
  const at = (key: string) => place.get(key)!
  const span = (a: string, b: string) => (at(a).x + at(b).x + at(b).w) / 2
  const ticks = [0, 1000, 2000, 3000, 4000].filter((value) => value <= top)

  /**
   * Allen regions coloured by their major division (Cosmos), the classes the decoders predict, so
   * the four columns compare colour for colour. Fine region names stay written in the bands and a
   * faint line marks each fine boundary.
   */
  const regions = (segments: RecordingSegment[], cosmos: CosmosSegment[], { x, w }: Box) => {
    const chars = Math.max(3, Math.floor(w / 6.2))
    const cosmosAt = (depth: number) => cosmos.find((item) => depth >= item.from_um && depth <= item.to_um)
    return <g>
      {segments.length ? segments.map((item, order) => {
        const y1 = y(item.to_um), y2 = y(item.from_um), tall = y2 - y1 > 12
        const major = cosmosAt((item.from_um + item.to_um) / 2)
        const fill = major?.color ?? item.color
        return <g key={order}>
          <rect x={x} y={y1} width={w} height={Math.max(0.6, y2 - y1)} fill={fill}><title>{`${item.acronym} · ${item.name}${major ? ` (${major.acronym})` : ''}\n${Math.round(item.from_um)}–${Math.round(item.to_um)} µm from tip`}</title></rect>
          {order > 0 && <line x1={x} x2={x + w} y1={y2} y2={y2} className="rec-aa-boundary" />}
          {tall && <text x={x + w / 2} y={(y1 + y2) / 2 + 3.5} className={`rec-aa-label ${isLight(fill) ? 'dark' : ''}`}>{item.acronym.length > chars ? `${item.acronym.slice(0, chars - 1)}…` : item.acronym}</text>}
        </g>
      }) : <text x={x + w / 2} y={(PAD_TOP + bottom) / 2} className="rec-aa-empty">not available</text>}
    </g>
  }

  const prediction = (profile: DecoderProfile, { x, w }: Box) => <g>{profile.segments.map((item, order) => {
    const values = profile.confidence.filter(([depth]) => depth >= item.from_um && depth <= item.to_um).map(([, p]) => p)
    const p = values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0.5
    return <rect key={order} x={x} y={y(item.to_um)} width={w} height={Math.max(0.6, y(item.from_um) - y(item.to_um))} fill={item.color}>
      <title>{`${item.acronym} · confidence ${Math.round(p * 100)}%\n${Math.round(item.from_um)}–${Math.round(item.to_um)} µm`}</title>
    </rect>
  })}</g>

  /** Cumulative probability of every class along the probe (stacked areas, left to right). */
  const stacked = (profile: DecoderProfile, { x, w }: Box) => {
    const order = CLASS_ORDER.map((name) => profile.classes.findIndex((item) => item.acronym === name)).filter((index) => index >= 0)
    profile.classes.forEach((_, index) => { if (!order.includes(index)) order.push(index) })
    const rows = [...profile.stack].sort((a, b) => a[0] - b[0])
    const cumulative = rows.map(([, values]) => {
      let sum = 0
      return order.map((index) => (sum += values[index] ?? 0))
    })
    const px = (value: number) => (x + Math.min(1, value) * w).toFixed(1)
    return <g>
      {order.map((index, layer) => {
        const right = rows.map(([depth], r) => `${px(cumulative[r][layer])},${y(depth).toFixed(1)}`)
        const left = rows.map(([depth], r) => `${px(layer ? cumulative[r][layer - 1] : 0)},${y(depth).toFixed(1)}`).reverse()
        return <polygon key={index} points={[...right, ...left].join(' ')} fill={profile.classes[index].color}><title>{profile.classes[index].acronym}</title></polygon>
      })}
      {[0, 0.5, 1].map((value) => <text key={value} x={x + value * w} y={bottom + 13} className="rec-aa-tick">{value}</text>)}
    </g>
  }

  const pGood = (() => {
    const { x, w } = at('pgood')
    const line = data.p_good_profile.map(([depth, p], order) => `${order ? 'L' : 'M'}${(x + p * w).toFixed(1)},${y(depth).toFixed(1)}`).join(' ')
    return <g>
      {[0, 0.5, 1].map((value) => <g key={value}>
        <line x1={x + value * w} x2={x + value * w} y1={PAD_TOP} y2={bottom} className="rec-aa-grid" />
        <text x={x + value * w} y={bottom + 13} className="rec-aa-tick">{value}</text>
      </g>)}
      {data.p_good_profile.length > 1 && <path d={line} className="rec-aa-line pgood" />}
    </g>
  })()

  const units = (() => {
    const { x, w } = at('units')
    const colorOf = new Map(row.segments.map((item) => [item.acronym, item.color]))
    const fr = (value: number | null) => x + 4 + (Math.log10(Math.max(0.05, value ?? 0.05)) + 1.3) / 3.3 * (w - 8)
    return <g>
      {[0.1, 1, 10].map((value) => <g key={value}>
        <line x1={fr(value)} x2={fr(value)} y1={PAD_TOP} y2={bottom} className="rec-aa-grid" />
        <text x={fr(value)} y={bottom + 13} className="rec-aa-tick">{value}</text>
      </g>)}
      {row.units.good_units.map(([unit, depth, rate, amplitude, region]) => <circle key={unit} cx={fr(rate)} cy={y(depth)} r={amplitude ? Math.min(3.8, 1.6 + Math.abs(amplitude) / 90) : 2} fill={colorOf.get(region) ?? '#8a97a5'} className="rec-strip-unit">
        <title>{`Unit ${unit} · ${region}\n${Math.round(depth)} µm · ${rate === null ? '—' : rate.toFixed(2)} Hz${amplitude ? ` · ${Math.round(Math.abs(amplitude))} µV` : ''}`}</title>
      </circle>)}
      {!row.units.good_units.length && <text x={x + w / 2} y={(PAD_TOP + bottom) / 2} className="rec-aa-empty">no units</text>}
    </g>
  })()

  const rms = (() => {
    const { x, w } = at('rms')
    const map = data.rms
    if (!map) return <text x={x + w / 2} y={(PAD_TOP + bottom) / 2} className="rec-aa-empty">no saved RMS</text>
    const y1 = y(map.to_um), y2 = y(map.from_um)
    return <g>
      <image href={map.image} x={x} y={y1} width={w} height={Math.max(1, y2 - y1)} preserveAspectRatio="none" style={{ imageRendering: 'pixelated' }}>
        <title>{`Saved AP-band RMS over ${map.minutes ?? '?'} min (time left to right)\nColour scale ${map.vmin}–${map.vmax} µV (2nd–98th percentile)`}</title>
      </image>
      <rect x={x} y={y1} width={w} height={Math.max(1, y2 - y1)} className="rec-aa-frame" />
      <text x={x} y={bottom + 13} className="rec-aa-tick start">{map.vmin}</text>
      <text x={x + w} y={bottom + 13} className="rec-aa-tick end">{map.vmax} µV</text>
    </g>
  })()

  /** Column title, shortened when the column is too narrow for it (about 7 px per character). */
  const head = (x: number, room: number, labels: string[], sub?: string) => {
    const text = labels.find((label) => label.length * 7.4 <= room) ?? labels[labels.length - 1]
    return <g>
      <text x={x} y={13} className="rec-aa-head">{text}<title>{labels[0]}</title></text>
      {sub && sub.length * 5.2 <= room && <text x={x} y={26} className="rec-aa-sub mid">{sub}</text>}
    </g>
  }
  const single = (key: string, labels: string[], sub: string) => head(at(key).x + at(key).w / 2, at(key).w + GAP, labels, sub)
  const pair = (a: string, b: string, labels: string[], sub: string) => head(span(a, b), at(b).x + at(b).w - at(a).x + GAP, labels, sub)

  return <svg className="rec-aa-plot" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Histology alignment, auto-alignment, region decoders, alignment in use, RMS and good units along the probe">
    {ticks.map((value) => <g key={value}>
      <line x1={AXIS} x2={width - 4} y1={y(value)} y2={y(value)} className="rec-aa-grid" />
      <text x={AXIS - 5} y={y(value) + 3.5} className="rec-aa-tick end">{value / 1000} mm</text>
    </g>)}
    {single('histology', ['Histology', 'Histo'], 'as traced')}
    {single('auto', ['Auto-alignment', 'Auto-align', 'Auto'], data.offset_um === null ? 'proposed' : `shift ${fmtShift(data.offset_um)}`)}
    {single('pgood', ['p(good)'], 'auto')}
    {xgb && pair('xgb', 'xgb-all', ['XGBoost', 'XGB'], 'prediction · all classes')}
    {tf && pair('tf', 'tf-all', ['ProbeTransformer', 'Transformer', 'PT'], 'prediction · all classes')}
    {single('used', ['In use', 'Used'], inUse.label)}
    {single('rms', ['RMS (AP)', 'RMS'], 'time →')}
    {single('units', ['Good units', 'Units'], 'firing rate (Hz)')}
    {regions(data.histology.segments, data.histology.cosmos, at('histology'))}
    {regions(data.auto.segments, data.auto.cosmos, at('auto'))}
    {regions(inUse.placement.segments, inUse.placement.cosmos, at('used'))}
    {rms}
    {xgb && prediction(xgb, at('xgb'))}
    {xgb && stacked(xgb, at('xgb-all'))}
    {tf && prediction(tf, at('tf'))}
    {tf && stacked(tf, at('tf-all'))}
    {pGood}
    {units}
  </svg>
}
