import { useEffect, useMemo, useRef, useState } from 'react'
import type { Data, Layout } from 'plotly.js'
import { PlotlyFigure, type PlotlyFigureJson } from './PlotlyFigure'

export type ProbeActivity = { probe: string; time: number[]; regions: Record<string, number[]>; regionColors: Record<string, string>; firingRates: Record<string, number[]>; unitCounts: Record<string, number> }
export type EphysReplayData = { duration: number; probeActivities: ProbeActivity[]; scene?: PlotlyFigureJson | null; sceneReason?: string | null }

function nearest(times: number[], time: number) {
  if (!times.length) return 0
  let low = 0, high = times.length - 1
  while (low < high) { const mid = (low + high) >>> 1; if (times[mid] < time) low = mid + 1; else high = mid }
  return low
}

function trace(times: number[], values: number[], start: number) {
  if (!times.length) return ''
  const first = Math.max(0, nearest(times, start) - 1)
  const last = Math.min(times.length - 1, nearest(times, start + 4) + 1)
  const step = Math.max(1, Math.ceil((last - first + 1) / 300))
  const points: string[] = []
  for (let index = first; index <= last; index += step) {
    const x = (times[index] - start) / 4 * 300
    const y = 30 - Math.max(-4, Math.min(4, values[index] ?? 0)) * 6
    points.push(`${points.length ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`)
  }
  return points.join(' ')
}

/** A region starts to show this many SD above its own session mean firing rate... */
const ACTIVE_Z = 0.5
/** ...and is fully coloured this many SD further up. */
const ACTIVE_RANGE_Z = 2.5
/** How long one pulse takes to fade (s). */
const PULSE_DECAY_S = 0.08
/** Share of the brightness that pulses with the spikes; the rest follows the activity level. */
const PULSE_SHARE = 0.55

/**
 * One probe's activity in a region (mean per good unit, 100 ms bins, smoothed): z-score against the session,
 * firing rate in Hz and its running integral (spikes of the average unit).
 */
type RegionSeries = { start: number; dt: number; z: number[]; rate: number[]; spikes: number[]; units: number }

function seriesForRegion(probes: ProbeActivity[], region: string): RegionSeries[] {
  const aliases: Record<string, string[]> = { M2: ['M2', 'MOs'], STR: ['STR', 'CP', 'ACB'], OFC: ['OFC', 'ORB'] }
  const names = aliases[region.toUpperCase()] ?? [region]
  const series: RegionSeries[] = []
  for (const probe of probes) for (const [name, values] of Object.entries(probe.regions)) {
    if (!names.some((candidate) => name.toUpperCase() === candidate.toUpperCase() || name.toUpperCase().startsWith(candidate.toUpperCase()))) continue
    const units = probe.unitCounts[name] ?? 0
    if (units <= 0 || probe.time.length < 2) continue
    const dt = (probe.time[probe.time.length - 1] - probe.time[0]) / (probe.time.length - 1)
    const rate = (probe.firingRates[name] ?? []).map((value) => Number.isFinite(value) ? Math.max(0, value) : 0)
    const spikes = new Array<number>(rate.length)
    let total = 0
    for (let index = 0; index < rate.length; index += 1) { spikes[index] = total; total += rate[index] * dt }
    series.push({ start: probe.time[0], dt, z: values.map((value) => Number.isFinite(value) ? value : 0), rate, spikes, units })
  }
  return series
}

/**
 * Brightness (0–1) of a region at ``time``. The activity level (how far its firing rate is above its session mean)
 * sets how visible it is: nearly invisible at its usual rate, coloured during a peak. Within that, it pulses once per
 * spike of its average good unit, so the pulses run at the region's real firing rate.
 */
function glowAt(series: RegionSeries[], time: number) {
  let z = 0, spikes = 0, rate = 0, units = 0
  for (const item of series) {
    const position = Math.max(0, Math.min(item.z.length - 1, (time - item.start) / item.dt))
    const low = Math.floor(position), high = Math.min(item.z.length - 1, low + 1)
    z += item.units * (item.z[low] + (item.z[high] - item.z[low]) * (position - low))
    if (item.rate.length) {
      // Rate bins are centred on ``start + k dt``: bin k covers [start + (k - ½) dt, start + (k + ½) dt).
      const bin = Math.max(0, Math.min(item.rate.length - 1, Math.round((time - item.start) / item.dt)))
      const into = Math.max(0, Math.min(item.dt, time - (item.start + (bin - 0.5) * item.dt)))
      spikes += item.units * (item.spikes[bin] + item.rate[bin] * into)
      rate += item.units * item.rate[bin]
    }
    units += item.units
  }
  if (!units) return 0
  const active = Math.max(0, Math.min(1, (z / units - ACTIVE_Z) / ACTIVE_RANGE_Z))
  if (!active) return 0
  const meanRate = rate / units, meanSpikes = spikes / units
  const pulse = meanRate > 0.01 ? Math.exp(-((meanSpikes - Math.floor(meanSpikes)) / meanRate) / PULSE_DECAY_S) : 0
  return active * (1 - PULSE_SHARE + PULSE_SHARE * pulse)
}

function colorForRegion(probes: ProbeActivity[], region: string) {
  const aliases: Record<string, string[]> = { M2: ['M2', 'MOs'], STR: ['STR', 'CP', 'ACB'], OFC: ['OFC', 'ORB'] }
  const names = aliases[region.toUpperCase()] ?? [region]
  for (const probe of probes) for (const [name, color] of Object.entries(probe.regionColors)) {
    if (names.some((candidate) => name.toUpperCase() === candidate.toUpperCase() || name.toUpperCase().startsWith(candidate.toUpperCase()))) return color
  }
  return '#8b75c9'
}

function brightenColor(color: string, intensity: number) {
  const hex = color.match(/^#([0-9a-f]{6})$/i)?.[1]
  if (!hex) return color
  const amount = 0.92 * intensity
  const channels = [0, 2, 4].map((offset) => {
    const value = Number.parseInt(hex.slice(offset, offset + 2), 16)
    return Math.round(value + (255 - value) * amount).toString(16).padStart(2, '0')
  })
  return `#${channels.join('')}`
}

export function EphysReplay({ data, time }: { data: EphysReplayData; time: number }) {
  const [dragTime, setDragTime] = useState<number | null>(null)
  const sceneContainerRef = useRef<HTMLDivElement | null>(null)
  const [sceneHeight, setSceneHeight] = useState(240)
  useEffect(() => {
    const container = sceneContainerRef.current
    if (!container) return
    const resize = () => setSceneHeight(Math.max(100, Math.floor(container.clientHeight)))
    const observer = new ResizeObserver(resize)
    observer.observe(container)
    resize()
    return () => observer.disconnect()
  }, [])
  const windowStart = Math.min(time - 2, Math.max(-2, data.duration - 2))
  const windowEnd = windowStart + 4
  const cursorX = Math.max(0, Math.min(300, (time - windowStart) / 4 * 300))
  const pulseTime = dragTime ?? time
  const regionSeries = useMemo(() => {
    const byRegion: Record<string, RegionSeries[]> = {}
    for (const item of data.scene?.data ?? []) {
      const region = (item as { type?: string; name?: string })
      if (region.type !== 'mesh3d' || !region.name || region.name === 'Allen mouse brain') continue
      byRegion[region.name] = seriesForRegion(data.probeActivities, region.name)
    }
    return byRegion
  }, [data.scene, data.probeActivities])
  // Brightness of each region in 8 steps: the 3D scene is redrawn only when a step changes, not every frame.
  const levels = Object.entries(regionSeries).map(([name, series]) => `${name}:${Math.round(glowAt(series, pulseTime) * 8)}`).join('|')
  const scene = useMemo(() => {
    const level = new Map(levels.split('|').filter(Boolean).map((item) => { const cut = item.lastIndexOf(':'); return [item.slice(0, cut), Number(item.slice(cut + 1)) / 8] as const }))
    if (!data.scene) return null
    const traces = data.scene.data.filter((item) => {
      const trace = item as { type?: string; mode?: string }
      return !(trace.type === 'scatter3d' && trace.mode?.includes('markers'))
    }).map((item) => {
      const trace = item as Data & { name?: string; type?: string; opacity?: number }
      if (trace.type === 'scatter3d') {
        return { ...trace, line: { ...(trace as { line?: object }).line, color: '#111111', width: 2 }, opacity: 0.9 } as Data
      }
      if (trace.type !== 'mesh3d' || !trace.name || trace.name === 'Allen mouse brain') return item
      const glow = level.get(trace.name) ?? 0
      return {
        ...trace,
        // Nearly invisible at rest; its own colour, a little brighter and shinier, when active (never white).
        color: brightenColor(colorForRegion(data.probeActivities, trace.name), 0.22 * glow),
        opacity: 0.04 + 0.86 * glow,
        lighting: { ambient: 0.6 + 0.35 * glow, diffuse: 0.65, specular: 0.2 + 1.2 * glow, roughness: 0.75 - 0.5 * glow, fresnel: 0.1 + 0.5 * glow },
        lightposition: { x: 9000, y: -12000, z: 6000 },
      } as Data
    })
    return { ...data.scene, data: traces, layout: { ...data.scene.layout, height: sceneHeight, margin: { l: 0, r: 0, t: 0, b: 0 }, uirevision: 'session-ephys-camera', paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', scene: { ...data.scene.layout?.scene, bgcolor: 'rgba(0,0,0,0)', dragmode: 'turntable' } } as Partial<Layout>, config: { ...data.scene.config, displayModeBar: false, scrollZoom: true } }
  }, [data.scene, data.probeActivities, levels, sceneHeight])
  return <div className="ephys-replay-native ephys-replay-columns">
    <div className="ephys-three-d" onPointerDown={() => setDragTime(time)} onPointerUp={() => setDragTime(null)} onPointerCancel={() => setDragTime(null)}><div className="ephys-scene-container" ref={sceneContainerRef}>{scene ? <PlotlyFigure figure={scene} height={sceneHeight} /> : <div className="ephys-scene-empty">{data.sceneReason ?? '3D atlas meshes are unavailable.'}</div>}</div></div>
    <div className="ephys-activity-timeline"><div className="ephys-traces">{data.probeActivities.map((probe) => <div className="ephys-activity-probe" key={probe.probe}><div className="ephys-probe-label">{probe.probe}</div><svg className="ephys-combined-plot" viewBox="0 0 300 60" preserveAspectRatio="none" aria-label={`${probe.probe} regional activity from ${windowStart.toFixed(1)} to ${windowEnd.toFixed(1)} seconds`}>{Object.entries(probe.regions).map(([name, values]) => <path key={name} d={trace(probe.time, values, windowStart)} fill="none" stroke={probe.regionColors[name] ?? '#54a986'} strokeWidth="2" vectorEffect="non-scaling-stroke"/>)}<line x1={cursorX} x2={cursorX} y1="0" y2="60" stroke="#111111" strokeWidth="2"/></svg><div className="ephys-region-legend">{Object.keys(probe.regions).map((name) => <span key={name}><i style={{ background: probe.regionColors[name] ?? '#54a986' }} />{name}</span>)}</div></div>)}</div></div>
  </div>
}
