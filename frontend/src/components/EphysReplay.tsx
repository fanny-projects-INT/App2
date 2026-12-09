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

function firingRateForRegion(probes: ProbeActivity[], region: string, time: number) {
  const aliases: Record<string, string[]> = { M2: ['M2', 'MOs'], STR: ['STR', 'CP', 'ACB'], OFC: ['OFC', 'ORB'] }
  const names = aliases[region.toUpperCase()] ?? [region]
  let weightedRate = 0
  let totalUnits = 0
  for (const probe of probes) for (const [name, values] of Object.entries(probe.firingRates)) {
    if (names.some((candidate) => name.toUpperCase() === candidate.toUpperCase() || name.toUpperCase().startsWith(candidate.toUpperCase()))) {
      const units = probe.unitCounts[name] ?? 0
      const rate = values[nearest(probe.time, time)]
      if (units > 0 && Number.isFinite(rate)) {
        weightedRate += Math.max(0, rate) * units
        totalUnits += units
      }
    }
  }
  return totalUnits > 0 ? weightedRate / totalUnits : 0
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
  const rateScales = useMemo(() => {
    const scales: Record<string, { rest: number; peak: number }> = {}
    for (const item of data.scene?.data ?? []) {
      const region = (item as { type?: string; name?: string })
      if (region.type !== 'mesh3d' || !region.name || region.name === 'Allen mouse brain') continue
      const aliases: Record<string, string[]> = { M2: ['M2', 'MOs'], STR: ['STR', 'CP', 'ACB'], OFC: ['OFC', 'ORB'] }
      const names = aliases[region.name.toUpperCase()] ?? [region.name]
      const samples: number[] = []
      for (const probe of data.probeActivities) for (const [name, rates] of Object.entries(probe.firingRates)) {
        if (!names.some((candidate) => name.toUpperCase() === candidate.toUpperCase() || name.toUpperCase().startsWith(candidate.toUpperCase()))) continue
        const step = Math.max(1, Math.ceil(rates.length / 2000))
        for (let index = 0; index < rates.length; index += step) if (Number.isFinite(rates[index])) samples.push(Math.max(0, rates[index]))
      }
      samples.sort((a, b) => a - b)
      const rest = samples[Math.floor((samples.length - 1) * 0.3)] ?? 0
      const peak = samples[Math.floor((samples.length - 1) * 0.95)] ?? rest
      scales[region.name] = { rest, peak: Math.max(peak, rest + 0.5) }
    }
    return scales
  }, [data.scene, data.probeActivities])
  const scene = useMemo(() => {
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
      const rateHz = firingRateForRegion(data.probeActivities, trace.name, pulseTime)
      const scale = rateScales[trace.name]
      const intensity = scale ? Math.max(0, Math.min(1, (rateHz - scale.rest) / (scale.peak - scale.rest))) : 0
      const glow = Math.pow(intensity, 1.15)
      const opacity = 0.16 + 0.78 * glow
      return {
        ...trace,
        color: brightenColor(colorForRegion(data.probeActivities, trace.name), intensity),
        opacity,
        lighting: { ambient: 0.72 + 0.24 * glow, diffuse: 0.6, specular: 0.25 + 1.6 * glow, roughness: 0.7 - 0.62 * glow, fresnel: 0.15 + 0.7 * glow },
        lightposition: { x: 9000, y: -12000, z: 6000 },
      } as Data
    })
    return { ...data.scene, data: traces, layout: { ...data.scene.layout, height: sceneHeight, margin: { l: 0, r: 0, t: 0, b: 0 }, uirevision: 'session-ephys-camera', paper_bgcolor: '#ffffff', plot_bgcolor: '#ffffff', scene: { ...data.scene.layout?.scene, bgcolor: '#ffffff', dragmode: 'turntable' } } as Partial<Layout>, config: { ...data.scene.config, displayModeBar: false, scrollZoom: true } }
  }, [data.scene, data.probeActivities, pulseTime, sceneHeight, rateScales])
  return <div className="ephys-replay-native ephys-replay-columns">
    <div className="ephys-three-d" onPointerDown={() => setDragTime(time)} onPointerUp={() => setDragTime(null)} onPointerCancel={() => setDragTime(null)}><div className="ephys-scene-container" ref={sceneContainerRef}>{scene ? <PlotlyFigure figure={scene} height={sceneHeight} /> : <div className="ephys-scene-empty">{data.sceneReason ?? '3D atlas meshes are unavailable.'}</div>}</div></div>
    <div className="ephys-activity-timeline"><div className="ephys-traces">{data.probeActivities.map((probe) => <div className="ephys-activity-probe" key={probe.probe}><div className="ephys-probe-label">{probe.probe}</div><svg className="ephys-combined-plot" viewBox="0 0 300 60" preserveAspectRatio="none" aria-label={`${probe.probe} regional activity from ${windowStart.toFixed(1)} to ${windowEnd.toFixed(1)} seconds`}>{Object.entries(probe.regions).map(([name, values]) => <path key={name} d={trace(probe.time, values, windowStart)} fill="none" stroke={probe.regionColors[name] ?? '#54a986'} strokeWidth="2" vectorEffect="non-scaling-stroke"/>)}<line x1={cursorX} x2={cursorX} y1="0" y2="60" stroke="#111111" strokeWidth="2"/></svg><div className="ephys-region-legend">{Object.keys(probe.regions).map((name) => <span key={name}><i style={{ background: probe.regionColors[name] ?? '#54a986' }} />{name}</span>)}</div></div>)}</div></div>
  </div>
}
