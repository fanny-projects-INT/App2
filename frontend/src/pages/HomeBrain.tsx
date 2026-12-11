import { useEffect, useState } from 'react'
import { api } from '../api'
import type { RecordingRow, RecordingsAtlas } from '../types'
import { AtlasScene } from './RecordingsCatalog'

const NO_REGIONS = { ALM: false, CP: false, ORB: false }

/** Home: the brain turning slowly with every insertion. Not interactive. Loaded lazily (Plotly). */
export function HomeBrain() {
  const [atlas, setAtlas] = useState<RecordingsAtlas | null>(null)
  const [rows, setRows] = useState<RecordingRow[]>([])
  useEffect(() => {
    const controller = new AbortController()
    api.recordingsAtlas(controller.signal).then((value) => { if (value.available) setAtlas(value) }).catch(() => undefined)
    api.recordings(controller.signal).then((value) => setRows(value.items)).catch(() => undefined)
    return () => controller.abort()
  }, [])
  if (!atlas) return <div className="home-brain loading" />
  return <div className="home-brain" aria-hidden="true">
    <AtlasScene atlas={atlas} rows={rows} selected={null} onSelect={() => undefined} showRegions={NO_REGIONS} distance={1} spin />
  </div>
}
