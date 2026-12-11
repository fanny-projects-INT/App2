import { useEffect, useMemo, useState } from 'react'
import { api } from '../api'
import type { RecordingRow, RecordingsAtlas } from '../types'
import { AtlasScene, MOUSE_COLORS } from './RecordingsCatalog'

const ALL_REGIONS = { ALM: true, CP: true, ORB: true }

/** Home: the brain turning slowly with every insertion, one colour per mouse. Loaded lazily (Plotly). */
export function HomeBrain({ onOpenRecordings }: { onOpenRecordings: () => void }) {
  const [atlas, setAtlas] = useState<RecordingsAtlas | null>(null)
  const [rows, setRows] = useState<RecordingRow[]>([])
  useEffect(() => {
    const controller = new AbortController()
    api.recordingsAtlas(controller.signal).then((value) => { if (value.available) setAtlas(value) }).catch(() => undefined)
    api.recordings(controller.signal).then((value) => setRows(value.items)).catch(() => undefined)
    return () => controller.abort()
  }, [])
  const mice = useMemo(() => [...new Set(rows.map((row) => row.mouse))].sort(), [rows])
  if (!atlas) return <div className="home-brain loading" />
  return <div className="home-brain">
    <AtlasScene atlas={atlas} rows={rows} selected={null} onSelect={onOpenRecordings} showRegions={ALL_REGIONS} distance={0.78} spin />
    {!!mice.length && <div className="home-brain-legend">
      <span>{rows.length} insertions</span>
      {mice.map((mouse, index) => <span key={mouse}><i style={{ background: MOUSE_COLORS[index % MOUSE_COLORS.length] }} />{mouse}</span>)}
    </div>}
  </div>
}
