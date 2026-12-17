import { useEffect, useState, type ReactNode } from 'react'
import { appZoom, onZoomChange } from '../appScale'

/** The app's current zoom (see appScale.ts), re-rendering when it changes. */
export function useAppZoom() {
  const [zoom, setZoom] = useState(appZoom)
  useEffect(() => onZoomChange(setZoom), [])
  return zoom
}

/**
 * Holds a Plotly chart under the app zoom. Plotly reads mouse positions in screen pixels and cannot see CSS zoom, so
 * under it hover and clicks land on the wrong point. Here the zoom is cancelled and replaced by the same scaling done
 * with a CSS transform, which Plotly corrects for: the chart looks exactly as zoomed, and the mouse hits the right point.
 * `height` is the chart's height in CSS pixels; the width follows the parent.
 */
export function Unzoomed({ height, children }: { height: number; children: ReactNode }) {
  const zoom = useAppZoom()
  if (zoom === 1) return <>{children}</>
  // A chart can render once before its height is known: then let the content size the box.
  const known = Number.isFinite(height)
  return <div style={{ zoom: 1 / zoom, width: '100%', height: known ? height * zoom : undefined, overflow: 'hidden' }}>
    <div style={{ width: `${100 / zoom}%`, height: known ? height : undefined, transform: `scale(${zoom})`, transformOrigin: '0 0' }}>{children}</div>
  </div>
}
