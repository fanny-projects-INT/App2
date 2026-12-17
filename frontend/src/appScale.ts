/**
 * Same layout on every computer screen: the whole app is scaled with CSS zoom so any screen shows what a 1600×900 screen
 * shows, smaller on a laptop (2026-12-14) and larger on a big monitor (2026-12-15). Narrow screens (tablets, phones)
 * are not scaled and keep their own layout.
 *
 * Under zoom, CSS viewport units are scaled too, so the stylesheets use var(--vh) / var(--vw) instead of vh / vw,
 * and code that sizes things from the window uses viewportWidth() / viewportHeight() (CSS px of the zoomed page).
 */
const REFERENCE_WIDTH = 1600
const REFERENCE_HEIGHT = 900
const SCALED_FROM_WIDTH = 1000
const MIN_ZOOM = 0.6
const MAX_ZOOM = 2.4

let zoom = 1
const listeners = new Set<(zoom: number) => void>()

export const appZoom = () => zoom
/** Called with the new zoom whenever it changes; returns the unsubscribe function. */
export function onZoomChange(listener: (zoom: number) => void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
export const viewportWidth = () => window.innerWidth / zoom
export const viewportHeight = () => window.innerHeight / zoom

function apply() {
  const width = window.innerWidth, height = window.innerHeight
  const previous = zoom
  zoom = width < SCALED_FROM_WIDTH ? 1 : Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, width / REFERENCE_WIDTH, height / REFERENCE_HEIGHT))
  if (zoom !== previous) listeners.forEach((listener) => listener(zoom))
  // The zoom goes on #root, not <html>: Plotly measures its text in a node it appends to <body>, which must stay
  // unzoomed or every axis title and margin comes out too small.
  const app = document.getElementById('root')
  if (app) app.style.zoom = zoom === 1 ? '' : String(zoom)
  const root = document.documentElement
  root.style.setProperty('--vh', `${height / zoom / 100}px`)
  root.style.setProperty('--vw', `${width / zoom / 100}px`)
}

apply()
// Capture phase: the zoom is updated before any component reads the new size in its own resize listener.
window.addEventListener('resize', apply, true)

/** Where overlays are portalled: inside the zoomed app (not <body>), so they are scaled like the page. */
export const overlayRoot = () => document.getElementById('root') ?? document.body
