/*
 * Shared visual theme for charts (style pass 2).
 * To revert: in components/PlotlyFigure.tsx, pass `figure` straight through again
 * instead of `themeFigure(figure)`.
 */
import type { Data, Layout } from 'plotly.js'

/** Original category colours -> slightly softer versions of the same hues. */
const softColors: Record<string, string> = {
  '#f4d35e': '#e8c766', // 1st training
  '#f59e0b': '#e0993c', // 2nd training
  '#cf725e': '#c46f5f', // Task
  '#7c3aed': '#7657c4', // Flexiflipping
  '#86efac': '#94d4a9', // NP habituation
  '#15803d': '#2f7a4d', // NP recording
  '#428cb3': '#4a85a6', // Arena
}

export const soften = (color: string) => softColors[color.toLowerCase()] ?? color

function softenDeep<T>(value: T): T {
  if (typeof value === 'string') return (value.startsWith('#') ? soften(value) : value) as T
  if (Array.isArray(value)) return (typeof value[0] === 'number' ? value : value.map(softenDeep)) as T
  if (value && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, softenDeep(item)])) as T
  }
  return value
}

const ink = '#16202b'
const ink2 = '#4a5663'
const ink3 = '#7b8691'
const grid = '#eef0f3'
const line = '#d3d8de'
const font = 'Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif'

function themeAxis(axis: Record<string, unknown> | undefined) {
  const title = axis?.title
  return {
    ...axis,
    gridcolor: grid,
    zerolinecolor: line,
    linecolor: line,
    tickcolor: line,
    tickfont: { ...(axis?.tickfont as object), family: font, color: ink3, size: 11 },
    title: typeof title === 'string'
      ? { text: title, font: { family: font, color: ink2, size: 12 } }
      : title ? { ...(title as object), font: { ...((title as { font?: object }).font), family: font, color: ink2, size: 12 } } : title,
  }
}

export function themeFigure<T extends { data: Data[]; layout?: Partial<Layout> }>(figure: T): T {
  const layout = { ...(figure.layout ?? {}) } as Record<string, unknown>
  for (const key of Object.keys(layout)) {
    if (/^[xy]axis\d*$/.test(key)) layout[key] = themeAxis(layout[key] as Record<string, unknown>)
  }
  if (!layout.xaxis) layout.xaxis = themeAxis(undefined)
  if (!layout.yaxis) layout.yaxis = themeAxis(undefined)
  layout.font = { ...(layout.font as object), family: font, color: ink2 }
  layout.paper_bgcolor = 'rgba(0,0,0,0)'
  if (!layout.plot_bgcolor || layout.plot_bgcolor === 'white' || layout.plot_bgcolor === '#ffffff' || layout.plot_bgcolor === '#E5ECF6') layout.plot_bgcolor = 'rgba(0,0,0,0)'
  layout.legend = { ...(layout.legend as object), font: { ...((layout.legend as { font?: object })?.font), family: font, color: ink2, size: 11 } }
  layout.hoverlabel = { bgcolor: '#ffffff', bordercolor: line, font: { family: font, color: ink, size: 12 } }
  if (Array.isArray(layout.annotations)) {
    layout.annotations = (layout.annotations as Array<Record<string, unknown>>).map((note) => ({ ...note, font: { ...(note.font as object), family: font } }))
  }
  return { ...figure, data: softenDeep(figure.data), layout: softenDeep(layout) as Partial<Layout> }
}
