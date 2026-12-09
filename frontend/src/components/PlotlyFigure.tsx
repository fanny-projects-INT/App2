import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import Plot from 'react-plotly.js'
import { themeFigure } from '../theme'
import type { Config, Data, Layout } from 'plotly.js'

/** A generic renderer for figure.to_plotly_json() responses from FastAPI. */
export type PlotlyFigureJson = {
  data: Data[]
  layout?: Partial<Layout>
  config?: Partial<Config>
}

type Props = {
  figure: PlotlyFigureJson
  className?: string
  height?: number
  onRelayout?: (event: Record<string, unknown>) => void
  /** Measure the parent box first and draw at that exact size, so the plot never jumps after loading. */
  fill?: boolean
}

export function PlotlyFigure({ figure: rawFigure, className, height, onRelayout, fill }: Props) {
  const figure = useMemo(() => themeFigure(rawFigure), [rawFigure])
  const nativeHeight = height ?? (typeof figure.layout?.height === 'number' ? figure.layout.height : 420)
  const box = useRef<HTMLDivElement | null>(null)
  const [size, setSize] = useState<{ width: number; height: number } | null>(null)

  useLayoutEffect(() => {
    if (!fill || !box.current) return
    const element = box.current
    const measure = () => {
      const rect = element.getBoundingClientRect()
      const next = { width: Math.floor(rect.width), height: Math.floor(rect.height) }
      setSize((current) => current && current.width === next.width && current.height === next.height ? current : next)
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    return () => observer.disconnect()
  }, [fill])

  if (fill) {
    const width = size?.width ?? 0
    const plotHeight = size && size.height >= 60 ? size.height : nativeHeight
    return (
      <div ref={box} className="plot-fill">
        {width > 0 && <Plot
          className={className}
          data={figure.data}
          layout={{ ...figure.layout, autosize: false, width, height: plotHeight }}
          config={{ responsive: false, displaylogo: false, ...figure.config }}
          onRelayout={onRelayout}
          style={{ width, height: plotHeight }}
        />}
      </div>
    )
  }

  return (
    <Plot
      className={className}
      data={figure.data}
      layout={{ ...figure.layout, autosize: true, height: nativeHeight }}
      config={{ responsive: true, displaylogo: false, ...figure.config }}
      useResizeHandler
      onRelayout={onRelayout}
      style={{ width: '100%', height: nativeHeight }}
    />
  )
}
