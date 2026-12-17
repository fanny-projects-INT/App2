import { appZoom, overlayRoot, viewportHeight, viewportWidth } from '../appScale'
/*
 * Behavior analysis as cards (2026-12-04): one card per plot, grouped in two sections.
 * To revert: in pages/MouseDataPage.tsx render the single figure from api.behaviorAnalysis again.
 */
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { PlotlyFigure, type PlotlyFigureJson } from './PlotlyFigure'
import { soften } from '../theme'

export type AnalysisPanel = { key: string; section: string; title: string; subtitle: string; figure: PlotlyFigureJson }
export type AnalysisCards = { legend: Array<{ name: string; color: string }>; panels: AnalysisPanel[] }

const sections = [
  { id: 'progression', title: 'Learning progression', columns: 3 },
  { id: 'failures', title: 'Consecutive failures', columns: 4 },
]

function ExpandIcon() {
  return <svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7" /></svg>
}

function CloseIcon() {
  return <svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18" /></svg>
}

export function BehaviorAnalysisCards({ cards }: { cards: AnalysisCards }) {
  const [expanded, setExpanded] = useState<AnalysisPanel | null>(null)
  const root = useRef<HTMLDivElement>(null)
  const [plotHeight, setPlotHeight] = useState(260)
  const rows = sections.filter((section) => (cards.panels ?? []).some((panel) => panel.section === section.id)).length

  // Fit every plot in the window (2026-12-04): one row per section, plot height from the free height.
  // Card chrome (header + padding) ~80px, section title ~31px, gap between sections 20px, page bottom padding 40px.
  useLayoutEffect(() => {
    const update = () => {
      const element = root.current
      if (!element || !rows) return
      if (viewportWidth() <= 1300) { setPlotHeight(260); return }
      const top = element.getBoundingClientRect().top + window.scrollY
      const free = viewportHeight() - top / appZoom() - 44 - rows * (80 + 31) - (rows - 1) * 20
      setPlotHeight(Math.max(170, Math.floor(free / rows)))
    }
    update()
    window.addEventListener('resize', update)
    return () => window.removeEventListener('resize', update)
  }, [rows])

  useEffect(() => {
    if (!expanded) return
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') setExpanded(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [expanded])

  return (
    <div className="analysis-cards" ref={root}>
      {sections.map((section) => {
        const panels = (cards.panels ?? []).filter((panel) => panel.section === section.id)
        if (!panels.length) return null
        return (
          <section key={section.id} className="analysis-section">
            <header className="analysis-section-head">
              <h3>{section.title}</h3>
              {section.id === 'progression' && !!cards.legend?.length && (
                <div className="analysis-legend">
                  {cards.legend.map((item) => <span key={item.name}><i style={{ background: soften(item.color) }} />{item.name}</span>)}
                  <span><i className="trend" style={{ borderTopColor: '#EAB308' }} />2nd training trend</span>
                  <span><i className="trend" style={{ borderTopColor: '#DC2626' }} />Task trend</span>
                </div>
              )}
            </header>
            <div className={`analysis-grid cols-${section.columns}`}>
              {panels.map((panel) => (
                <article key={panel.key} className="analysis-card">
                  <header>
                    <div><h4>{panel.title}</h4><p>{panel.subtitle}</p></div>
                    <button type="button" title="Expand" aria-label={`Expand ${panel.title}`} onClick={() => setExpanded(panel)}><ExpandIcon /></button>
                  </header>
                  <PlotlyFigure figure={panel.figure} height={plotHeight} />
                </article>
              ))}
            </div>
          </section>
        )
      })}
      {expanded && createPortal(
        <div className="analysis-modal" role="dialog" aria-modal="true" aria-label={expanded.title} onClick={() => setExpanded(null)}>
          <div className="analysis-modal-box" onClick={(event) => event.stopPropagation()}>
            <header>
              <div><h4>{expanded.title}</h4><p>{expanded.subtitle}</p></div>
              <button type="button" title="Close" aria-label="Close" onClick={() => setExpanded(null)}><CloseIcon /></button>
            </header>
            <PlotlyFigure figure={expanded.figure} height={Math.max(360, Math.round(viewportHeight() * 0.68))} />
          </div>
        </div>,
        overlayRoot(),
      )}
    </div>
  )
}
