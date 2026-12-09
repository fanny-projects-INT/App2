import { useEffect, useState } from 'react'
import { api } from '../api'
import { ErrorState, LoadingState } from '../components/AsyncState'
import type { ArenaMetric, ArenaOverview, ArenaSession, InfoCard } from '../types'

function Cards({ items }: { items: InfoCard[] }) {
  return <div className="info-card-row">{items.map((item) => <div className="info-card" key={item.label}><span>{item.label.toUpperCase()}</span><strong>{item.value}</strong></div>)}</div>
}

function Metrics({ title, items }: { title?: string; items: ArenaMetric[] }) {
  if (!items.length) return null
  return <section className="arena-metric-section">{title && <h3>{title}</h3>}<div className="arena-metric-grid">{items.map((item) => <div className="arena-metric-card" key={item.label}><span style={{ '--metric-color': item.color } as React.CSSProperties}>{item.label}</span><strong>{item.value}</strong></div>)}</div></section>
}

export type ArenaTab = 'Overview' | 'Sessions'

export function ArenaPage({ mouse, tab }: { mouse: string; tab: ArenaTab }) {
  const [data, setData] = useState<ArenaOverview | null>(null)
  const [selection, setSelection] = useState('')
  const [session, setSession] = useState<ArenaSession | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController(); setLoading(true); setError(''); setSelection(''); setSession(null)
    api.arena(mouse, controller.signal).then(setData).catch((reason: Error) => { if (reason.name !== 'AbortError') setError(reason.message) }).finally(() => setLoading(false))
    return () => controller.abort()
  }, [mouse])
  useEffect(() => {
    if (!selection) return
    const [assay, date] = selection.split('|')
    const controller = new AbortController(); setLoading(true); setError('')
    api.arenaSession(mouse, assay, date, controller.signal).then(setSession).catch((reason: Error) => { if (reason.name !== 'AbortError') setError(reason.message) }).finally(() => setLoading(false))
    return () => controller.abort()
  }, [mouse, selection])

  if (error && !data) return <ErrorState error={error} />
  return <section className="page arena-page">
    {loading && !data ? <LoadingState /> : data && tab === 'Overview' ? <>
      <Cards items={data.cards} />
      {(['OFT', 'LDT', 'SIT'] as const).map((assay) => <Metrics key={assay} title={assay} items={data.metrics[assay] ?? []} />)}
    </> : data && <>
      <select className="session-select" value={selection} onChange={(event) => setSelection(event.target.value)}><option value="">Select a session</option>{data.sessions.map((item) => <option value={`${item.assay}|${item.date}`} key={`${item.assay}-${item.date}`}>{item.label}</option>)}</select>
      {loading && <LoadingState label="Loading arena session…" />}
      {error && <ErrorState error={error} />}
      {session && selection && <><Cards items={session.cards} /><h3 className="subplot-heading">Session metrics</h3><Metrics items={session.metrics} />
        {session.has_video ? <div className="arena-video-grid"><div className="arena-video-wrap"><video controls preload="metadata" src={`/api/mice/${encodeURIComponent(mouse)}/arena/sessions/${selection.split('|')[0]}/${selection.split('|')[1]}/video`} />{session.overlay_html && <iframe title="Skeleton overlay" srcDoc={session.overlay_html} sandbox="allow-scripts allow-same-origin" />}</div>{session.sidecar_html && <iframe className="arena-sidecar" title="Live behavior" srcDoc={session.sidecar_html} sandbox="allow-scripts allow-same-origin" />}</div> : <p className="quiet-caption">No clean-skeleton video is available for this session.</p>}
      </>}
    </>}
  </section>
}
