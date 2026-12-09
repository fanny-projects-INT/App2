import type { MouseSummary } from '../types'
import { useEffect, useRef, useState } from 'react'

export function MouseSelector({
  mice,
  selected,
  onChange,
}: {
  mice: MouseSummary[]
  selected: string
  onChange: (mouse: string) => void
}) {
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const rootRef = useRef<HTMLDivElement>(null)
  const filtered = mice.filter((mouse) => mouse.mouse.toLowerCase().includes(query.toLowerCase()))

  useEffect(() => {
    const close = (event: MouseEvent) => {
      if (!rootRef.current?.contains(event.target as Node)) { setOpen(false); setQuery('') }
    }
    document.addEventListener('mousedown', close)
    return () => document.removeEventListener('mousedown', close)
  }, [])

  return (
    <div className="mouse-selector" ref={rootRef}>
      <button className="mouse-selector-trigger" onClick={() => { setOpen(!open); setQuery('') }} disabled={!mice.length} aria-label="Select mouse" aria-expanded={open}>{selected || 'No mouse'}</button>
      {open && <div className="mouse-selector-menu">
        <input autoFocus value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Find mouse…" aria-label="Find mouse" />
        <div className="mouse-selector-options">{filtered.map((mouse) => <button key={mouse.mouse} className={mouse.mouse === selected ? 'selected' : ''} onClick={() => { onChange(mouse.mouse); setOpen(false); setQuery('') }}>{mouse.mouse}</button>)}</div>
      </div>}
    </div>
  )
}
