import { useCallback, useEffect, useRef, useState, type KeyboardEvent, type PointerEvent as ReactPointerEvent, type ReactNode } from 'react'

/** Scroll box with a slim overlay scrollbar, so rows (and the selection) span the full width.
 * `thumbLength` gives the thumb a fixed, short length instead of one proportional to the content. */
export function ScrollArea({ children, onKeyDown, topInset = 40, thumbLength, className }: {
  children: ReactNode; onKeyDown?: (event: KeyboardEvent) => void; topInset?: number; thumbLength?: number; className?: string
}) {
  const box = useRef<HTMLDivElement | null>(null)
  const [thumb, setThumb] = useState<{ top: number; height: number } | null>(null)
  const drag = useRef<{ y: number; scrollTop: number } | null>(null)
  const measure = useCallback(() => {
    const element = box.current
    if (!element) return
    const { scrollHeight, clientHeight, scrollTop } = element
    if (scrollHeight <= clientHeight + 1) { setThumb(null); return }
    const track = clientHeight - topInset - 6
    const height = thumbLength ?? Math.max(28, track * clientHeight / scrollHeight)
    setThumb({ height, top: topInset + (track - height) * scrollTop / (scrollHeight - clientHeight) })
  }, [topInset, thumbLength])
  useEffect(() => {
    const element = box.current
    if (!element) return
    const observer = new ResizeObserver(measure)
    observer.observe(element)
    if (element.firstElementChild) observer.observe(element.firstElementChild)
    measure()
    return () => observer.disconnect()
  }, [measure])
  const onPointerDown = (event: ReactPointerEvent<HTMLElement>) => {
    if (!box.current) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    drag.current = { y: event.clientY, scrollTop: box.current.scrollTop }
  }
  const onPointerMove = (event: ReactPointerEvent<HTMLElement>) => {
    const element = box.current
    if (!drag.current || !element || !thumb) return
    const track = element.clientHeight - topInset - 6
    const ratio = (element.scrollHeight - element.clientHeight) / Math.max(1, track - thumb.height)
    element.scrollTop = drag.current.scrollTop + (event.clientY - drag.current.y) * ratio
  }
  return <div className={`rec-scroll-area${className ? ` ${className}` : ''}`}>
    <div className="rec-table-scroll" ref={box} tabIndex={0} onKeyDown={onKeyDown} onScroll={measure}>{children}</div>
    {thumb && <i className="rec-scroll-thumb" style={{ top: thumb.top, height: thumb.height }}
      onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={() => { drag.current = null }} />}
  </div>
}
