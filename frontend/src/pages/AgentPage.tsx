import { overlayRoot, viewportHeight } from '../appScale'
/*
 * Lab assistant (2026-12-04): Claude Agent SDK behind /api/agent/stream (server-sent events).
 * Conversations live in assistantStore (they survive navigation and are saved locally);
 * figures can be expanded, downloaded (PNG/SVG) and traced back to their code; answers can
 * be exported as a Python script or a notebook.
 * To revert: restore this file and assistant.css from .backup/assistant-essentials-2026-12-04.
 */
import { FormEvent, KeyboardEvent, useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import Plotly from 'plotly.js/dist/plotly'
import { Markdown } from '../components/Markdown'
import { PlotlyFigure, type PlotlyFigureJson } from '../components/PlotlyFigure'
import { assistant, useAssistant, type Conversation, type Part, type Step } from '../assistantStore'
import { exportAnswer, downloadText, type SandboxPath } from '../assistantExport'
import { ClaudeCodeAccess } from '../components/ClaudeCodeAccess'
import '../assistant.css'

type Status = { configured: boolean; sandbox_paths?: SandboxPath[] }
type FigurePart = Extract<Part, { kind: 'figure' }>

const icon = (path: string, size = 16) => (
  <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={path} /></svg>
)
const icons = {
  send: icon('M12 19V5M5 12l7-7 7 7', 17),
  plus: icon('M12 5v14M5 12h14', 17),
  panel: icon('M4 5h16v14H4zM9 5v14'),
  expand: icon('M14 4h6v6M10 20H4v-6M20 4l-7 7M4 20l7-7'),
  close: icon('M6 6l12 12M18 6 6 18', 18),
  download: icon('M12 4v11M7 10l5 5 5-5M5 20h14'),
  code: icon('M8 8l-4 4 4 4M16 8l4 4-4 4'),
  copy: icon('M9 9h10v10H9zM5 15V5h10'),
  trash: icon('M5 7h14M10 7V5h4v2M7 7l1 12h8l1-12'),
}

function relativeDay(time: number) {
  const days = Math.floor((new Date().setHours(0, 0, 0, 0) - new Date(time).setHours(0, 0, 0, 0)) / 86_400_000)
  if (days <= 0) return 'Today'
  if (days === 1) return 'Yesterday'
  if (days < 7) return 'Previous 7 days'
  return new Date(time).toLocaleDateString('en-GB', { month: 'long', year: 'numeric' })
}

function Steps({ steps, running }: { steps: Step[]; running: boolean }) {
  const [open, setOpen] = useState(false)
  const active = steps.filter((step) => step.state === 'running').length
  const failed = steps.filter((step) => step.state === 'error').length
  const last = steps[steps.length - 1]
  return (
    <div className={`as-steps ${open ? 'open' : ''}`}>
      <button type="button" className="as-steps-head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <span className={`as-dot ${active && running ? 'live' : ''}`} />
        <span>{active && running ? last.label : `${steps.length} step${steps.length > 1 ? 's' : ''}`}{failed ? ` · ${failed} failed` : ''}</span>
        <span className="as-chevron" aria-hidden="true">›</span>
      </button>
      {open && <ol>{steps.map((step) => (
        <li key={step.id} className={step.state}>
          <span className="as-step-label">{step.label}</span>
          {step.code && <pre><code>{step.code}</code></pre>}
        </li>
      ))}</ol>}
    </div>
  )
}

function figureName(part: FigurePart) {
  const title = (part.figure.layout?.title as { text?: string } | string | undefined)
  const text = typeof title === 'string' ? title : title?.text ?? part.caption ?? 'figure'
  return (text.toLowerCase().replace(/<[^>]+>/g, '').replace(/[^\w]+/g, '-').replace(/^-|-$/g, '') || 'figure').slice(0, 60)
}

function FigureCard({ part }: { part: FigurePart }) {
  const box = useRef<HTMLDivElement>(null)
  const [expanded, setExpanded] = useState(false)
  const [showCode, setShowCode] = useState(false)

  useEffect(() => {
    if (!expanded) return
    const onKey = (event: globalThis.KeyboardEvent) => { if (event.key === 'Escape') setExpanded(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [expanded])

  const download = (format: 'png' | 'svg') => {
    const graph = box.current?.querySelector('.js-plotly-plot') as HTMLElement | null
    if (!graph) return
    void Plotly.downloadImage(graph, { format, filename: figureName(part), width: Math.max(graph.clientWidth, 900), height: Math.max(graph.clientHeight, 500), scale: format === 'png' ? 2 : 1 } as Parameters<typeof Plotly.downloadImage>[1])
  }

  return (
    <figure className="as-figure">
      <div className="as-figure-tools">
        <button type="button" title="Expand" aria-label="Expand figure" onClick={() => setExpanded(true)}>{icons.expand}</button>
        <button type="button" title="Download PNG" onClick={() => download('png')}>{icons.download}<span>PNG</span></button>
        <button type="button" title="Download SVG" onClick={() => download('svg')}>{icons.download}<span>SVG</span></button>
        {part.code && <button type="button" title="Code that produced this figure" className={showCode ? 'on' : ''} onClick={() => setShowCode(!showCode)}>{icons.code}<span>Code</span></button>}
      </div>
      <div ref={box}><PlotlyFigure figure={part.figure} height={380} /></div>
      {part.caption && <figcaption>{part.caption}</figcaption>}
      {showCode && (
        <div className="as-figure-code">
          <div><span>Python · run in the analysis sandbox</span>
            <button type="button" onClick={() => void navigator.clipboard?.writeText(part.code)}>{icons.copy}Copy</button>
            <button type="button" onClick={() => downloadText(`${figureName(part)}.py`, part.code)}>{icons.download}.py</button>
          </div>
          <pre><code>{part.code}</code></pre>
        </div>
      )}
      {expanded && createPortal(
        <div className="analysis-modal" role="dialog" aria-modal="true" onClick={() => setExpanded(false)}>
          <div className="analysis-modal-box" onClick={(event) => event.stopPropagation()}>
            <header>
              <div><h4>{part.caption || 'Figure'}</h4></div>
              <button type="button" title="Close" aria-label="Close" onClick={() => setExpanded(false)}>{icons.close}</button>
            </header>
            <PlotlyFigure figure={part.figure as PlotlyFigureJson} height={Math.max(420, Math.round(viewportHeight() * 0.72))} />
          </div>
        </div>,
        overlayRoot(),
      )}
    </figure>
  )
}

function AnswerActions({ conversation, index, paths }: { conversation: Conversation; index: number; paths: SandboxPath[] }) {
  const turn = conversation.turns[index]
  const [copied, setCopied] = useState(false)
  if (turn.role !== 'assistant' || turn.running) return null
  const text = turn.parts.filter((part): part is Extract<Part, { kind: 'text' }> => part.kind === 'text').map((part) => part.text.trim()).join('\n\n')
  const hasCode = turn.parts.some((part) => part.kind === 'steps' && part.steps.some((step) => step.label.startsWith('run_python') && step.state !== 'error'))
  return (
    <div className="as-actions">
      {text && <button type="button" onClick={() => { void navigator.clipboard?.writeText(text); setCopied(true); window.setTimeout(() => setCopied(false), 1500) }}>{icons.copy}{copied ? 'Copied' : 'Copy'}</button>}
      {hasCode && <button type="button" title="Download the analysis as a Python script" onClick={() => exportAnswer(conversation, index, paths, 'py')}>{icons.download}Script .py</button>}
      {hasCode && <button type="button" title="Download the analysis as a Jupyter notebook" onClick={() => exportAnswer(conversation, index, paths, 'ipynb')}>{icons.download}Notebook</button>}
      {turn.meta && <span>{turn.meta}</span>}
    </div>
  )
}

function History({ conversations, activeId, runningId, onClaudeCode }: { conversations: Conversation[]; activeId: string | null; runningId: string | null; onClaudeCode: () => void }) {
  let group = ''
  return (
    <aside className="as-history">
      <button type="button" className="as-history-new" onClick={() => assistant.newChat()}>{icons.plus}New chat</button>
      <nav>
        {!conversations.length && <p>No conversations yet.</p>}
        {conversations.map((conversation) => {
          const label = relativeDay(conversation.updated)
          const heading = label !== group ? (group = label) : null
          return (
            <div key={conversation.id}>
              {heading && <h3>{heading}</h3>}
              <div className={`as-history-item ${conversation.id === activeId ? 'on' : ''}`}>
                <button type="button" title={conversation.title} onClick={() => assistant.open(conversation.id)}>
                  {conversation.id === runningId && <span className="as-dot live" />}{conversation.title}
                </button>
                <button type="button" className="as-history-delete" title="Delete conversation" aria-label="Delete conversation" onClick={() => { if (window.confirm('Delete this conversation?')) assistant.remove(conversation.id) }}>{icons.trash}</button>
              </div>
            </div>
          )
        })}
      </nav>
      <button type="button" className="as-history-cc" title="Use the lab tools in the Claude app or Claude Code" onClick={onClaudeCode}>{icons.code}Use in Claude</button>
    </aside>
  )
}

export function AgentPage() {
  const { conversations, activeId, runningId } = useAssistant()
  const [prompt, setPrompt] = useState('')
  const [status, setStatus] = useState<Status | null>(null)
  const [panel, setPanel] = useState(() => localStorage.getItem('lab-assistant-history') !== 'closed')
  const [claudeCode, setClaudeCode] = useState(false)
  const scroller = useRef<HTMLDivElement>(null)
  const pinned = useRef(true)
  const conversation = conversations.find((item) => item.id === activeId) ?? null
  const turns = conversation?.turns ?? []
  const running = runningId !== null

  useEffect(() => {
    fetch('/api/agent/status').then((r) => (r.ok ? r.json() : null)).then(setStatus).catch(() => setStatus(null))
  }, [])
  useEffect(() => { localStorage.setItem('lab-assistant-history', panel ? 'open' : 'closed') }, [panel])
  useEffect(() => { pinned.current = true }, [activeId])
  useEffect(() => {
    const element = scroller.current
    if (element && pinned.current) element.scrollTop = element.scrollHeight
  }, [turns])

  const send = () => { if (!running && prompt.trim()) { pinned.current = true; void assistant.ask(prompt); setPrompt('') } }
  const submit = (event: FormEvent) => { event.preventDefault(); send() }
  const onKey = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); send() }
  }
  const paths = status?.sandbox_paths ?? []

  return (
    <section className={`as-page ${panel ? 'with-history' : ''}`}>
      {panel && <History conversations={conversations} activeId={activeId} runningId={runningId} onClaudeCode={() => setClaudeCode(true)} />}
      {claudeCode && <ClaudeCodeAccess onClose={() => setClaudeCode(false)} />}
      <div className="as-main">
        <button type="button" className="as-panel-toggle" title={panel ? 'Hide history' : 'Show history'} aria-label={panel ? 'Hide history' : 'Show history'} onClick={() => setPanel(!panel)}>{icons.panel}</button>
        <div className="as-scroll" ref={scroller} onScroll={(event) => { const el = event.currentTarget; pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80 }}>
          <div className="as-column">
            {!turns.length && status && !status.configured && (
              <p className="as-warning">Not configured yet: add <code>ANTHROPIC_API_KEY</code> to <code>.secrets/secrets.toml</code>.</p>
            )}
            {conversation && turns.map((turn, index) => turn.role === 'user'
              ? <div className="as-user" key={index}><div>{turn.text}</div></div>
              : (
                <article className="as-answer" key={index}>
                  {turn.parts.map((part, n) => part.kind === 'text'
                    ? <Markdown key={n} text={part.text} />
                    : part.kind === 'steps'
                      ? <Steps key={n} steps={part.steps} running={turn.running} />
                      : <FigureCard key={n} part={part} />)}
                  {turn.running && !turn.parts.length && <div className="as-pending"><span className="as-dot live" />Thinking…</div>}
                  {turn.error && <div className="as-error">{turn.error}</div>}
                  <AnswerActions conversation={conversation} index={index} paths={paths} />
                </article>
              ))}
          </div>
        </div>
        <form className="as-composer" onSubmit={submit}>
          {!!turns.length && <button type="button" className="as-new" title="New chat" aria-label="New chat" onClick={() => assistant.newChat()}>{icons.plus}</button>}
          <textarea
            value={prompt}
            rows={1}
            placeholder={running && runningId !== activeId ? 'Another conversation is still answering…' : 'Ask a question, request an analysis or a figure…'}
            onChange={(event) => setPrompt(event.target.value)}
            onKeyDown={onKey}
            onInput={(event) => { const el = event.currentTarget; el.style.height = 'auto'; el.style.height = `${Math.min(el.scrollHeight, 180)}px` }}
          />
          {running
            ? <button type="button" className="as-send stop" title="Stop" aria-label="Stop" onClick={() => assistant.stop()}><svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" /></svg></button>
            : <button type="submit" className="as-send" title="Send" aria-label="Send" disabled={!prompt.trim()}>{icons.send}</button>}
        </form>
      </div>
    </section>
  )
}
