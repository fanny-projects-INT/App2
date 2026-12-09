/*
 * Lab assistant conversations (2026-12-04). Lives outside React so a running answer keeps
 * streaming when the user leaves the Agent page, and conversations are saved in localStorage.
 */
import { useSyncExternalStore } from 'react'
import type { PlotlyFigureJson } from './components/PlotlyFigure'

export type Step = { id: string; label: string; code: string; state: 'running' | 'done' | 'error' }
export type Part =
  | { kind: 'text'; text: string }
  | { kind: 'steps'; steps: Step[] }
  | { kind: 'figure'; figure: PlotlyFigureJson; caption: string; code: string }
export type Turn =
  | { role: 'user'; text: string }
  | { role: 'assistant'; parts: Part[]; meta?: string; error?: string; running: boolean }
export type Conversation = { id: string; title: string; created: number; updated: number; sessionId: string | null; turns: Turn[] }
type State = { conversations: Conversation[]; activeId: string | null; runningId: string | null }

const KEY = 'lab-assistant-conversations-v1'
const MAX_CONVERSATIONS = 60

function load(): Conversation[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '[]') as Conversation[]
    // An answer interrupted by a page reload is no longer streaming.
    return raw.map((conversation) => ({
      ...conversation,
      turns: conversation.turns.map((turn) => (turn.role === 'assistant' && turn.running
        ? { ...turn, running: false, error: turn.error ?? 'Interrupted.' }
        : turn)),
    }))
  } catch {
    return []
  }
}

let state: State = { conversations: load(), activeId: null, runningId: null }
const listeners = new Set<() => void>()
let controller: AbortController | null = null
let saveTimer: number | undefined

function save() {
  window.clearTimeout(saveTimer)
  saveTimer = window.setTimeout(() => {
    let list = state.conversations.slice(0, MAX_CONVERSATIONS)
    // Figures can be large: drop the oldest conversations until the history fits.
    while (list.length) {
      try { localStorage.setItem(KEY, JSON.stringify(list)); return } catch { list = list.slice(0, -1) }
    }
    try { localStorage.removeItem(KEY) } catch { /* storage unavailable */ }
  }, 400)
}

function set(next: Partial<State>) {
  state = { ...state, ...next }
  listeners.forEach((listener) => listener())
  save()
}

function patch(id: string, change: (conversation: Conversation) => Conversation) {
  set({ conversations: state.conversations.map((conversation) => (conversation.id === id ? change(conversation) : conversation)) })
}

function patchAnswer(id: string, change: (turn: Extract<Turn, { role: 'assistant' }>) => void) {
  patch(id, (conversation) => {
    const turns = [...conversation.turns]
    const last = turns[turns.length - 1]
    if (!last || last.role !== 'assistant') return conversation
    const copy = { ...last, parts: last.parts.map((part) => (part.kind === 'steps' ? { ...part, steps: part.steps.map((step) => ({ ...step })) } : { ...part })) }
    change(copy)
    turns[turns.length - 1] = copy
    return { ...conversation, turns, updated: Date.now() }
  })
}

function handle(id: string, event: Record<string, unknown>) {
  const type = event.type
  if (type === 'session') {
    if (event.session_id) patch(id, (conversation) => ({ ...conversation, sessionId: String(event.session_id) }))
    return
  }
  patchAnswer(id, (turn) => {
    const tail = turn.parts[turn.parts.length - 1]
    if (type === 'text') {
      if (tail?.kind === 'text') tail.text += String(event.text ?? '')
      else turn.parts.push({ kind: 'text', text: String(event.text ?? '') })
    } else if (type === 'break') {
      if (tail?.kind === 'text') tail.text += '\n\n'
    } else if (type === 'tool') {
      const step: Step = { id: String(event.id), label: String(event.label ?? ''), code: String(event.code ?? ''), state: 'running' }
      if (tail?.kind === 'steps') tail.steps.push(step)
      else turn.parts.push({ kind: 'steps', steps: [step] })
    } else if (type === 'tool_done') {
      for (const part of turn.parts) if (part.kind === 'steps') for (const step of part.steps) if (step.id === event.id) step.state = event.error ? 'error' : 'done'
    } else if (type === 'figure') {
      // A figure printed by run_python comes from the step that is running right now.
      let code = ''
      for (const part of turn.parts) if (part.kind === 'steps') for (const step of part.steps) if (step.state === 'running' && step.label.startsWith('run_python')) code = step.code
      turn.parts.push({ kind: 'figure', figure: event.figure as PlotlyFigureJson, caption: String(event.caption ?? ''), code })
    } else if (type === 'done') {
      const seconds = Number(event.seconds ?? 0)
      const cost = typeof event.cost_usd === 'number' ? ` · $${(event.cost_usd as number).toFixed(2)}` : ''
      turn.meta = `${seconds >= 60 ? `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s` : `${seconds} s`}${cost}`
      if (event.error) turn.error = String(event.error)
    } else if (type === 'error') {
      turn.error = String(event.message ?? 'The assistant failed.')
    }
  })
  if (type === 'done' && event.session_id) patch(id, (conversation) => ({ ...conversation, sessionId: String(event.session_id) }))
}

export const assistant = {
  subscribe(listener: () => void) { listeners.add(listener); return () => { listeners.delete(listener) } },
  get: () => state,

  open(id: string | null) { set({ activeId: id }) },
  newChat() { set({ activeId: null }) },
  remove(id: string) {
    if (state.runningId === id) controller?.abort()
    set({ conversations: state.conversations.filter((conversation) => conversation.id !== id), activeId: state.activeId === id ? null : state.activeId })
  },
  stop() { controller?.abort() },

  async ask(text: string) {
    const value = text.trim()
    if (!value || state.runningId) return
    let id = state.activeId
    if (!id || !state.conversations.some((conversation) => conversation.id === id)) {
      id = `c${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`
      const conversation: Conversation = { id, title: value.slice(0, 80), created: Date.now(), updated: Date.now(), sessionId: null, turns: [] }
      set({ conversations: [conversation, ...state.conversations], activeId: id })
    }
    const conversationId = id
    patch(conversationId, (conversation) => ({
      ...conversation,
      updated: Date.now(),
      turns: [...conversation.turns, { role: 'user', text: value }, { role: 'assistant', parts: [], running: true }],
    }))
    // Most recent first.
    set({ runningId: conversationId, conversations: [...state.conversations].sort((a, b) => b.updated - a.updated) })
    controller = new AbortController()
    try {
      const sessionId = state.conversations.find((conversation) => conversation.id === conversationId)?.sessionId ?? null
      const response = await fetch('/api/agent/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: value, session_id: sessionId }),
        signal: controller.signal,
      })
      if (!response.ok || !response.body) {
        const payload = await response.json().catch(() => null) as { detail?: string } | null
        throw new Error(payload?.detail ?? `Request failed (${response.status})`)
      }
      const reader = response.body.getReader()
      const decoder = new TextDecoder()
      let buffer = ''
      for (;;) {
        const { value: chunk, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(chunk, { stream: true })
        let boundary = buffer.indexOf('\n\n')
        while (boundary >= 0) {
          const block = buffer.slice(0, boundary)
          buffer = buffer.slice(boundary + 2)
          const data = block.split('\n').filter((line) => line.startsWith('data: ')).map((line) => line.slice(6)).join('\n')
          if (data) { try { handle(conversationId, JSON.parse(data)) } catch { /* ignore a malformed event */ } }
          boundary = buffer.indexOf('\n\n')
        }
      }
    } catch (reason) {
      const aborted = reason instanceof DOMException && reason.name === 'AbortError'
      patchAnswer(conversationId, (turn) => { turn.error = aborted ? 'Stopped.' : reason instanceof Error ? reason.message : 'The assistant failed.' })
    } finally {
      patchAnswer(conversationId, (turn) => {
        turn.running = false
        for (const part of turn.parts) if (part.kind === 'steps') for (const step of part.steps) if (step.state === 'running') step.state = 'done'
      })
      controller = null
      set({ runningId: null })
    }
  },
}

export function useAssistant() {
  return useSyncExternalStore(assistant.subscribe, assistant.get)
}
