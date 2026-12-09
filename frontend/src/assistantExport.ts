/*
 * Export one assistant answer as a runnable Python script or Jupyter notebook (2026-12-04).
 * Every successful run_python step is kept in order; sandbox mounts (/mnt/data/N) are replaced
 * by the lab paths, and figures printed as PLOTLY_FIGURE lines are shown with Plotly.
 */
import type { Conversation, Part } from './assistantStore'

export type SandboxPath = { name: string; mount: string; path: string }

const SHIM = `import builtins as _builtins
_print = _builtins.print


def print(*args, **kwargs):  # figures printed for the assistant open in Plotly
    if args and isinstance(args[0], str) and args[0].startswith("PLOTLY_FIGURE:"):
        import plotly.io as pio
        pio.from_json(args[0][len("PLOTLY_FIGURE:"):]).show()
        return
    _print(*args, **kwargs)`

function steps(parts: Part[]) {
  const codes: string[] = []
  for (const part of parts) if (part.kind === 'steps') for (const step of part.steps) {
    if (step.label.startsWith('run_python') && step.code.trim() && step.state !== 'error') codes.push(step.code)
  }
  return codes
}

function localize(code: string, paths: SandboxPath[]) {
  // Longest mounts first so /mnt/data/1 never matches inside /mnt/data/10.
  return [...paths].sort((a, b) => b.mount.length - a.mount.length).reduce((text, item) => text.split(item.mount).join(item.path), code)
}

function answerText(parts: Part[]) {
  return parts.filter((part): part is Extract<Part, { kind: 'text' }> => part.kind === 'text').map((part) => part.text.trim()).filter(Boolean).join('\n\n')
}

function save(name: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = Object.assign(document.createElement('a'), { href: url, download: name })
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function slug(text: string) {
  return text.toLowerCase().normalize('NFD').replace(/[^\w\s-]/g, '').trim().replace(/\s+/g, '-').slice(0, 48) || 'analysis'
}

export function exportAnswer(conversation: Conversation, answerIndex: number, paths: SandboxPath[], format: 'py' | 'ipynb') {
  const answer = conversation.turns[answerIndex]
  const question = conversation.turns[answerIndex - 1]
  if (!answer || answer.role !== 'assistant') return
  const prompt = question?.role === 'user' ? question.text : conversation.title
  const codes = steps(answer.parts).map((code) => localize(code, paths))
  const date = new Date().toISOString().slice(0, 10)
  const header = [
    `Lab assistant analysis — exported ${date}`,
    `Question: ${prompt}`,
    'Each block below was run by the assistant in the analysis sandbox; data paths point to the lab sources.',
    'Requires pandas, numpy, pyarrow, scipy (and plotly to display figures).',
  ]
  const name = `${date}-${slug(prompt)}`
  if (format === 'py') {
    const body = codes.length
      ? codes.map((code, index) => `# %% Step ${index + 1}\n${code.trim()}\n`).join('\n\n')
      : '# The assistant did not run any Python for this answer.\n'
    const summary = answerText(answer.parts).split('\n').map((line) => `# ${line}`.trimEnd()).join('\n')
    save(`${name}.py`, `"""\n${header.join('\n')}\n"""\n\n${SHIM}\n\n\n${body}\n\n# %% Assistant answer\n${summary}\n`, 'text/x-python')
    return
  }
  const lines = (text: string) => text.split('\n').map((line, index, all) => (index < all.length - 1 ? `${line}\n` : line))
  const cells = [
    { cell_type: 'markdown', metadata: {}, source: lines(`# ${prompt}\n\n${header.slice(0, 1).concat(header.slice(2)).join('  \n')}`) },
    { cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: lines(SHIM) },
    ...codes.map((code) => ({ cell_type: 'code', metadata: {}, execution_count: null, outputs: [], source: lines(code.trim()) })),
    { cell_type: 'markdown', metadata: {}, source: lines(`## Assistant answer\n\n${answerText(answer.parts)}`) },
  ]
  const notebook = { nbformat: 4, nbformat_minor: 5, metadata: { kernelspec: { name: 'python3', display_name: 'Python 3', language: 'python' }, language_info: { name: 'python' } }, cells }
  save(`${name}.ipynb`, JSON.stringify(notebook, null, 1), 'application/x-ipynb+json')
}

export function downloadText(name: string, content: string) {
  save(name, content, 'text/plain')
}
