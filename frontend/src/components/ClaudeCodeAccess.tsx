/*
 * "Use in Claude" (2026-12-17): connect the Claude app (custom connector, OAuth sign-in with the
 * lab account, backend/lab_oauth.py) or Claude Code (personal token, backend/mcp_tokens.py) to
 * the lab MCP server (/mcp, backend/lab_mcp.py). Tokens are shown once; only hashes are stored.
 */
import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { overlayRoot } from '../appScale'

type Token = { id: string; label: string; created: string; last_used: string | null }
type Connection = { id: string; name: string; expires: number }

const day = (iso: string | null) => (iso ? new Date(iso).toLocaleDateString() : 'never')

export function ClaudeCodeAccess({ onClose }: { onClose: () => void }) {
  const [tokens, setTokens] = useState<Token[]>([])
  const [connections, setConnections] = useState<Connection[]>([])
  const [urlCopied, setUrlCopied] = useState(false)
  const [label, setLabel] = useState('')
  const [created, setCreated] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [copied, setCopied] = useState(false)
  const url = `${window.location.origin}/mcp`

  const load = () => {
    void fetch('/api/mcp/tokens').then((r) => (r.ok ? r.json() : { tokens: [] })).then((d) => setTokens(d.tokens ?? []))
    void fetch('/api/mcp/connections').then((r) => (r.ok ? r.json() : { connections: [] })).then((d) => setConnections(d.connections ?? []))
  }
  const disconnect = async (id: string) => {
    if (!window.confirm('Disconnect this app? It will ask you to sign in again.')) return
    await fetch(`/api/mcp/connections/${encodeURIComponent(id)}/disconnect`, { method: 'POST' }); load()
  }
  useEffect(() => { load() }, [])
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const create = async () => {
    setError('')
    const response = await fetch('/api/mcp/tokens', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ label: label || 'Claude Code' }) })
    const data = await response.json().catch(() => ({}))
    if (!response.ok) { setError(data.detail ?? 'Could not create a token.'); return }
    setCreated(data.token); setLabel(''); setCopied(false); load()
  }
  const revoke = async (id: string) => {
    if (!window.confirm('Revoke this token? Claude Code will lose access until you add a new one.')) return
    await fetch(`/api/mcp/tokens/${id}/revoke`, { method: 'POST' }); load()
  }
  const command = created ? `claude mcp add --transport http --scope user cazettes-lab ${url} --header "Authorization: Bearer ${created}"` : ''

  return createPortal(
    <div className="analysis-modal" role="dialog" aria-modal="true" onClick={onClose}>
      <div className="analysis-modal-box cc-box" onClick={(event) => event.stopPropagation()}>
        <header>
          <div><h4>Use the lab tools in Claude</h4></div>
          <button type="button" title="Close" aria-label="Close" onClick={onClose}>×</button>
        </header>
        <div className="cc-body">
          <p>Claude gets the same tools as this assistant: the lab repositories, the data sources, SQL, and Python on the lab server with read-only access to the NAS. Claude runs on your own Claude account; only the tools run here.</p>
          <h5>Claude app (chat, desktop, mobile)</h5>
          <ol className="cc-steps">
            <li>In Claude, open <strong>Settings → Connectors → Add custom connector</strong>.</li>
            <li>Name it <em>Cazettes lab</em> and paste this address: <code>{url}</code> <button type="button" className="cc-inline" onClick={() => { void navigator.clipboard?.writeText(url); setUrlCopied(true) }}>{urlCopied ? 'Copied' : 'Copy'}</button></li>
            <li>Click <strong>Connect</strong> and sign in with your lab app username and password.</li>
          </ol>
          {!!connections.length && (
            <table className="cc-tokens">
              <thead><tr><th>Connected app</th><th>Connected until</th><th /></tr></thead>
              <tbody>{connections.map((item) => (
                <tr key={item.id}><td>{item.name}</td><td>{new Date(item.expires * 1000).toLocaleDateString()}</td>
                  <td><button type="button" onClick={() => void disconnect(item.id)}>Disconnect</button></td></tr>
              ))}</tbody>
            </table>
          )}
          <h5>Claude Code</h5>
          <p>Create a personal token (do not share it), then run the command once.</p>
          {created ? (
            <div className="cc-created">
              <strong>Run this once in a terminal</strong> (the token is shown only now):
              <pre><code>{command}</code></pre>
              <button type="button" onClick={() => { void navigator.clipboard?.writeText(command); setCopied(true) }}>{copied ? 'Copied' : 'Copy command'}</button>
              <span>If your terminal says <code>claude</code> is not recognised (Claude Code used only from the Claude desktop app), open a session in the app's Code tab instead, paste this command and ask Claude to run it.</span>
              <span>Then start a new Claude Code session and ask, for example: “List the lab data sources.”</span>
            </div>
          ) : (
            <div className="cc-new">
              <input value={label} maxLength={60} placeholder="Name, e.g. my laptop" onChange={(event) => setLabel(event.target.value)} />
              <button type="button" onClick={() => void create()}>Create a token</button>
            </div>
          )}
          {error && <p className="cc-error">{error}</p>}
          {!!tokens.length && (
            <table className="cc-tokens">
              <thead><tr><th>Token</th><th>Created</th><th>Last used</th><th /></tr></thead>
              <tbody>{tokens.map((token) => (
                <tr key={token.id}><td>{token.label || token.id}</td><td>{day(token.created)}</td><td>{day(token.last_used)}</td>
                  <td><button type="button" onClick={() => void revoke(token.id)}>Revoke</button></td></tr>
              ))}</tbody>
            </table>
          )}
        </div>
      </div>
    </div>,
    overlayRoot(),
  )
}
