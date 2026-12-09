import { useState, type FormEvent } from 'react'
import { api, type AuthUser } from '../api'

export function LoginPage({ onAuthenticated }: { onAuthenticated: (user: AuthUser) => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  const submit = (event: FormEvent) => {
    event.preventDefault()
    setLoading(true); setError('')
    api.login(username, password)
      .then(onAuthenticated)
      .catch((reason: Error) => setError(reason.message))
      .finally(() => setLoading(false))
  }

  return <main className="login-page">
    <form className="login-card" onSubmit={submit}>
      <h1>Sign in</h1>
      <label>Username<input autoFocus autoComplete="username" value={username} onChange={(event) => setUsername(event.target.value)} /></label>
      <label>Password<input type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} /></label>
      {error && <p role="alert">{error}</p>}
      <button type="submit" disabled={loading || !username || !password}>{loading ? 'Signing in…' : 'Sign in'}</button>
    </form>
  </main>
}
