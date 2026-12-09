export function LoadingState({ label }: { label?: string }) {
  return (
    <div className="async-state" role="status" data-label={label}>
      <span className="spinner" aria-hidden="true" />
      <span>Loading…</span>
    </div>
  )
}

export function ErrorState({ error, retry }: { error: string; retry?: () => void }) {
  return (
    <div className="error-state" role="alert">
      <strong>Could not load data</strong>
      <span>{error}</span>
      {retry && <button onClick={retry}>Retry</button>}
    </div>
  )
}
