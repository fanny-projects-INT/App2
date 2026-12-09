export function PlaceholderPage({ title }: { title: string }) {
  return (
    <section className="page placeholder-page">
      <p className="eyebrow">{title}</p>
      <h1>{title}</h1>
      <div className="placeholder-card">This page has not been migrated yet</div>
    </section>
  )
}
