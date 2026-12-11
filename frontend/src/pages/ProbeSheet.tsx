import type { ReactNode } from 'react'
import type { RecordingRow, RecordingsAtlas } from '../types'
import { AtlasStage, fmtDate } from './RecordingsCatalog'

type Level = 'ok' | 'warn' | 'bad' | 'none'

/** One line of the sheet: a status dot, what is checked, its value and a short note. */
function Check({ level, label, value, note }: { level: Level; label: string; value: ReactNode; note?: ReactNode }) {
  return <div className={`sheet-check ${level}`}>
    <i aria-hidden="true" />
    <span className="sheet-label">{label}</span>
    <span className="sheet-value">{value}</span>
    {note && <span className="sheet-note">{note}</span>}
  </div>
}

const fmtUm = (value: number) => `${value > 0 ? '+' : value < 0 ? '−' : '±'}${Math.abs(Math.round(value))} µm`

/** What each check says about the probe, from the recordings catalog row. */
function checks(row: RecordingRow) {
  const sorting: Level = row.results === 'outdated' || row.results === 'missing' ? 'bad' : row.results ? 'ok' : 'none'
  const sortingText = { reprocessed: 'Reprocessed', original: 'Original', outdated: 'Outdated', missing: 'Missing' }[row.results ?? 'missing']

  const residual = row.sync.residual_ms ?? null
  const sync: Level = !row.sync.available ? 'bad' : row.sync.qc_pass === false ? 'bad' : residual === null ? 'warn' : residual < 1 ? 'ok' : residual < 5 ? 'warn' : 'bad'

  const used = row.alignment?.used ?? (row.auto_alignment.available ? 'auto' : 'manual')
  const shift = row.alignment?.manual_shift_um ?? 0
  const decided = Boolean(row.alignment?.choice)
  const align: Level = !row.histology.has_channel_locations && !row.auto_alignment.available ? 'bad' : decided ? 'ok' : row.auto_alignment.review_required ? 'warn' : 'ok'

  const drift = row.motion.drift_um ?? null
  const motion: Level = drift === null ? 'none' : drift < 20 ? 'ok' : drift < 50 ? 'warn' : 'bad'

  const good = row.units.good ?? 0
  const units: Level = !row.units.available ? 'bad' : good >= 20 ? 'ok' : good > 0 ? 'warn' : 'bad'

  const bouts = row.behavior?.correct_bouts ?? null
  const session: Level = bouts === null ? 'none' : bouts >= 50 ? 'ok' : bouts > 0 ? 'warn' : 'bad'

  return { sorting, sortingText, sync, residual, used, shift, decided, align, drift, motion, good, units, bouts, session }
}

export function ProbeSheet({ row, atlas, atlasError }: { row: RecordingRow; atlas: RecordingsAtlas | null; atlasError: string }) {
  const c = checks(row)
  const levels = [c.sorting, c.sync, c.align, c.motion, c.units, c.session]
  const verdict: Level = levels.includes('bad') ? 'bad' : levels.includes('warn') ? 'warn' : 'ok'
  const verdictText = { ok: 'Ready for analysis', warn: 'Usable, check the flagged points', bad: 'Not ready', none: '' }[verdict]
  const regions = [...row.units.regions].filter((item) => item.good > 0).sort((a, b) => b.good - a.good)
  const top = Math.max(1, ...regions.map((item) => item.good))
  const g = row.geometry

  return <div className="probe-sheet">
    <AtlasStage atlas={atlas} atlasError={atlasError} rows={[row]} selected={row} className="full" plain />
    <div className="sheet-side">
      <header className={`sheet-verdict ${verdict}`}>
        <i aria-hidden="true" />
        <div>
          <strong>{verdictText}</strong>
          <span>{row.mouse} · {fmtDate(row.date)} · {row.probe}{row.duration_min ? ` · ${Math.round(row.duration_min)} min` : ''}</span>
        </div>
      </header>

      <section className="sheet-block">
        <Check level={c.sorting} label="Spike sorting" value={c.sortingText}
          note={c.sorting === 'bad' && row.results === 'outdated' ? 'depths, waveforms and RMS are wrong until rerun' : row.sorted_at ? `sorted ${fmtDate(row.sorted_at)}` : undefined} />
        <Check level={c.sync} label="Behavior sync" value={c.residual === null ? (row.sync.available ? '—' : 'No sync') : `Δ ${c.residual.toFixed(2)} ms`}
          note={row.sync.available ? `QC ${row.sync.qc_pass ? 'pass' : 'fail'}${row.sync.drift_ppm != null ? ` · clock ${row.sync.drift_ppm.toFixed(1)} ppm` : ''}` : undefined} />
        <Check level={c.align} label="Alignment" value={c.used === 'auto' ? 'Auto' : c.shift ? `Manual ${fmtUm(c.shift)}` : 'Manual'}
          note={c.decided ? 'chosen' : row.auto_alignment.review_required ? 'review required' : row.auto_alignment.p_good != null ? `confidence ${Math.round(row.auto_alignment.p_good * 100)} %` : undefined} />
        <Check level={c.motion} label="Drift" value={c.drift === null ? '—' : `${Math.round(c.drift)} µm`}
          note={row.motion.drift_max_um != null ? `worst ${Math.round(row.motion.drift_max_um)} µm` : 'no motion estimate'} />
        <Check level={c.units} label="Good units" value={row.units.available ? `${c.good} / ${row.units.total ?? '—'}` : '—'}
          note={row.units.available ? `${row.units.mua ?? 0} MUA · ${row.units.noise ?? 0} noise` : 'no units'} />
        <Check level={c.session} label="Correct bouts" value={c.bouts ?? '—'} />
      </section>

      {regions.length > 0 && <section className="sheet-block">
        <h4>Good units by region</h4>
        <div className="sheet-regions">
          {regions.slice(0, 9).map((item) => <div key={item.acronym} className="sheet-region" title={`${item.acronym}: ${item.good} good of ${item.total}`}>
            <span>{item.acronym}</span>
            <b style={{ width: `${(item.good / top) * 100}%` }} className={item.target ? 'target' : ''} />
            <em>{item.good}</em>
          </div>)}
        </div>
      </section>}

      {g && <section className="sheet-block sheet-track">
        <h4>Track</h4>
        <div><span>θ</span><b>{g.theta_deg.toFixed(1)}°</b></div>
        <div><span>φ</span><b>{g.phi_deg.toFixed(0)}°</b></div>
        <div><span>Depth</span><b>{Math.round(g.depth_mm * 1000)} µm</b></div>
        <div><span>AP</span><b>{g.entry.ap.toFixed(2)} mm</b></div>
        <div><span>ML</span><b>{g.entry.ml.toFixed(2)} mm</b></div>
        <div><span>DV tip</span><b>{g.tip.dv.toFixed(2)} mm</b></div>
      </section>}
    </div>
  </div>
}
