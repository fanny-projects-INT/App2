export type MouseSummary = {
  mouse: string
  latest_session: string | null
  latest_behavior_session?: string | null
  behavior_sessions: number
  task_sessions: number
  ephys_sessions: number
  openfield_sessions: number
  protocol_counts: Record<string, number>
  category_counts?: Record<string, number>
}

export type HomeTotals = {
  mice: number
  behavior_sessions: number
  task_sessions: number
  ephys_sessions: number
  single_insertions: number
  double_insertions: number
  openfield_sessions: number
}

export type TimelineEvent = {
  date: string
  mouse: string
  kind: 'VFT' | 'Ephys' | 'Arena' | string
  label: string
}

export type MiceResponse = {
  items: MouseSummary[]
  totals: HomeTotals
  timeline: TimelineEvent[]
  timeline_source: string
  local_db_updated: string | null
}

export type InfoCard = { label: string; value: string }
export type BehaviorOverview = {
  mouse: string
  cards: InfoCard[]
  protocol_counts: Array<{ protocol: number; label: string; count: number }>
  timeline: Array<{ date: string; version: string; protocol: number | null; label: string }>
}
export type BehaviorSessionOption = { date: string; version: string; protocol: string; label: string; has_ephys?: boolean }
export type BehaviorSessionDetail = {
  mouse: string
  date: string
  version: string
  cards: InfoCard[]
  figures: Record<string, unknown>
  replay_duration?: number
  replay_html?: string | null
  has_video?: boolean
  video_sync?: { behavior_times: number[]; video_times: number[] } | null
}
export type AlyxSession = Record<string, string | number | boolean | null>
export type AlyxData = {
  available: boolean
  reason?: string
  profile?: InfoCard[]
  np_recordings?: number
  np_habituations?: number
  subject?: AlyxSession
  sessions?: AlyxSession[]
  arena?: AlyxSession[]
  tracking_figure?: unknown
}
export type ArenaMetric = { label: string; value: string; color: string }
export type ArenaOverview = {
  cards: InfoCard[]
  metrics: Record<string, ArenaMetric[]>
  errors: string[]
  sessions: Array<{ mouse: string; assay: string; date: string; label: string }>
}
export type ArenaSession = {
  cards: InfoCard[]
  metrics: ArenaMetric[]
  errors: string[]
  has_video: boolean
  overlay_html?: string | null
  sidecar_html?: string | null
}
export type EphysInventory = {
  mouse: string
  sessions: Array<{ date: string; probes: Array<{ probe: string; source: string }> }>
}
export type ProbeScene = {
  figure?: unknown | null
  reason?: string | null
  sessions: Array<{ date: string; probes: string[]; good_units: number; bouts?: number | null }>
}
export type HistologyInfo = {
  available: boolean
  count: number
  width?: number
  height?: number
  channels: number[]
}
export type EphysAnalysis = {
  cards: InfoCard[]
  quality_figure?: unknown
  selectivity_figure?: unknown
  raw_qc_figure?: unknown
  raw_qc_error?: string | null
  activity_figure?: unknown
  peri_bout_figure?: unknown
  profile_figure?: unknown
  profile_metric: string
  profile_metrics: string[]
  units: Array<Record<string, unknown>>
  unit_count: number
  replay?: BehaviorSessionDetail | null
  histology_available: boolean
}

/* Recordings catalog (All recordings tab) */
export type BregmaPoint = { ap: number; ml: number; dv: number }
export type RecordingSegment = { acronym: string; name: string; color: string; target: string | null; from_um: number; to_um: number }
/** [unit id, axial µm, firing rate Hz, amplitude µV, region acronym] */
export type RecordingGoodUnit = [number, number, number | null, number | null, string]
export type AlignmentKind = 'manual' | 'auto'
export type RecordingRow = {
  id: string
  mouse: string
  date: string
  probe: string
  duration_min: number | null
  /** Where the spike-sorting results come from: reprocessed (ephys/), original, outdated (sorted with the unfiltered-analyzer bug) or missing. */
  results?: 'reprocessed' | 'original' | 'outdated' | 'missing'
  /** Day the spike-sorting results in use were written (YYYY-MM-DD). */
  sorted_at?: string | null
  histology: { source: string; aligned: boolean; aligned_at: string | null; alignments: number; has_xyz_picks?: boolean; has_channel_locations?: boolean }
  units: {
    available: boolean
    total: number | null; good: number | null; mua: number | null; noise: number | null; non_soma: number | null
    targets: Record<string, number | null>
    other: number | null
    regions: Array<{ acronym: string; good: number; total: number; target: string | null }>
    good_units: RecordingGoodUnit[]
    medians: Record<string, number | null>
  }
  motion: { available: boolean; drift_um?: number | null; drift_max_um?: number | null; time_min?: number[]; depths_um?: number[]; traces?: number[][] }
  sync: {
    available: boolean; qc_pass?: boolean; drift_ppm?: number | null; offset_s?: number | null
    residual_ms?: number | null; residual_p95_ms?: number | null; match_fraction?: number | null
    matched_events?: number | null; behavior_version?: string | number | null; qc_reasons?: string[]
  }
  auto_alignment: {
    available: boolean; status?: string; review_required?: boolean; method?: string
    offset_um?: number | null; scale?: number | null; p_good?: number | null; valid_fraction?: number | null
    has_figure?: boolean; segments?: RecordingSegment[]; shank_ccf?: number[][]; shank_regions?: string[]; shank_colors?: string[]
  }
  /** Alignment the regions, units and track come from; ``choice`` is set once someone chose it. */
  alignment?: {
    used: AlignmentKind; choice?: AlignmentKind; manual_shift_um?: number; decided_at?: string; decided_by?: string; delta_um?: number | null
    /** How coherent the Alignment tab is (histology, decoders, units, RMS), rated by hand. */
    confidence?: AlignmentConfidence; confidence_note?: string; confidence_at?: string; confidence_by?: string
  }
  /** Behavior of the recording day, joined from the VFT database. */
  behavior?: { correct_bouts: number | null }
  geometry: {
    entry_ccf: number[]; tip_ccf: number[]; entry: BregmaPoint; tip: BregmaPoint
    depth_mm: number; theta_deg: number; phi_deg: number; fit_rmse_um: number
  } | null
  segments: RecordingSegment[]
  shank_ccf: number[][]
  shank_regions: string[]
  shank_colors: string[]
}
export type RecordingsCatalog = { items: RecordingRow[]; errors: Array<{ id: string; error: string }>; targets: string[] }
export type AtlasMesh = { acronym: string; name: string; color: string; ap: number[]; dv: number[]; ml: number[]; i: number[]; j: number[]; k: number[] }
export type RecordingsAtlas = {
  available: boolean
  brain: AtlasMesh | null
  regions: Record<string, AtlasMesh>
  bregma: { ap: number; dv: number; ml: number }
  lambda?: { ap: number; dv: number; ml: number }
  shape: number[]
  resolution_um: number
}

/* Auto-alignment card (Recording viewer › Summary) */
export type CosmosSegment = { acronym: string; color: string; from_um: number; to_um: number }
export type AlignmentPlacement = {
  segments: RecordingSegment[]; cosmos: CosmosSegment[]
  /** Regions along the straight track beyond both probe ends (< 0 below the tip, above the top site), for shift previews. */
  context?: { segments: RecordingSegment[]; cosmos: CosmosSegment[] } | null
}
export type DecoderProfile = {
  label: string; segments: CosmosSegment[]; confidence: Array<[number, number]>
  /** Mean log-probability per channel, auto minus current (> 0: prefers the auto-alignment). */
  delta: number | null; prefers: 'auto' | 'current' | 'tie' | null
  /** Every class, and per depth the probability of each (same order) for the stacked plot. */
  classes: Array<{ acronym: string; color: string }>; stack: Array<[number, number[]]>
}
export type AutoAlignmentProfile = {
  available: boolean; offset_um: number | null; p_good: number | null; review_required: boolean
  histology: AlignmentPlacement; current: AlignmentPlacement; auto: AlignmentPlacement; p_good_profile: Array<[number, number]>
  /** Saved AP-band RMS, depth × time image (surface at the top). */
  rms: { image: string; from_um: number; to_um: number; minutes: number | null; vmin: number; vmax: number; profile: Array<[number, number]> } | null
  decoders: Partial<Record<'xgb' | 'tf', DecoderProfile>>
  verdict: 'confirmed' | 'rejected' | 'uncertain' | 'similar' | null; margin: number
}

/* Population and Units tabs (Recording viewer) */
export type NeuralEvent = { key: string; label: string }
export type PopulationResponse = {
  event: string; events: NeuralEvent[]; trials: Record<string, number>; total_trials: number; good_units: number
  regions: Array<{ region: string; units: number }>; regions_figure: unknown; units_figure: unknown
}
export type NeuralUnit = {
  unit_id: number; bombcell_label: string; brain_region: string | null; region: string | null; depth_um: number | null
  num_spikes?: number | null; firing_rate: number | null; snr: number | null; presence_ratio: number | null
  rp_contamination: number | null; amplitude_median: number | null; drift_ptp?: number | null
}
export type UnitResponse = { waveform_figure: unknown; acg_figure: unknown; raster_figure: unknown; psth_figure: unknown; trials: number; valid_trials: number }
export type UnitWaveformResponse = { waveform_figure: unknown; raw_spikes: number }

export type AlignmentConfidence = 'high' | 'medium' | 'low'
