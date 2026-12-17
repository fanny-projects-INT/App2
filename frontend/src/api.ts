import type { AlyxData, AlyxSession, ArenaOverview, ArenaSession, BehaviorOverview, BehaviorSessionDetail, BehaviorSessionOption, EphysAnalysis, EphysInventory, HistologyInfo, MiceResponse, MouseSummary, ProbeScene, AlignmentKind, AutoAlignmentProfile, RecordingRow, RecordingsAtlas, RecordingsCatalog, NeuralEvent, NeuralUnit, PopulationResponse, UnitResponse, UnitWaveformResponse, AlignmentConfidence, AtlasMesh } from './types'
import type { EphysReplayData } from './components/EphysReplay'

export type AuthUser = { username: string; role: string }
export type CacheStatus = { enabled: boolean; refreshing: boolean; interval_minutes: number; last_refresh: string | null; next_refresh: string | null }

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, cache: window.location.port === '5173' ? 'no-store' : 'default' })
  if (!response.ok) {
    const body = await response.json().catch(() => null) as { detail?: string } | null
    throw new Error(body?.detail ?? `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal })
  if (!response.ok) {
    const payload = await response.json().catch(() => null) as { detail?: string } | null
    throw new Error(payload?.detail ?? `Request failed (${response.status})`)
  }
  return response.json() as Promise<T>
}

export const api = {
  authMe: (signal?: AbortSignal) => getJson<AuthUser>('/api/auth/me', signal),
  login: (username: string, password: string, signal?: AbortSignal) =>
    postJson<AuthUser>('/api/auth/login', { username, password }, signal),
  logout: (signal?: AbortSignal) => postJson<{ ok: boolean }>('/api/auth/logout', {}, signal),
  cacheStatus: (signal?: AbortSignal) => getJson<CacheStatus>('/api/cache/status', signal),
  cacheRefresh: (signal?: AbortSignal) => postJson<CacheStatus>('/api/cache/refresh', {}, signal),
  mice: (signal?: AbortSignal) => getJson<MiceResponse>('/api/mice', signal),
  miceAlyxTimeline: (signal?: AbortSignal) => getJson<{ timeline: MiceResponse['timeline']; timeline_source: string }>('/api/mice/alyx/timeline', signal),
  miceAlyxCounts: (signal?: AbortSignal) => getJson<{ category_counts: Record<string, Record<string, number>> }>('/api/mice/alyx/counts', signal),
  miceAlyxProfiles: (signal?: AbortSignal) => getJson<{ profiles: Record<string, AlyxData> }>('/api/mice/alyx/profiles', signal),
  mouseSummary: (mouse: string, signal?: AbortSignal) =>
    getJson<MouseSummary>(`/api/mice/${encodeURIComponent(mouse)}/summary`, signal),
  behaviorOverview: (mouse: string, signal?: AbortSignal) =>
    getJson<BehaviorOverview>(`/api/mice/${encodeURIComponent(mouse)}/behavior`, signal),
  behaviorSessions: async (mouse: string, signal?: AbortSignal) =>
    (await getJson<{ items: BehaviorSessionOption[] }>(`/api/mice/${encodeURIComponent(mouse)}/behavior/sessions`, signal)).items,
  behaviorAnalysisCards: (mouse: string, signal?: AbortSignal) =>
    getJson<import('./components/BehaviorAnalysisCards').AnalysisCards>(`/api/mice/${encodeURIComponent(mouse)}/behavior/analysis?layout=cards`, signal),
  behaviorAnalysis: async (mouse: string, signal?: AbortSignal) =>
    (await getJson<{ figure: unknown }>(`/api/mice/${encodeURIComponent(mouse)}/behavior/analysis`, signal)).figure,
  behaviorSession: (mouse: string, date: string, version: string, signal?: AbortSignal) =>
    getJson<BehaviorSessionDetail>(`/api/mice/${encodeURIComponent(mouse)}/behavior/sessions/${date}/${encodeURIComponent(version)}`, signal),
  behaviorEphysReplay: (mouse: string, date: string, version: string, signal?: AbortSignal) =>
    getJson<{ data: EphysReplayData | null; reason: string | null }>(`/api/mice/${encodeURIComponent(mouse)}/behavior/sessions/${date}/${encodeURIComponent(version)}/ephys-replay`, signal),
  alyx: (mouse: string, signal?: AbortSignal, section = 'all') =>
    getJson<AlyxData>(`/api/mice/${encodeURIComponent(mouse)}/alyx?section=${section}`, signal),
  alyxSessionList: (mouse: string, signal?: AbortSignal) =>
    getJson<AlyxData>(`/api/mice/${encodeURIComponent(mouse)}/alyx/sessions`, signal),
  alyxSessionDetail: (mouse: string, sessionId: string, signal?: AbortSignal) =>
    getJson<{ available: boolean; reason?: string; session?: AlyxSession }>(`/api/mice/${encodeURIComponent(mouse)}/alyx/sessions/${encodeURIComponent(sessionId)}`, signal),
  alyxSessionMetrics: (mouse: string, sessionId: string, signal?: AbortSignal) =>
    getJson<{ available: boolean; reason?: string; metrics?: Partial<AlyxSession> }>(`/api/mice/${encodeURIComponent(mouse)}/alyx/sessions/${encodeURIComponent(sessionId)}/metrics`, signal),
  arena: (mouse: string, signal?: AbortSignal) =>
    getJson<ArenaOverview>(`/api/mice/${encodeURIComponent(mouse)}/arena`, signal),
  arenaSession: (mouse: string, assay: string, date: string, signal?: AbortSignal) =>
    getJson<ArenaSession>(`/api/mice/${encodeURIComponent(mouse)}/arena/sessions/${encodeURIComponent(assay)}/${date}`, signal),
  agentMessage: (prompt: string, history: Array<{ role: string; content: string }>, signal?: AbortSignal) =>
    postJson<{ answer: string; sources: string[]; actions: Array<{ tool: string; detail: string }>; online: boolean }>('/api/agent/messages', { prompt, history }, signal),
  ephys: (mouse: string, signal?: AbortSignal) =>
    getJson<EphysInventory>(`/api/mice/${encodeURIComponent(mouse)}/ephys`, signal),
  histology: (mouse: string, signal?: AbortSignal) =>
    getJson<HistologyInfo>(`/api/mice/${encodeURIComponent(mouse)}/ephys/histology`, signal),
  probeScene: (mouse: string, date: string, probe: string, signal?: AbortSignal) =>
    getJson<ProbeScene>(`/api/mice/${encodeURIComponent(mouse)}/ephys/probes?date=${encodeURIComponent(date)}&probe=${encodeURIComponent(probe)}`, signal),
  recordings: (signal?: AbortSignal) => getJson<RecordingsCatalog>('/api/recordings', signal),
  /** ``manualShift`` (µm, multiple of 50, > 0 towards the surface) moves the manual alignment along the track; omitted keeps the saved one. */
  setAlignmentChoice: (mouse: string, date: string, probe: string, choice: AlignmentKind, manualShift?: number) => postJson<RecordingRow>(`/api/recordings/${encodeURIComponent(mouse)}/${date}/${encodeURIComponent(probe)}/alignment-choice`, manualShift === undefined ? { choice } : { choice, manual_shift_um: manualShift }),
  setAlignmentConfidence: (mouse: string, date: string, probe: string, confidence: AlignmentConfidence | null, note?: string) => postJson<RecordingRow>(`/api/recordings/${encodeURIComponent(mouse)}/${date}/${encodeURIComponent(probe)}/alignment-confidence`, { confidence, note: note ?? null }),
  recordingAutoAlignment: (mouse: string, date: string, probe: string, signal?: AbortSignal) => getJson<AutoAlignmentProfile>(`/api/recordings/${encodeURIComponent(mouse)}/${date}/${encodeURIComponent(probe)}/auto-alignment`, signal),
  recordingsAtlasRegion: (acronym: string, signal?: AbortSignal) => getJson<AtlasMesh>(`/api/recordings/atlas/region/${encodeURIComponent(acronym)}`, signal),
  recordingsAtlas: (signal?: AbortSignal) => getJson<RecordingsAtlas>('/api/recordings/atlas?v=flat2', signal), // bump v when the atlas payload changes (served with a 1-day cache)
  ephysPopulation: (mouse: string, date: string, probe: string, event: string, signal?: AbortSignal) =>
    getJson<PopulationResponse>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}/population?event=${encodeURIComponent(event)}`, signal),
  ephysRms: (mouse: string, date: string, probe: string, signal?: AbortSignal) =>
    getJson<{ figure: unknown; units_figure: unknown; units_error: string | null }>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}/rms`, signal),
  ephysUnits: (mouse: string, date: string, probe: string, signal?: AbortSignal) =>
    getJson<{ units: NeuralUnit[]; events: NeuralEvent[] }>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}/units`, signal),
  ephysUnit: (mouse: string, date: string, probe: string, unit: number, event: string, signal?: AbortSignal) =>
    getJson<UnitResponse>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}/units/${unit}?event=${encodeURIComponent(event)}`, signal),
  ephysUnitWaveform: (mouse: string, date: string, probe: string, unit: number, signal?: AbortSignal) =>
    getJson<UnitWaveformResponse>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}/units/${unit}/waveform`, signal),
  ephysAnalysis: (mouse: string, date: string, probe: string, activity: boolean, signal?: AbortSignal, profileMetric = '') =>
    getJson<EphysAnalysis>(`/api/mice/${encodeURIComponent(mouse)}/ephys/sessions/${date}/${encodeURIComponent(probe)}?activity=${activity}${profileMetric ? `&profile_metric=${encodeURIComponent(profileMetric)}` : ''}`, signal),
}
