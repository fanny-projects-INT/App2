import { lazy, Suspense, useCallback, useEffect, useMemo, useState } from 'react'
import { api, type AuthUser } from './api'
import { ErrorState, LoadingState } from './components/AsyncState'
import { MouseSelector } from './components/MouseSelector'
import { FIRST_RECORDING, recordingTabs, type RecordingTab } from './pages/recordingTabs'
import { LoginPage } from './components/LoginPage'
import { Sidebar, type PageId } from './components/Sidebar'
import { HomePage } from './pages/HomePage'
import type { MouseDataTab } from './pages/MouseDataPage'
import type { ArenaTab } from './pages/ArenaPage'
import type { MiceResponse } from './types'
import type { AlyxData } from './types'

const emptyData: MiceResponse = {
  items: [],
  totals: {
    mice: 0, behavior_sessions: 0, task_sessions: 0, ephys_sessions: 0,
    single_insertions: 0, double_insertions: 0, openfield_sessions: 0,
  },
  timeline: [],
  timeline_source: 'Alyx',
  local_db_updated: null,
}

const AllMicePage = lazy(() => import('./pages/AllMicePage').then((module) => ({ default: module.AllMicePage })))
const MouseDataPage = lazy(() => import('./pages/MouseDataPage').then((module) => ({ default: module.MouseDataPage })))
const ArenaPage = lazy(() => import('./pages/ArenaPage').then((module) => ({ default: module.ArenaPage })))
const AgentPage = lazy(() => import('./pages/AgentPage').then((module) => ({ default: module.AgentPage })))
const RecordingsCatalog = lazy(() => import('./pages/RecordingsCatalog').then((module) => ({ default: module.RecordingsCatalog })))

const pageTitles: Record<Exclude<PageId, 'home'>, string> = {
  behavior: 'Mouse data',
  openfield: 'Arena tests',
  electrophysiology: 'Recordings',
  agent: 'Agent',
}

function TopTabs({ items, active, onChange }: { items: readonly string[]; active: string; onChange: (value: string) => void }) {
  return <nav className="top-tabs" aria-label="Page tabs">{items.map((item) => <button key={item} className={active === item ? 'active' : ''} onClick={() => onChange(item)}>{item}</button>)}</nav>
}

const mouseDataTabs: readonly (MouseDataTab | 'All mice')[] = ['All mice', 'VFT sessions', 'Arena sessions', 'Session viewer', 'Behavior analysis', 'Tracking']
const arenaTabs: readonly ArenaTab[] = ['Overview', 'Sessions']
const recordingsTabs = ['All recordings', ...recordingTabs] as const

export default function App() {
  const [authenticatedUser, setAuthenticatedUser] = useState<AuthUser | null | undefined>(undefined)
  const [page, setPage] = useState<PageId>('home')
  const [data, setData] = useState<MiceResponse>(emptyData)
  const [profiles, setProfiles] = useState<Record<string, AlyxData>>({})
  const [profilesStatus, setProfilesStatus] = useState<'loading' | 'ready' | 'failed'>('loading')
  const [selectedMouse, setSelectedMouse] = useState('')
  const [loading, setLoading] = useState(true)
  // After the first load, background refreshes update the data in place instead of unmounting the page.
  const [catalogReady, setCatalogReady] = useState(false)
  const [error, setError] = useState('')
  const [reload, setReload] = useState(0)
  const refreshData = useCallback(() => setReload((value) => value + 1), [])
  const [mouseDataTab, setMouseDataTab] = useState<MouseDataTab | 'All mice'>('All mice')
  const [recordingId, setRecordingId] = useState('')
  const [openRecordingId, setOpenRecordingId] = useState<string | null>(null)
  const [recordingTab, setRecordingTab] = useState<RecordingTab>('Alignment')
  const [arenaTab, setArenaTab] = useState<ArenaTab>('Overview')
  useEffect(() => {
    const controller = new AbortController()
    api.authMe(controller.signal).then(setAuthenticatedUser).catch(() => setAuthenticatedUser(null))
    return () => controller.abort()
  }, [])
  const pageMice = useMemo(() => {
    if (page === 'electrophysiology') return data.items.filter((mouse) => mouse.ephys_sessions > 0)
    if (page === 'openfield') return data.items.filter((mouse) => mouse.openfield_sessions > 0)
    if (page === 'behavior') return data.items.filter((mouse) => mouse.behavior_sessions > 0)
    return data.items
  }, [data.items, page])

  const navigate = useCallback((nextPage: PageId) => {
    if (nextPage === 'behavior') setMouseDataTab('All mice')
    if (nextPage === 'electrophysiology') setOpenRecordingId(null)
    setPage(nextPage)
    window.history.replaceState(null, '', nextPage === 'home' ? '#' : `#${nextPage}`)
  }, [])

  useEffect(() => {
    const initial = window.location.hash.slice(1) as PageId
    if (initial && (initial === 'home' || initial in pageTitles)) setPage(initial)
  }, [])

  useEffect(() => {
    if (!authenticatedUser) return
    const controller = new AbortController()
    setLoading(true)
    setError('')
    setProfilesStatus((status) => status === 'ready' ? status : 'loading')
    const alyxTimelineRequest = api.miceAlyxTimeline(controller.signal).catch(() => null)
    const alyxCountsRequest = api.miceAlyxCounts(controller.signal).catch(() => null)
    const profilesRequest = api.miceAlyxProfiles(controller.signal).catch(() => null)
    Promise.all([api.mice(controller.signal), profilesRequest])
      .then(([response, profileResult]) => {
        setData(response)
        setCatalogReady(true)
        setProfiles(profileResult?.profiles ?? {})
        setProfilesStatus(profileResult ? 'ready' : 'failed')
        setSelectedMouse((current) => response.items.some((mouse) => mouse.mouse === current)
          ? current
          : (response.items[0]?.mouse ?? ''))
        alyxTimelineRequest.then((alyxData) => {
          if (!alyxData || controller.signal.aborted) return
          setData((current) => ({ ...current, timeline: alyxData.timeline, timeline_source: alyxData.timeline_source }))
        })
        alyxCountsRequest.then((alyxData) => {
          if (!alyxData || controller.signal.aborted) return
          const mouseKey = (value: string) => value.trim().toUpperCase().replace(/^([A-Z]+)0*(\d+)$/, (_, prefix: string, number: string) => `${prefix}${Number(number)}`)
          setData((current) => ({
            ...current,
            items: current.items.map((mouse) => ({ ...mouse, category_counts: alyxData.category_counts[mouseKey(mouse.mouse)] ?? {} })),
          }))
        })
      })
      .catch((reason: unknown) => {
        if (reason instanceof DOMException && reason.name === 'AbortError') return
        setError(reason instanceof Error ? reason.message : 'Unknown error')
      })
      .finally(() => setLoading(false))
    return () => controller.abort()
  }, [authenticatedUser, reload])

  useEffect(() => {
    if (page === 'home' || page === 'agent') return
    setSelectedMouse((current) => pageMice.some((mouse) => mouse.mouse === current)
      ? current
      : (pageMice[0]?.mouse ?? ''))
  }, [page, pageMice])

  if (authenticatedUser === undefined) return <LoadingState label="Checking session…" />
  if (authenticatedUser === null) return <LoginPage onAuthenticated={setAuthenticatedUser} />
  const logout = () => api.logout().finally(() => setAuthenticatedUser(null))
  return (
    <div className="app-shell">
      <Sidebar page={page} onNavigate={navigate} username={authenticatedUser.username} onLogout={logout} onDataRefreshed={refreshData} localDbUpdated={catalogReady ? data.local_db_updated : undefined} />
      <div className="content-shell">
        {page !== 'home' && page !== 'agent' && <header className="topbar">
          {page === 'behavior' && <TopTabs items={mouseDataTabs} active={mouseDataTab} onChange={(tab) => setMouseDataTab(tab as MouseDataTab | 'All mice')} />}
          {page === 'openfield' && <TopTabs items={arenaTabs} active={arenaTab} onChange={(tab) => setArenaTab(tab as ArenaTab)} />}
          {page === 'electrophysiology' && <TopTabs items={recordingsTabs} active={openRecordingId ? recordingTab : 'All recordings'}
            onChange={(tab) => {
              if (tab === 'All recordings') { setOpenRecordingId(null); return }
              setRecordingTab(tab as RecordingTab)
              setOpenRecordingId((current) => current ?? (recordingId || FIRST_RECORDING))
            }} />}
          <div className="topbar-actions">
            {page === 'behavior' && mouseDataTab === 'Session viewer' && <div id="session-selector-slot" />}
            {page === 'electrophysiology' ? <div id="recording-selector-slot" className="rec-selector-slot" />
              : !(page === 'behavior' && mouseDataTab === 'All mice') && <MouseSelector mice={pageMice} selected={selectedMouse} onChange={setSelectedMouse} />}
          </div>
        </header>}
        <main>
          {loading && !catalogReady ? <LoadingState label="Loading catalog…" />
            : error && !catalogReady ? <ErrorState error={error} retry={() => setReload((value) => value + 1)} />
              : page === 'home'
                ? <HomePage
                    totals={data.totals}
                    timeline={data.timeline}
                    timelineSource={data.timeline_source}
                    mice={data.items}
                    onOpenRecordings={() => navigate('electrophysiology')}
                  />
                : page === 'behavior' && mouseDataTab === 'All mice'
                  ? <Suspense fallback={<LoadingState label="Loading mice…" />}><AllMicePage mice={pageMice} timeline={data.timeline} profiles={profiles} profilesStatus={profilesStatus} selected={selectedMouse} onSelect={setSelectedMouse} onOpen={(mouse) => { setSelectedMouse(mouse); setMouseDataTab('VFT sessions') }} /></Suspense>
                : page === 'behavior'
                  ? <Suspense fallback={<LoadingState label="Loading Mouse data…" />}><MouseDataPage mouse={selectedMouse} summary={data.items.find((item) => item.mouse === selectedMouse)} cachedProfile={profiles[selectedMouse]} profilesStatus={profilesStatus} timeline={data.timeline} tab={mouseDataTab as MouseDataTab} onTabChange={setMouseDataTab} /></Suspense>
                  : page === 'electrophysiology'
                    ? <Suspense fallback={<LoadingState label="Loading recordings…" />}><RecordingsCatalog selectedId={recordingId} onSelect={setRecordingId} openId={openRecordingId} onOpenChange={setOpenRecordingId} tab={recordingTab} onTab={setRecordingTab} /></Suspense>
                  : page === 'openfield'
                    ? <Suspense fallback={<LoadingState label="Loading Arena tests…" />}><ArenaPage mouse={selectedMouse} tab={arenaTab} /></Suspense>
                    : page === 'agent'
                      ? <Suspense fallback={<LoadingState label="Loading Agent…" />}><AgentPage /></Suspense>
                      : null}
        </main>
      </div>
    </div>
  )
}
