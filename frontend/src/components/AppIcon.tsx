export type AppIconName = 'home' | 'behavior' | 'ephys' | 'arena' | 'agent' | 'chevron' | 'mouse' | 'calendar' | 'clock'

export function AppIcon({ name }: { name: AppIconName }) {
  const common = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.8, strokeLinecap: 'round' as const, strokeLinejoin: 'round' as const }
  return <svg className="app-icon" viewBox="0 0 24 24" aria-hidden="true" {...common}>
    {name === 'home' && <><path d="M4 11.2 12 4l8 7.2" /><path d="M6.5 10v9h11v-9M10 19v-5h4v5" /></>}
    {name === 'behavior' && <path d="M6 18v-5M12 18V9M18 18V5" />}
    {name === 'ephys' && <path d="M2.5 13h4l1.8-3 2.2 8 3-13 2.3 10 1.7-4 1.5 2h2.5" />}
    {name === 'arena' && <><rect x="3.5" y="7" width="17" height="12" rx="2.5" /><circle cx="12" cy="13" r="3" /></>}
    {name === 'agent' && <><rect x="4" y="4" width="16" height="16" rx="2" /><path d="M9 11h.01M15 11h.01M9.5 15h5" /></>}
    {name === 'chevron' && <path d="m7 9 5 5 5-5" />}
    {name === 'mouse' && <><path d="M4.5 16c0-3.9 3.1-7 7.2-7 3.3 0 5.7 2.1 6.6 4.8l1.4.5c.6.2.6 1 0 1.2l-1.5.5C17.4 18.6 15 20 11.7 20H6.8a2.3 2.3 0 0 1-2.3-2.3z" /><circle cx="13" cy="8.2" r="2.3" /><path d="M4.6 17.5c-1.4.1-2.1.9-2.1 2" /><path d="M15.8 13.6h.01" /></>}
    {name === 'calendar' && <><rect x="3.5" y="5" width="17" height="15" rx="2.5" /><path d="M3.5 9.5h17M8 3v4M16 3v4" /></>}
    {name === 'clock' && <><circle cx="12" cy="12" r="8.5" /><path d="M12 7.5V12l3 2" /></>}
  </svg>
}
