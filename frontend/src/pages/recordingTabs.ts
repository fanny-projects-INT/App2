/** Sections of one recording, shown as top-bar tabs next to "All recordings". Kept apart from
 * RecordingPage so the top bar can list them without loading the page's code. */
export const recordingTabs = ['Summary', 'Alignment', 'Session replay', 'Population', 'Units', 'Quality control', 'Histology'] as const
export type RecordingTab = typeof recordingTabs[number]
