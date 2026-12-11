/** Sections of one recording, shown as top-bar tabs next to "All recordings". Kept apart from
 * RecordingPage so the top bar can list them without loading the page's code. */
export const recordingTabs = ['Summary', 'Alignment', 'Session replay', 'Activity', 'Units', 'Quality control', 'Histology'] as const
export type RecordingTab = typeof recordingTabs[number]

/** Opening a recording tab with no probe selected opens the first row of the recordings table. */
export const FIRST_RECORDING = '__first__'
