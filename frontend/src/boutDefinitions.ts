/** Lab definitions of bout outcomes, shown as hover hints wherever a bout count appears. */
export const BOUT_HINTS: Record<string, string> = {
  'Correct bouts': 'Correct bout: the mouse licked at the site and deactivated it',
  'Error bouts': 'Error bout: the mouse licked at least once at the site without deactivating it',
  'Valid bouts': 'Valid bout: the mouse licked at least once at the site (correct + error)',
  'Missed bouts': 'Missed bout: the mouse did not lick at the site',
  'Error rate': 'Error bouts / valid bouts = 1 − correct / valid',
}
