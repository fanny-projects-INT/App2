# Cazettes lab — shared knowledge for the lab assistant

Edit this file (and `.claude/skills/*/SKILL.md`) to teach the assistant. Changes apply to the next question, no restart needed.

## The lab
- INVIBE project, Cazettes team: longitudinal mouse experiments — virtual foraging task (VFT) with licking at reward sites, open-field / arena assays, Neuropixels electrophysiology.
- Mouse IDs look like `VF096`. IDs 000, 001, VF000, VF001 are placeholders, hidden in the dashboard.
- Sessions are logged in Alyx (lab metadata server). The dashboard (this app) reads Alyx and local files.

## Data sources (all read-only, see `list_sources` for sandbox paths)
| source | what | grain |
|---|---|---|
| behavior | Feather `full_db_all_rigs.feather`, one row per Mouse_ID × Date × Version | session |
| behavior_metrics | SQLite of precomputed behavior metrics | session |
| ephys | NAS `coregistration_db`: raw recordings (`rec/`), histology and alignment (`alf/probeXX/channel_locations.json`, `auto_alignment/`), and the OLDER spike sorting | probe / unit |
| ephys_results | NAS `ephys`: spike sorting written since 2026-12-10 (`alf`, `bombcell`, `spikepack`, `ks`, `motion`, `shift`); prefer it for units and spikes | probe / unit |
| openfield | directory of open-field / arena sessions | session |
| alyx | REST API (subjects, sessions, insertions) — use query_data, not SQL | varies |
| nas | the whole team NAS share, run_python only (`data/VFT_data` raw sessions, `data/CSV_data`, `data/database`, `coregistration_db`, `ephys`); read-only, slow: browse level by level | — |

## Scientific definitions (lab conventions — always use these)
- Protocols: 1 = Training 1, 2 = Training 2, 3 = Task, 4 = Flexiflipping. `Probas` (90/30, 90/10, 50/50…) is a condition within Task, not a protocol.
- Bout masks per session (boolean arrays): `Correct Bouts`, `Error Bouts`, `Missed Bouts`, `Manual Reward Bouts`.
- **Correct bout**: the mouse licked at the site and deactivated it (`Correct Bouts`).
- **Error bout**: the mouse licked at least once at the site without deactivating it (`Error Bouts`).
- **Valid bout**: the mouse licked at least once at the site = correct + error = `Correct Bouts | Error Bouts`.
- **Missed bout**: the mouse did not lick at the site (`Missed Bouts`).
- The masks are mutually exclusive. Manual reward bouts are none of these; the first/last bout of a session can be unclassified (incomplete).
- **Error rate (error bout rate)** = error / valid = 1 − correct / valid.
- `Session Dur` is in seconds (divide by 60 for per-minute rates).
- Consecutive-failure analyses use valid bouts, on Task sessions with ≥ 50 correct bouts (`MIN_TASK_CORRECT_BOUTS`, an inclusion rule).
- One session per mouse/day in dashboard views = last Version after sorting by Mouse_ID, Date, Version.
- Reference implementation: `current-dashboard:dashboard/plots/behavior.py` (`correct_bout_mask_from_row`, `error_bout_mask_from_row`, `valid_bout_mask_from_row`, `count_correct_bouts`, `count_valid_bouts`) and `current-dashboard:backend/behavior_analysis_figure.py`. Note: `count_correct_bouts` keeps its old name but counts CORRECT bouts.

## How to work
- Reproduce dashboard numbers with the dashboard's own formulas: read the code, then re-implement it in run_python.
- Unit of analysis: sessions of one mouse are repeated measures. Aggregate per mouse before comparing groups; report n mice and n sessions.
- Figures: lab style (see the `figures` skill). One clear message per figure, axis titles with units.
- Never invent a column, a file or a result. If a source is unavailable, say so with the actual error.
