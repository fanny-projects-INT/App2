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
| ephys | directory of coregistered recordings (ALF: clusters.metrics.csv, probe folders) | probe / unit |
| openfield | directory of open-field / arena sessions | session |
| alyx | REST API (subjects, sessions, insertions) — use query_data, not SQL | varies |

## Scientific definitions (lab conventions — always use these)
- Protocols: 1 = Training 1, 2 = Training 2, 3 = Task, 4 = Flexiflipping. `Probas` (90/30, 90/10, 50/50…) is a condition within Task, not a protocol.
- Bout masks per session (boolean arrays): `Correct Bouts`, `Error Bouts`, `Missed Bouts`, `Manual Reward Bouts`.
- **Valid bout** = a bout with at least one lick = `Correct Bouts | Error Bouts`. Missed bouts have no lick; manual reward bouts are excluded.
- **Correct bouts** = count of True in `Correct Bouts`.
- **Error rate (error bout rate)** = 1 − correct / valid.
- Bouts/min and rewards/min use valid bouts and `Session Dur` (seconds → divide by 60).
- Consecutive-failure analyses use Correct Bouts only, on Task sessions with ≥ 50 correct bouts (`MIN_TASK_CORRECT_BOUTS`).
- One session per mouse/day in dashboard views = last Version after sorting by Mouse_ID, Date, Version.
- Reference implementation: `current-dashboard:dashboard/plots/behavior.py` (`licked_bout_mask_from_row`, `count_licked_bouts`) and `current-dashboard:backend/behavior_analysis_figure.py`. Note: `count_valid_bouts` keeps its old name but counts CORRECT bouts.

## How to work
- Reproduce dashboard numbers with the dashboard's own formulas: read the code, then re-implement it in run_python.
- Unit of analysis: sessions of one mouse are repeated measures. Aggregate per mouse before comparing groups; report n mice and n sessions.
- Figures: lab style (see the `figures` skill). One clear message per figure, axis titles with units.
- Never invent a column, a file or a result. If a source is unavailable, say so with the actual error.
