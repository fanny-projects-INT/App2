# INVIBE behavior & electrophysiology dashboard

A React + TypeScript frontend (`frontend/`) served by a FastAPI backend
(`backend/`). The backend reuses the Python scientific code in `dashboard/` and
reads the behavioral Feather database directly. See
[docs/REACT_FASTAPI_MIGRATION.md](docs/REACT_FASTAPI_MIGRATION.md) for the API
scope and validation commands, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
for the repository layout.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location frontend
npm install
Set-Location ..
.\START_LOCAL_DEV.cmd
```

## Local user login

The public application is protected by a login form before dashboard data or
the Agent page is rendered. Accounts are stored locally in
`.secrets/users.json`; passwords are never stored directly and are derived
with PBKDF2-HMAC-SHA256. The file is ignored by Git.

Create or replace a user interactively:

```powershell
.\.venv\Scripts\python.exe scripts\manage-users.py alice --role user
.\.venv\Scripts\python.exe scripts\manage-users.py admin --role admin
```

Sessions expire after 12 hours of inactivity or when users sign out. Five
failed attempts temporarily lock the client address.

### Local development without repeated login

For visual testing, run [`START_LOCAL_DEV.cmd`](START_LOCAL_DEV.cmd). It opens
React at `http://127.0.0.1:5173` and FastAPI on port `8000`, does not start
Cloudflare Tunnel, and uses a development-only authentication bypass. Keep the
public launcher `START_PUBLIC_APP.cmd` for the protected version on port 8501;
never set `APP_AUTH_BYPASS=1` on that public process.

The public launcher builds React, serves it from FastAPI on port `8501`, then
uses the existing Cloudflare tunnel.

## Data sources

Defaults:

- behavior: `\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather`
- ephys/Brainreg root: `\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db`
- open field root: `F:\Behavior`

They can be overridden without changing the code:

```powershell
$env:APP_EPHYS_ROOT = "D:\ephys"
$env:APP_OPENFIELD_ROOT = "D:\behavior"
$env:APP_ATLAS_DIR = "C:\Users\me\.brainglobe\allen_mouse_25um_v1.2"
.\START_PUBLIC_APP.cmd
```

## Local configuration

API keys and the server Alyx account live in `.secrets/secrets.toml` (ignored by
Git; start from `.secrets/secrets.example.toml`). The file is read again on each
request, so no restart is needed after editing it.

```toml
OPENAI_API_KEY = "..."
ANTHROPIC_API_KEY = "..."

[alyx]
username = "your-alyx-username"
password = "your-alyx-password"
```

`OPENAI_API_KEY` and `ANTHROPIC_API_KEY` may also come from the environment.
Set `APP_CONFIG_DIR` to keep these files in another folder.

## Agent

The **Agent** page embeds the local-first project in [`lab-agent/`](lab-agent/README.md).
It uses the OpenAI Agents SDK with validated read-only tools to search, list and
read the configured local repositories, inspect uncommitted Git changes and cite
its source files. Its local SQLite index is refreshed before each question. If
`OPENAI_API_KEY` is unavailable, it remains usable as a local code search.
Generated-code execution, NAS access and Alyx catalog access remain disabled in
this MVP. The page also hosts the Claude lab assistant (`backend/claude_agent.py`),
which needs `ANTHROPIC_API_KEY`.

## Alyx

The configured Alyx account is used for all visitors. A shared cache keeps the
eight mice with the newest Behavior sessions; other mice load on demand. Lab-wide
timeline and category counts are cached for five minutes. Caches reset when the
server restarts. The connection uses `ALYX_URL` and `ALYX_LAB` from the
environment or the built-in defaults.

## Electrophysiology

For each mouse, fitted channel locations are discovered below:

`YYYY_MM_DD\alf\probeNN\channel_locations.json`

The IBL coordinates are converted from ML/AP/DV relative to Bregma into Allen
CCF space. Tracks from the same session use the same color, while the line style
distinguishes probes. Each track is rendered as a straight total-least-squares
3D fit inside the Allen mouse brain root mesh (`meshes\997.obj`).

The RMS quality-control heatmap loads the saved
`alf/<probe>/_iblqc_ephysTimeRmsAP.rms.npy` and its timestamps directly; there is
no raw recording read. Code is in `dashboard/ephys_qc.py`.

## Arena session metrics

Opening Arena tests checks the selected mouse's analyzed OFT/LDT sessions.
The app calculates metrics directly from `remapped_cropped_*_clean.csv`,
OFT `*_behavior.csv`, and the clean video's exact frame rate. Results are
saved atomically as `arena_metrics.json` in each session directory. Later visits
reuse this file; changes to source file paths, sizes, modification times, or the
algorithm version invalidate it. A missing clean video uses the reference 50 Hz
fallback, recorded as `fps_source` in the result.

`dashboard/arena.py` reuses the formulas from
`lp/analyse/visualisation_metriques.ipynb`: OFT calibration 16 pixels/cm,
center 300–700 px, likelihood threshold 0.5 and the same interpolation/smoothing;
LDT uses visibility of neck, torso and tail_base to identify the dark box.
OFT/LDT calculations were checked against the existing VF087 SQLite export.
Local results take precedence over legacy SQLite results for the same mouse,
assay and date. SQLite remains a fallback for sessions whose analyzed inputs are
absent and is not modified. SIT calculation is not defined in the reference
pipeline; existing SIT metrics can be shown, but raw videos alone do not generate
metrics.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
