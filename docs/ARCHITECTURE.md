# Repository structure

The application is a React + TypeScript frontend served by a FastAPI backend.
The backend's `*_bridge.py` modules adapt the scientific code in `dashboard/`
to JSON endpoints; `dashboard/` has no UI framework dependency.

```text
frontend/                      React + TypeScript application
backend/                       FastAPI API and production web entry point
dashboard/                     Data access, analysis and Plotly figure builders
dashboard/plots/               Behavior and probe figure builders
lab-agent/                     Local-first scientific agent (independent project)
scripts/                       Windows launchers, account and Alyx maintenance helpers
tests/                         Regression suite
docs/                          Maintainer documentation
```

## Backend

| Module | Responsibility |
| --- | --- |
| `main.py` | FastAPI app, routes, login, static frontend |
| `catalog.py` | Lightweight mouse/session catalog for navigation |
| `data_cache.py` | Local mirrors and snapshots of NAS data |
| `behavior_bridge.py` | Behavior figures, sessions and replay |
| `behavior_analysis_figure.py` | Layout of the behavior analysis cards |
| `ephys_bridge.py` | Probe analysis, probe scene, histology and ephys replay |
| `recordings_bridge.py` | Recordings catalog, atlas meshes and alignment choices |
| `arena_bridge.py` | Arena tests (OFT/LDT/SIT) metrics and video overlays |
| `alyx_bridge.py` | Alyx profiles, sessions and lab timeline |
| `agent_bridge.py`, `claude_agent.py` | Agent page: OpenAI lab agent and Claude assistant |

## Dashboard modules

| Module | Responsibility |
| --- | --- |
| `app_config.py` | Paths of the local configuration in `.secrets/` |
| `auth.py` | PBKDF2 password records and credential checks |
| `alyx_client.py` | Read-only Alyx connection and requests |
| `alyx_normalization.py` | Conversion of Alyx payloads into display rows |
| `alyx_store.py` | Shared per-account Alyx cache and lab-wide queries |
| `arena.py` | OFT/LDT metrics and their local cache file |
| `arena_overlay.py` | Skeleton and behaviour-label overlays for arena videos |
| `behavior.py` | Recent sessions list and combined failure curve |
| `ephys.py` | Probe analysis loading, region colours and ephys figures |
| `ephys_qc.py` | Saved RMS quality-control heatmap |
| `histology.py` | Histology transforms and image sampling |
| `plots/behavior.py` | Behavior calculations (bouts, licks, failures, fits) |
| `plots/behavior_figures.py` | Behavior Plotly figures and session replay payload |
| `plots/probe.py` | Electrophysiology probe profile figures |

Accounts live in the Git-ignored `.secrets/users.json`;
`scripts/manage-users.py` is the interactive account-management entry point.

## Local-only directories

- `.venv/` contains the recreatable Python environment.
- `.secrets/` holds `secrets.toml` (API keys, Alyx account) and `users.json`
  (dashboard accounts); it is ignored by Git except the example file.
  `dashboard/app_config.py` is the only place that knows these paths
  (override the folder with `APP_CONFIG_DIR`).
- `.cache/` holds local mirrors of NAS data; it may be deleted.
- `logs/` is created by the Windows launcher and may be deleted when the app is
  stopped.

Use `.secrets/secrets.example.toml` as the credential template. Never commit
the populated `secrets.toml` file.

## Commands

```powershell
.\START_LOCAL_DEV.cmd
.\START_PUBLIC_APP.cmd
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`START_PUBLIC_APP.cmd` remains the stable double-click launcher. Its PowerShell
implementation and setup helpers live directly in `scripts/`.
