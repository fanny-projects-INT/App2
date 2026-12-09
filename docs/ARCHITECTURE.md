# Repository structure

The global navigation includes an **Agent** view implemented by
`dashboard/agent_view.py`. It loads the independent `lab-agent/` project and
connects its read-only repository tools, local SQLite search index and OpenAI
Agents SDK orchestration to the main Streamlit session.

`dashboard/auth.py` supplies the PBKDF2 credential verification shared by
FastAPI and Streamlit. Accounts live in the Git-ignored `.secrets/users.json`.
`scripts/manage-users.py` is the interactive account-management entry point.

React + FastAPI is the main application. `app.py` remains the legacy Streamlit
entry point and `dashboard` contains reusable scientific code.

```text
frontend/                      React + TypeScript application
backend/                       FastAPI API and production web entry point
app.py                         Legacy Streamlit entry point
dashboard/                     Domain logic and UI helpers
lab-agent/                     Local-first scientific agent MVP
dashboard/plots/               Reusable figure builders
assets/components/             Custom Streamlit web components
scripts/                       Windows launch and installation helpers
tests/                         Regression suite
docs/                          Maintainer documentation
```

## Dashboard modules

| Module | Responsibility |
| --- | --- |
| `alyx.py` | Alyx-backed mouse and session UI |
| `alyx_client.py` | Read-only Alyx connection and requests |
| `alyx_normalization.py` | Conversion of Alyx payloads into display rows |
| `arena.py` | OFT/LDT metrics and their local cache file |
| `behavior.py` | Behavior overview cards and figures |
| `ephys_qc.py` | Loading and rendering saved electrophysiology QC |
| `histology.py` | Histology transforms and image sampling |
| `ui.py` | Shared tabs, empty states and background prefetching |
| `plots/behavior.py` | Behavior calculations and plot builders |
| `plots/probe.py` | Electrophysiology probe profile figures |

`app.py` composes these modules. Modules inside `dashboard` must not import
`app.py`, so they remain independently testable.

## Local-only directories

- `.venv/` contains the recreatable Python environment.
- `.secrets/` holds `secrets.toml` (API keys, Alyx account) and `users.json`
  (dashboard accounts); it is ignored by Git except the example file.
  `dashboard/app_config.py` is the only place that knows these paths
  (override the folder with `APP_CONFIG_DIR`).
- `logs/` is created by the Windows launcher and may be deleted when the app is
  stopped.

Use `.secrets/secrets.example.toml` as the credential template. Never commit
the populated `secrets.toml` file.

## Commands

```powershell
.\START_LOCAL_DEV.cmd
.\START_PUBLIC_APP.cmd
.\START_STREAMLIT_LEGACY.cmd
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`START_PUBLIC_APP.cmd` remains the stable double-click launcher. Its PowerShell
implementation and setup helpers live directly in `scripts/`.
