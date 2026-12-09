"""Streamlit-only rendering helpers for the legacy dashboard (app.py).

Nothing here is used by the FastAPI backend; this module goes away with app.py.
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from dashboard.auth import USERS_FILE, AuthenticatedUser, verify_credentials
from dashboard.behavior import (
    STYLES,
    compact_progression_figure,
    info_cards_markup,
    recent_sessions,
    summary_markup,
    timeline_markup,
)
from dashboard.ephys_qc import heatmap, load_saved_rms, prepare_display_rms


def logout() -> None:
    for key in ("authenticated_user", "auth_failures", "auth_error"):
        st.session_state.pop(key, None)


def require_authentication() -> AuthenticatedUser:
    """Stop the current Streamlit run until local credentials are verified."""
    # Used only by the separate localhost-only development launcher. Never set
    # this variable on the public Streamlit service.
    if os.getenv("APP_AUTH_BYPASS") == "1" or _is_local_dev_request():
        return AuthenticatedUser("local-dev", "admin")

    current = st.session_state.get("authenticated_user")
    if isinstance(current, dict) and current.get("username") and current.get("role"):
        return AuthenticatedUser(current["username"], current["role"])

    st.html(
        """
        <style>
        .st-key-login_shell {
            width: min(420px, calc(100vw - 32px));
            max-width: 420px;
            margin: 12vh auto 0 auto;
        }
        .st-key-login_shell [data-testid="stForm"] {
            width: 100%;
        }
        </style>
        """
    )
    with st.container(key="login_shell"):
        st.markdown("## Connexion")
        if not USERS_FILE.is_file():
            st.error("Aucun compte n'est configuré. Exécutez `python scripts/manage-users.py`. ")
            st.stop()

        failures = int(st.session_state.get("auth_failures", 0))
        if failures >= 5:
            st.error("Trop de tentatives incorrectes. Fermez cet onglet et réessayez plus tard.")
            st.stop()

        with st.form("login_form", clear_on_submit=False):
            username = st.text_input("Utilisateur", autocomplete="username")
            password = st.text_input(
                "Mot de passe", type="password", autocomplete="current-password"
            )
            submitted = st.form_submit_button("Se connecter", type="primary", width="stretch")
        if st.session_state.pop("auth_error", False):
            st.error("Identifiants incorrects.")
        if submitted:
            user = verify_credentials(username, password)
            if user is None:
                st.session_state["auth_failures"] = failures + 1
                st.session_state["auth_error"] = True
            else:
                st.session_state["authenticated_user"] = {
                    "username": user.username,
                    "role": user.role,
                }
                st.session_state["auth_failures"] = 0
            st.rerun()
    st.stop()


def _is_local_dev_request() -> bool:
    """Recognize only the dedicated local development port, never the public app."""
    try:
        if int(st.get_option("server.port")) == 8512:
            return True
    except Exception:
        pass
    try:
        host = str(st.context.headers.get("Host", "")).lower()
    except Exception:
        return False
    return host in {"127.0.0.1:8512", "localhost:8512", "[::1]:8512"}


def render_account_sidebar(user: AuthenticatedUser) -> None:
    st.caption(f"Connecté : **{user.username}** · {user.role}")
    if st.button("Se déconnecter", key="auth_logout", width="stretch"):
        logout()
        st.rerun()


def render_session_info(values):
    st.html(STYLES)
    st.html('<div class="behavior-overview-grid">'+info_cards_markup(values)+'</div>')


def render_behavior_overview(mouse_id, mouse_frame, additional_values=None):
    st.html(STYLES)
    st.html(summary_markup(mouse_id, mouse_frame, additional_values))
    st.html(timeline_markup(recent_sessions(mouse_frame, limit=None)))


def render_progression_preview(plots):
    st.plotly_chart(
        compact_progression_figure(plots), width='stretch',
        key='behavior_overview_progression',
        config={'displayModeBar': False, 'displaylogo': False, 'scrollZoom': False},
    )


def render_raw_qc(session_dir, probe):
    st.markdown('<div class="subplot-title">RMS over time</div>', unsafe_allow_html=True)
    folder = Path(session_dir) / 'alf' / probe
    files = [folder / f'_iblqc_ephysTimeRmsAP.{suffix}.npy' for suffix in ('rms', 'timestamps')]
    if not all(p.exists() for p in files):
        st.info('Saved RMS is not available for this probe.')
        return
    try:
        signature = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files)
        times, values = load_saved_rms(str(folder), signature)
        times, values = prepare_display_rms(times, values)
        figure = heatmap(times, values, '', 'Time (s)', 'uV RMS')
        figure.update_layout(title=dict(text=""), margin=dict(l=65, r=60, t=20, b=45))
        st.plotly_chart(figure, width='stretch', config={'displayModeBar': False})
    except (OSError, ValueError) as exc:
        st.warning(f'Saved RMS could not be read: {exc}')
