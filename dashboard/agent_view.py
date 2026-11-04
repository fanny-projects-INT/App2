"""Integrated Streamlit view for the local-first lab-agent."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


AGENT_VIEW_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAB_AGENT_ROOT = PROJECT_ROOT / "lab-agent"
LAB_AGENT_CONFIG = LAB_AGENT_ROOT / "config" / "settings.yaml"
LAB_AGENT_CATALOG = LAB_AGENT_ROOT / "knowledge" / "data_catalog.yaml"


def _load_agent_types():
    root = str(LAB_AGENT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent.service import LabAgentService
    from config.settings import load_settings

    return LabAgentService, load_settings


@st.cache_resource
def _agent_service(config_mtime_ns: int, catalog_mtime_ns: int):
    del config_mtime_ns, catalog_mtime_ns
    service_type, settings_loader = _load_agent_types()
    return service_type(settings_loader(LAB_AGENT_CONFIG))


def _service():
    if not LAB_AGENT_CONFIG.exists():
        raise FileNotFoundError(f"Configuration lab-agent absente : {LAB_AGENT_CONFIG}")
    return _agent_service(
        LAB_AGENT_CONFIG.stat().st_mtime_ns,
        LAB_AGENT_CATALOG.stat().st_mtime_ns,
    )


def render_agent_view(api_key: str | None = None) -> None:
    """Render the repository-aware scientific agent inside the main dashboard."""
    # Streamlit wraps a root-level chat input in a fixed bottom container. Remove
    # its default white band while keeping the input itself readable.
    st.html(
        """
        <style>
        [data-testid="stBottomBlockContainer"],
        [data-testid="stBottomBlockContainer"] > div,
        .stBottomBlockContainer,
        .stChatInputContainer {
            background: #E8EDF1 !important;
            background-color: #E8EDF1 !important;
            box-shadow: none !important;
            border-top: 0 !important;
        }
        .st-key-lab_agent_history {
            padding-top: 20px !important;
        }
        [data-testid="stBottomBlockContainer"]::before,
        [data-testid="stBottomBlockContainer"]::after {
            background: #E8EDF1 !important;
            box-shadow: none !important;
        }
        </style>
        """
    )
    try:
        service = _service()
    except ImportError as error:
        st.error(
            "The lab-agent dependencies are not installed. "
            "Run `pip install -r requirements.txt`, then restart the app."
        )
        st.caption(str(error))
        return
    except Exception as error:
        st.error(f"Unable to initialize lab-agent: {error}")
        return

    if st.session_state.get("lab_agent_view_version") != AGENT_VIEW_VERSION:
        st.session_state["lab_agent_view_version"] = AGENT_VIEW_VERSION
        st.session_state["lab_agent_messages"] = []

    effective_key = api_key or st.session_state.get("lab_agent_api_key")

    with st.container(border=False, key="lab_agent_history"):
        for message in st.session_state["lab_agent_messages"]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("Sources"):
                        for source in message["sources"]:
                            st.code(source)
                if message.get("actions"):
                    with st.expander("Actions"):
                        for action in message["actions"]:
                            st.write(f"`{action['tool']}` — {action['detail']}")

        if st.session_state.pop("lab_agent_pending_response", False):
            messages = st.session_state["lab_agent_messages"]
            if messages and messages[-1]["role"] == "user":
                history = [
                    {"role": item["role"], "content": item["content"]}
                    for item in messages[:-1]
                ]
                with st.spinner("The agent is exploring the repositories…"):
                    try:
                        response = service.ask(
                            messages[-1]["content"], history=history, api_key=effective_key
                        )
                    except Exception as error:
                        answer = f"Agent error: {error}"
                        sources, actions = [], []
                    else:
                        answer = response.answer
                        sources = [source.citation for source in response.sources]
                        actions = [
                            {"tool": action.tool, "detail": action.detail}
                            for action in response.actions
                        ]
                messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                        "actions": actions,
                    }
                )
                st.rerun()

    prompt = st.chat_input("Message the agent…", key="lab_agent_prompt")
    if prompt:
        st.session_state["lab_agent_messages"].append(
            {"role": "user", "content": prompt, "sources": [], "actions": []}
        )
        st.session_state["lab_agent_pending_response"] = True
        st.rerun()
