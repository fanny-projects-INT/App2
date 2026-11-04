from __future__ import annotations

import streamlit as st

from agent.service import LabAgentService
from config.settings import load_settings


st.set_page_config(page_title="lab-agent", page_icon="🧠", layout="wide")


@st.cache_resource
def get_service() -> LabAgentService:
    return LabAgentService(load_settings())


service = get_service()
st.title("🧠 lab-agent")
st.caption("Assistant scientifique local-first — MVP en lecture seule")

with st.sidebar:
    st.subheader("État")
    st.write("Agent IA", "🟢 configuré" if service.online else "🟠 mode local")
    st.write("Documents indexés", service.index.document_count())
    st.write("Repositories", ", ".join(service.connector.repository_names) or "aucun")
    st.write("Sandbox", "🔒 désactivé")
    if st.button("Synchroniser maintenant", use_container_width=True):
        reports = service.sync()
        changed = sum(report.updated + report.removed for report in reports)
        st.success(f"Synchronisation terminée ({changed} changement(s)).")
    with st.expander("Limites du MVP"):
        st.markdown(
            "- NAS et Alyx non connectés\n"
            "- catalogue expérimental non alimenté\n"
            "- exécution de code désactivée\n"
            "- recherche lexicale, sans embeddings"
        )

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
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

if prompt := st.chat_input("Posez une question sur vos repositories locaux…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Recherche et analyse…"):
            history = [
                {"role": item["role"], "content": item["content"]}
                for item in st.session_state.messages[:-1]
            ]
            try:
                response = service.ask(prompt, history)
            except Exception as exc:  # displayed as an actionable UI error
                st.error(f"Impossible d'interroger l'agent : {exc}")
            else:
                st.markdown(response.answer)
                citations = [source.citation for source in response.sources]
                actions = [
                    {"tool": action.tool, "detail": action.detail} for action in response.actions
                ]
                if citations:
                    with st.expander("Sources"):
                        for citation in citations:
                            st.code(citation)
                if actions:
                    with st.expander("Actions"):
                        for action in actions:
                            st.write(f"`{action['tool']}` — {action['detail']}")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "sources": citations,
                        "actions": actions,
                    }
                )

