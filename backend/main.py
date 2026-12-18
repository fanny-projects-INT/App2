from contextlib import asynccontextmanager
import os
from pathlib import Path
import re
import secrets
from threading import Lock
import threading
import time
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from backend.catalog import CatalogService
from backend.behavior_bridge import BehaviorService, correct_bouts_by_session
from backend.alyx_bridge import AlyxService
from backend.arena_bridge import ArenaService
from backend.agent_bridge import AgentService
from backend.data_cache import DEFAULT_CACHE_DIR, SnapshotStore, register_mirror, update_mirror
from backend.ephys_bridge import EphysService, alignment_in_use, casefold_path, discover
from backend.recordings_bridge import RecordingsService
from backend.config import Settings
from backend.lab_mcp import LabMcpEndpoint
from backend.lab_oauth import LabOAuthProvider, login_endpoints
from backend.mcp_tokens import TokenStore
from backend.models import AgentRequest, AgentStreamRequest, AlignmentChoice, AlignmentConfidence, AuthLogin, HealthResponse, MouseSummary, MiceResponse
from dashboard.auth import AuthenticatedUser, USERS_FILE, verify_credentials


SESSION_COOKIE = "cazette_session"
SESSION_SECONDS = 12 * 60 * 60


def create_app(
    service: CatalogService | None = None,
    behavior_service: BehaviorService | None = None,
    alyx_service: AlyxService | None = None,
    arena_service: ArenaService | None = None,
    agent_service: AgentService | None = None,
    ephys_service: EphysService | None = None,
    require_auth: bool = False,
    auth_users_file: Path = USERS_FILE,
    snapshots: SnapshotStore | None = None,
    mcp_tokens: TokenStore | None = None,
    mcp_oauth: LabOAuthProvider | None = None,
) -> FastAPI:
    catalog = service or CatalogService(Settings.from_environment())
    behavior = behavior_service or BehaviorService(catalog.settings.behavior_db, catalog.settings.behavior_video_root, catalog.settings.ephys_root)
    alyx = alyx_service or AlyxService()
    arena = arena_service or ArenaService(catalog.settings)
    agent = agent_service or AgentService()
    # Without an explicit store (tests), every read goes straight to the sources.
    store = snapshots or SnapshotStore(None)
    ephys = ephys_service or EphysService(catalog.settings, snapshots=store)
    recordings = RecordingsService(catalog.settings.ephys_root, catalog.settings.atlas_dir, ephys.index)
    _register_snapshots(store, catalog, alyx)
    store.register("recordings", recordings.catalog)
    # Lab tools for Claude Code / the Claude app (2026-12-17), see backend/lab_mcp.py.
    tokens = mcp_tokens or TokenStore()
    oauth = mcp_oauth or LabOAuthProvider()
    mcp_endpoint = LabMcpEndpoint(tokens, oauth)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.start()
        if store.enabled:
            # Histology crop and contrast of every mouse, computed once and saved locally, so the first
            # visit of the Histology tab does not wait ~15 s.
            threading.Thread(target=ephys.warm_histology, name="histology-warmup", daemon=True).start()
        async with mcp_endpoint.run():
            yield
        store.stop()

    app = FastAPI(title="Cazettes Lab API", version="0.1.0", lifespan=lifespan)
    sessions: dict[str, tuple[AuthenticatedUser, float]] = {}
    failed_logins: dict[str, tuple[int, float]] = {}
    auth_lock = Lock()
    auth_bypass = os.getenv("APP_AUTH_BYPASS") == "1"


    def current_user(request: Request) -> AuthenticatedUser | None:
        if auth_bypass or not require_auth:
            return AuthenticatedUser("local-dev", "admin")
        token = request.cookies.get(SESSION_COOKIE, "")
        now = time.time()
        with auth_lock:
            record = sessions.get(token)
            if record is None:
                return None
            user, expires_at = record
            if expires_at <= now:
                sessions.pop(token, None)
                return None
            sessions[token] = (user, now + SESSION_SECONDS)
            return user

    @app.middleware("http")
    async def protect_api(request: Request, call_next):
        public_paths = {"/api/health", "/api/auth/login"}
        if request.url.path.startswith("/api/") and request.url.path not in public_paths:
            user = current_user(request)
            if user is None:
                return JSONResponse({"detail": "Authentication required"}, status_code=401)
            request.state.authenticated_user = user
        return await call_next(request)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def check_credentials(username: str, password: str, client: str) -> AuthenticatedUser:
        """App account check with the shared brute-force limit (app login and OAuth sign-in)."""
        now = time.time()
        with auth_lock:
            failures, blocked_until = failed_logins.get(client, (0, 0.0))
        if blocked_until > now:
            raise HTTPException(status_code=429, detail="Trop de tentatives. Réessayez dans quelques minutes.")
        try:
            user = verify_credentials(username, password, auth_users_file)
        except (OSError, ValueError) as error:
            raise HTTPException(status_code=503, detail="La configuration des comptes est indisponible.") from error
        if user is None:
            with auth_lock:
                failures += 1
                failed_logins[client] = (failures, now + 300 if failures >= 5 else 0.0)
            raise HTTPException(status_code=401, detail="Identifiants incorrects.")
        with auth_lock:
            failed_logins.pop(client, None)
        return user

    def oauth_sign_in(username: str, password: str, client: str) -> str:
        try:
            return check_credentials(username, password, client).username
        except HTTPException as error:
            raise ValueError(error.detail) from error

    @app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/api/auth/login")
    def login(credentials: AuthLogin, request: Request, response: Response) -> dict:
        if auth_bypass or not require_auth:
            return {"username": "local-dev", "role": "admin"}
        client = request.client.host if request.client else "unknown"
        user = check_credentials(credentials.username, credentials.password, client)
        now = time.time()
        token = secrets.token_urlsafe(32)
        with auth_lock:
            sessions[token] = (user, now + SESSION_SECONDS)
        forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
        response.set_cookie(
            SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
            secure=request.url.scheme == "https" or forwarded_proto == "https",
            samesite="strict", path="/",
        )
        return {"username": user.username, "role": user.role}

    @app.get("/api/auth/me")
    def authenticated_user(request: Request) -> dict:
        user = request.state.authenticated_user
        return {"username": user.username, "role": user.role}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response) -> dict:
        token = request.cookies.get(SESSION_COOKIE, "")
        with auth_lock:
            sessions.pop(token, None)
        response.delete_cookie(SESSION_COOKIE, path="/")
        return {"ok": True}

    @app.get("/api/mice", response_model=MiceResponse)
    def mice() -> MiceResponse:
        return store.get("catalog")

    @app.get("/api/cache/status")
    def cache_status() -> dict:
        return store.status()

    @app.post("/api/cache/refresh")
    def cache_refresh() -> dict:
        store.request_refresh()
        return {**store.status(), "requested": True}

    @app.get("/api/mice/alyx")
    def mice_alyx() -> dict:
        alyx_timeline = store.get("alyx_timeline")
        alyx_counts = store.get("alyx_counts")
        def mouse_key(value: str) -> str:
            rendered = str(value or "").strip().upper()
            match = re.fullmatch(r"([A-Z]+)0*(\d+)", rendered)
            return f"{match.group(1)}{int(match.group(2))}" if match else rendered
        return {"timeline": alyx_timeline or [], "timeline_source": "Alyx" if alyx_timeline is not None else "Alyx unavailable", "category_counts": {mouse_key(mouse): values for mouse, values in (alyx_counts or {}).items()}}

    @app.get("/api/mice/alyx/timeline")
    def mice_alyx_timeline() -> dict:
        timeline = store.get("alyx_timeline")
        return {"timeline": timeline or [], "timeline_source": "Alyx" if timeline is not None else "Alyx unavailable"}

    @app.get("/api/mice/alyx/counts")
    def mice_alyx_counts() -> dict:
        counts = store.get("alyx_counts") or {}
        def mouse_key(value: str) -> str:
            rendered = str(value or "").strip().upper()
            match = re.fullmatch(r"([A-Z]+)0*(\d+)", rendered)
            return f"{match.group(1)}{int(match.group(2))}" if match else rendered
        return {"category_counts": {mouse_key(mouse): values for mouse, values in counts.items()}}

    @app.get("/api/mice/alyx/profiles")
    def mice_alyx_profiles() -> dict:
        return {"profiles": store.get("alyx_profiles")}

    @app.get("/api/mice/{mouse}/summary", response_model=MouseSummary)
    def mouse_summary(mouse: str) -> MouseSummary:
        if store.enabled:
            wanted = mouse.strip().casefold()
            summary = next((item for item in store.get("catalog").items if item.mouse.casefold() == wanted), None)
        else:
            summary = catalog.mouse_summary(mouse)
        if summary is None:
            raise HTTPException(status_code=404, detail="Mouse not found")
        return summary

    @app.get("/api/mice/{mouse}/behavior")
    def behavior_overview(mouse: str) -> dict:
        try:
            payload = behavior.overview(mouse)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        if payload is None:
            raise HTTPException(status_code=404, detail="Behavior data not found")
        return payload

    @app.get("/api/mice/{mouse}/behavior/sessions")
    def behavior_sessions(mouse: str) -> dict:
        try:
            items = behavior.sessions(mouse)
        except FileNotFoundError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        return {"items": items}

    @app.get("/api/mice/{mouse}/behavior/analysis")
    def behavior_analysis(mouse: str, layout: str | None = None) -> dict:
        if layout == "cards" and hasattr(behavior, "analysis_cards"):
            cards = behavior.analysis_cards(mouse)
            if cards is None:
                raise HTTPException(status_code=404, detail="Behavior analysis unavailable")
            return cards
        figure = behavior.analysis(mouse)
        if figure is None:
            raise HTTPException(status_code=404, detail="Behavior analysis unavailable")
        return {"figure": figure}

    @app.get("/api/mice/{mouse}/behavior/sessions/{date}/{version}")
    def behavior_session(mouse: str, date: str, version: str) -> dict:
        payload = behavior.session(mouse, date, version)
        if payload is None:
            raise HTTPException(status_code=404, detail="Behavior session not found")
        return payload

    @app.get("/api/mice/{mouse}/behavior/sessions/{date}/{version}/ephys-replay")
    def behavior_ephys_replay(mouse: str, date: str, version: str) -> dict:
        try:
            return ephys.session_replay(mouse, date, version)
        except OSError as error:
            raise HTTPException(status_code=503, detail=f"Probe files are unavailable: {error}") from error

    @app.get("/api/mice/{mouse}/behavior/sessions/{date}/{version}/video")
    def behavior_session_video(mouse: str, date: str, version: str):
        path = behavior.session_video(mouse, date, version)
        if path is None:
            raise HTTPException(status_code=404, detail="Behavior session video not found")
        media_types = {".mp4": "video/mp4", ".webm": "video/webm", ".avi": "video/x-msvideo"}
        return FileResponse(path, media_type=media_types.get(path.suffix.casefold(), "application/octet-stream"))

    @app.get("/api/mice/{mouse}/alyx")
    def alyx_mouse_data(mouse: str, section: str = "all") -> dict:
        if section == "profile":
            return alyx.mouse_profile(mouse)
        if section == "tracking":
            return alyx.mouse_tracking(mouse)
        if section not in {"all", "sessions", "tracking"}:
            raise HTTPException(status_code=400, detail="Unknown Alyx section")
        return alyx.mouse_data(mouse)

    @app.get("/api/mice/{mouse}/alyx/sessions")
    def alyx_mouse_sessions(mouse: str) -> dict:
        return alyx.mouse_session_list(mouse)

    @app.get("/api/mice/{mouse}/alyx/sessions/{session_id}/metrics")
    def alyx_mouse_session_metrics(mouse: str, session_id: UUID) -> dict:
        return alyx.mouse_session_metrics(mouse, str(session_id))

    @app.get("/api/mice/{mouse}/alyx/sessions/{session_id}")
    def alyx_mouse_session_detail(mouse: str, session_id: UUID) -> dict:
        return alyx.mouse_session_detail(mouse, str(session_id))

    @app.get("/api/mice/{mouse}/arena")
    def arena_overview(mouse: str) -> dict:
        payload = arena.overview(mouse)
        if payload is None:
            raise HTTPException(status_code=404, detail="Arena data not found")
        return payload

    @app.get("/api/mice/{mouse}/arena/sessions/{assay}/{date}")
    def arena_session(mouse: str, assay: str, date: str) -> dict:
        payload = arena.session(mouse, assay, date)
        if payload is None:
            raise HTTPException(status_code=404, detail="Arena session not found")
        return payload

    @app.get("/api/mice/{mouse}/arena/sessions/{assay}/{date}/video")
    def arena_video(mouse: str, assay: str, date: str):
        path = arena.video(mouse, assay, date)
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="Arena video not found")
        return FileResponse(path, media_type="video/mp4", filename=path.name)

    @app.post("/api/agent/messages")
    def agent_message(request: AgentRequest) -> dict:
        prompt = request.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt is required")
        return agent.ask(prompt, [item.model_dump() for item in request.history[-8:]])

    app.add_route("/mcp", mcp_endpoint, include_in_schema=False)
    # OAuth for the Claude app's custom connectors (2026-12-17), see backend/lab_oauth.py.
    app.router.routes.extend(mcp_endpoint.oauth_routes())
    app.add_route("/oauth/login", login_endpoints(oauth, oauth_sign_in), methods=["GET", "POST"], include_in_schema=False)

    @app.get("/api/mcp/connections")
    def mcp_connections(request: Request) -> dict:
        return {"connections": oauth.connections(request.state.authenticated_user.username)}

    @app.post("/api/mcp/connections/{client_id}/disconnect")
    def mcp_disconnect(client_id: str, request: Request) -> dict:
        if not oauth.disconnect(request.state.authenticated_user.username, client_id):
            raise HTTPException(status_code=404, detail="Unknown connection")
        return {"disconnected": client_id}

    # Personal tokens for the MCP server: each user manages their own.
    @app.get("/api/mcp/tokens")
    def mcp_tokens_list(request: Request) -> dict:
        user = request.state.authenticated_user
        return {"tokens": tokens.list(user.username)}

    @app.post("/api/mcp/tokens")
    def mcp_tokens_create(request: Request, body: dict | None = None) -> dict:
        user = request.state.authenticated_user
        try:
            return tokens.create(user.username, str((body or {}).get("label") or ""))
        except ValueError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error

    @app.post("/api/mcp/tokens/{token_id}/revoke")
    def mcp_tokens_revoke(token_id: str, request: Request) -> dict:
        user = request.state.authenticated_user
        if not tokens.revoke(user.username, token_id):
            raise HTTPException(status_code=404, detail="Unknown token")
        return {"revoked": token_id}

    # Claude lab assistant (2026-12-04): streamed answers, see backend/claude_agent.py.
    @app.get("/api/agent/status")
    def agent_status() -> dict:
        from backend import claude_agent
        return claude_agent.status()

    @app.post("/api/agent/stream")
    def agent_stream(request: AgentStreamRequest) -> StreamingResponse:
        prompt = request.prompt.strip()
        if not prompt:
            raise HTTPException(status_code=422, detail="Prompt is required")
        from backend import claude_agent
        return StreamingResponse(
            claude_agent.stream(prompt[:20000], request.session_id),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/recordings")
    def recordings_catalog() -> dict:
        try:
            payload = store.get("recordings")
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        # Behavior of the recording day (correct bouts from the VFT feather), joined at read time: cheap and always current.
        bouts = correct_bouts_by_session(catalog.settings.behavior_db)
        items = [{**item, "behavior": {"correct_bouts": bouts.get((str(item["mouse"]).upper(), str(item["date"])[:10]))}}
                 for item in payload.get("items", [])]
        return {**payload, "items": items}

    @app.get("/api/recordings/atlas")
    def recordings_atlas() -> JSONResponse:
        return JSONResponse(recordings.atlas.meshes(), headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/recordings/atlas/region/{acronym}")
    def recordings_atlas_region(acronym: str) -> JSONResponse:
        if not re.fullmatch(r"[A-Za-z0-9/\-]{1,20}", acronym):
            raise HTTPException(400, "Invalid area")
        mesh = recordings.atlas.region_mesh(acronym)
        if mesh is None:
            raise HTTPException(404, f"No atlas mesh for {acronym}")
        return JSONResponse(mesh, headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/recordings/atlas/dorsal.png")
    def recordings_dorsal() -> Response:
        payload = recordings.atlas.dorsal_png()
        if payload is None:
            raise HTTPException(status_code=404, detail="Atlas not found")
        return Response(content=payload, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.get("/api/recordings/atlas/coronal/{index}.png")
    def recordings_coronal(index: int) -> Response:
        payload = recordings.atlas.coronal_png(index)
        if payload is None:
            raise HTTPException(status_code=404, detail="Atlas slice not found")
        return Response(content=payload, media_type="image/png", headers={"Cache-Control": "private, max-age=86400"})

    @app.post("/api/recordings/{mouse}/{date}/{probe}/alignment-choice")
    def recordings_alignment_choice(mouse: str, date: str, probe: str, payload: AlignmentChoice, request: Request) -> dict:
        """Choose the manual or the auto alignment for a probe; everything downstream follows."""
        user = getattr(request.state, "authenticated_user", None)
        try:
            recordings.set_alignment_choice(mouse, date, probe, payload.choice, getattr(user, "username", None) or "unknown", payload.manual_shift_um)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except OSError as error:
            raise HTTPException(status_code=503, detail=f"Could not save the choice on the NAS: {error}") from error
        # Update only this probe in the snapshots (a full NAS rescan takes tens of seconds).
        index = ephys.index()
        match = (index["mouse"].astype(str) == mouse) & (index["date"] == date) & (index["probe"] == probe)
        if not match.any():
            raise HTTPException(status_code=404, detail="Recording not found")
        current = index[match].iloc[0]
        if current["source"] == "IBL adjusted":
            manual = casefold_path(Path(current["session_dir"]), "alf", probe, "channel_locations.json")
            path, kind = alignment_in_use(Path(current["session_dir"]), probe, manual)
            index = index.copy()
            index.loc[match, "path"] = str(path)
            index.loc[match, "alignment"] = kind
            store.update("ephys_index", lambda _old: index)
        row = recordings.summarize_one(next(index[match].itertuples(index=False)))
        store.update("recordings", lambda value: {**value, "items": [row if item["id"] == row["id"] else item for item in value["items"]]})
        return row

    @app.post("/api/recordings/{mouse}/{date}/{probe}/alignment-confidence")
    def recordings_alignment_confidence(mouse: str, date: str, probe: str, payload: AlignmentConfidence, request: Request) -> dict:
        """Rate the coherence of the Alignment tab for a probe (saved with the manual / auto choice)."""
        user = getattr(request.state, "authenticated_user", None)
        try:
            recordings.set_alignment_confidence(mouse, date, probe, payload.confidence, payload.note, getattr(user, "username", None) or "unknown")
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except OSError as error:
            raise HTTPException(status_code=503, detail=f"Could not save the confidence on the NAS: {error}") from error
        index = ephys.index()
        match = (index["mouse"].astype(str) == mouse) & (index["date"] == date) & (index["probe"] == probe)
        if not match.any():
            raise HTTPException(status_code=404, detail="Recording not found")
        row = recordings.summarize_one(next(index[match].itertuples(index=False)))
        store.update("recordings", lambda value: {**value, "items": [row if item["id"] == row["id"] else item for item in value["items"]]})
        return row

    @app.get("/api/recordings/{mouse}/{date}/{probe}/auto-alignment")
    def recordings_auto_alignment_profile(mouse: str, date: str, probe: str) -> dict:
        payload = recordings.auto_alignment_profile(mouse, date, probe)
        if payload is None:
            raise HTTPException(status_code=404, detail="No auto-alignment for this recording")
        return payload

    @app.get("/api/recordings/{mouse}/{date}/{probe}/auto-alignment.png")
    def recordings_auto_alignment(mouse: str, date: str, probe: str) -> FileResponse:
        path = recordings.auto_alignment_figure(mouse, date, probe)
        if path is None:
            raise HTTPException(status_code=404, detail="Auto-alignment figure not found")
        return FileResponse(path, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/mice/{mouse}/ephys")
    def ephys_inventory(mouse: str) -> dict:
        payload = ephys.inventory(mouse)
        if payload is None:
            raise HTTPException(status_code=404, detail="Ephys data not found")
        return payload

    @app.get("/api/mice/{mouse}/ephys/histology")
    def ephys_histology(mouse: str) -> dict:
        return ephys.histology_info(mouse)

    @app.get("/api/mice/{mouse}/ephys/probes")
    def ephys_probe_scene(mouse: str, date: str | None = None, probe: str | None = None) -> dict:
        return ephys.probe_scene(mouse, date, probe)

    @app.get("/api/mice/{mouse}/ephys/histology/{index}.png")
    def ephys_histology_slice(mouse: str, index: int, channel: str = "merge", preview: bool = False) -> Response:
        payload = ephys.histology_slice(mouse, index, channel, preview)
        if payload is None:
            raise HTTPException(status_code=404, detail="Histology slice not found")
        return Response(content=payload, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})

    def _neural(call):
        try:
            payload = call()
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except LookupError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
        if payload is None:
            raise HTTPException(status_code=404, detail="Ephys insertion not found")
        return payload

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/population")
    def ephys_population(mouse: str, date: str, probe: str, event: str = "arrival") -> dict:
        return _neural(lambda: ephys.population(mouse, date, probe, event))

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/rms")
    def ephys_rms(mouse: str, date: str, probe: str) -> dict:
        return _neural(lambda: ephys.rms(mouse, date, probe))

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/raw.png")
    def ephys_raw(mouse: str, date: str, probe: str, t: float = 0.0, w: int = 1000) -> Response:
        image, info = _neural(lambda: ephys.raw_snippet(mouse, date, probe, t, w))
        headers = {"Cache-Control": "private, max-age=3600", "X-Raw-Start": str(info["start_s"]),
                   "X-Raw-Window": str(info["window_s"]), "X-Raw-Duration": str(info["duration_s"])}
        return Response(content=image, media_type="image/png", headers=headers)

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/units")
    def ephys_units(mouse: str, date: str, probe: str) -> dict:
        return _neural(lambda: ephys.units(mouse, date, probe))

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/units/{unit_id}/waveform")
    def ephys_unit_waveform(mouse: str, date: str, probe: str, unit_id: int) -> dict:
        return _neural(lambda: ephys.unit_waveform(mouse, date, probe, unit_id))

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}/units/{unit_id}")
    def ephys_unit(mouse: str, date: str, probe: str, unit_id: int, event: str = "arrival") -> dict:
        return _neural(lambda: ephys.unit(mouse, date, probe, unit_id, event))

    @app.get("/api/mice/{mouse}/ephys/sessions/{date}/{probe}")
    def ephys_analysis(mouse: str, date: str, probe: str, activity: bool = True, profile_metric: str | None = None) -> dict:
        try:
            payload = ephys.analysis(mouse, date, probe, include_activity=activity, profile_metric=profile_metric)
        except FileNotFoundError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        if payload is None:
            raise HTTPException(status_code=404, detail="Ephys insertion not found")
        return payload

    frontend_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if frontend_dist.is_dir():
        @app.middleware("http")
        async def frontend_cache_headers(request, call_next):
            # Hashed bundles never change; the HTML page must be revalidated so a
            # new build is picked up on the next visit instead of a stale cached copy.
            response = await call_next(request)
            path = request.url.path
            if path.startswith("/assets/"):
                response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
            elif not path.startswith("/api/"):
                response.headers.setdefault("Cache-Control", "no-cache")
            return response

        app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
    return app


def _register_snapshots(store: SnapshotStore, catalog: CatalogService, alyx: AlyxService) -> None:
    """Lab-wide reads served from snapshots, in refresh order."""
    settings = catalog.settings
    if store.enabled:
        mirror = store.directory.parent / "behavior" / settings.behavior_db.name
        register_mirror(settings.behavior_db, mirror)
        store.add_refresh_hook(lambda: update_mirror(settings.behavior_db, mirror))
        invalidate = getattr(alyx, "invalidate_mouse_cache", None)
        if callable(invalidate):
            store.add_refresh_hook(invalidate)
    fresh = {"fresh": True} if store.enabled else {}
    category_loader = getattr(alyx, "lab_category_counts", None)
    store.register("ephys_index", lambda: discover(settings.ephys_root))
    store.register("catalog", lambda: catalog.list_mice())
    store.register("alyx_timeline", lambda: alyx.lab_timeline(**fresh))
    store.register("alyx_counts", lambda: category_loader(**fresh) if callable(category_loader) else None)
    store.register("alyx_profiles", lambda: alyx.lab_profiles())


app = create_app(require_auth=True, snapshots=SnapshotStore(DEFAULT_CACHE_DIR))
