from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from catalog.guide import ScientificGuide
from config.settings import AppSettings
from connectors.alyx import AlyxConnector
from connectors.data_sources import DataSource, ReadOnlyDataSources
from connectors.local_repos import LocalRepositoryConnector
from connectors.unified import UnifiedDataAccess
from execution import DockerSandbox, ExecutionRequest
from rag.index import LocalCodeIndex, SearchResult
from skills.loader import discover_skills
from sync.watcher import PollingSynchronizer


@dataclass(frozen=True)
class AgentAction:
    tool: str
    detail: str


@dataclass(frozen=True)
class AgentResponse:
    answer: str
    sources: tuple[SearchResult, ...] = ()
    actions: tuple[AgentAction, ...] = ()
    online: bool = False


@dataclass
class _RunRecorder:
    actions: list[AgentAction] = field(default_factory=list)
    sources: dict[str, SearchResult] = field(default_factory=dict)

    def add_sources(self, results: list[SearchResult]) -> None:
        for result in results:
            self.sources[result.citation] = result


class LabAgentService:
    """Orchestrates local retrieval and, when configured, the OpenAI Agents SDK."""

    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.connector = LocalRepositoryConnector(settings.repositories, settings.max_file_bytes)
        self.index = LocalCodeIndex(settings.database_path)
        self.synchronizer = PollingSynchronizer(self.connector, self.index)
        self.skills = discover_skills(settings.project_root / "skills")
        self.data_sources = ReadOnlyDataSources(
            tuple(DataSource(item["name"], Path(item["path"]).expanduser().resolve(), item["kind"]) for item in settings.data_sources)
        )
        self.alyx = AlyxConnector()
        self.data = UnifiedDataAccess(self.data_sources, self.alyx)
        self.scientific_guide = ScientificGuide(settings.project_root / "knowledge" / "data_catalog.yaml")
        self.sandbox = (
            DockerSandbox(
                tuple(source.path for source in self.data_sources.sources.values()),
                image=settings.execution_image,
            )
            if settings.execution_enabled
            else None
        )

    @property
    def online(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def sync(self):
        return self.synchronizer.sync_once()

    def search(self, query: str, limit: int | None = None) -> list[SearchResult]:
        return self.index.search(query, limit or self.settings.search_limit)

    def _offline_answer(self, query: str, results: list[SearchResult]) -> AgentResponse:
        if not results:
            answer = (
                "AI mode is disabled (OPENAI_API_KEY is missing), and local search found "
                f"no results for “{query}”."
            )
        else:
            lines = [
                "OPENAI_API_KEY is not configured. Here are the closest local search results:"
            ]
            for result in results:
                compact = " ".join(result.snippet.split())
                lines.append(f"- `{result.citation}` — {compact}")
            answer = "\n".join(lines)
        return AgentResponse(
            answer=answer,
            sources=tuple(results),
            actions=(AgentAction("search_code", query),),
            online=False,
        )

    def _build_sdk_agent(self, recorder: _RunRecorder):
        try:
            from agents import Agent
            try:
                from agents.decorators import tool as tool_decorator
            except ImportError:  # Compatibility with earlier stable SDK releases.
                from agents import function_tool as tool_decorator
        except ImportError as exc:
            raise RuntimeError(
                "Le paquet openai-agents est absent. Exécutez `pip install -e .`."
            ) from exc

        def bounded(value: object, limit: int = 900_000) -> str:
            """Keep every tool result well below the Responses API input limit."""
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
            if len(text) <= limit:
                return text
            return text[:limit] + "\n[TRUNCATED: refine the query or request fewer columns/rows.]"

        @tool_decorator
        def search_local_code(query: str, repository: str = "", limit: int = 8) -> str:
            """Search indexed local repositories. Use an empty repository to search all repos."""
            results = self.index.search(query, limit=limit, repository=repository or None)
            recorder.actions.append(AgentAction("search_local_code", query))
            recorder.add_sources(results)
            return bounded(json.dumps(
                [
                    {
                        "repository": item.repository,
                        "path": item.path,
                        "snippet": item.snippet,
                        "citation": item.citation,
                    }
                    for item in results
                ],
                ensure_ascii=False,
            ))

        @tool_decorator
        def list_repository_files(repository: str, limit: int = 200) -> str:
            """List indexed source-like files from one configured local repository."""
            recorder.actions.append(AgentAction("list_repository_files", repository))
            return bounded(json.dumps(self.connector.list_files(repository, limit), ensure_ascii=False))

        @tool_decorator
        def read_repository_file(
            repository: str, relative_path: str, start_line: int = 1, end_line: int = 240
        ) -> str:
            """Read a bounded line range from a file in an allow-listed repository."""
            detail = f"{repository}:{relative_path}:{start_line}-{end_line}"
            recorder.actions.append(AgentAction("read_repository_file", detail))
            return bounded(self.connector.read_text(repository, relative_path, start_line, end_line))

        @tool_decorator
        def inspect_git_status(repository: str) -> str:
            """Show uncommitted and untracked changes in a configured repository."""
            recorder.actions.append(AgentAction("inspect_git_status", repository))
            return self.connector.git_status(repository)

        @tool_decorator
        def list_sources() -> str:
            """List all configured read-only laboratory databases and directories."""
            recorder.actions.append(AgentAction("list_sources", ""))
            return bounded(json.dumps(self.data.sources(), ensure_ascii=False))

        @tool_decorator
        def describe_source(source: str, resource: str = "") -> str:
            """Discover endpoints, tables, columns or directory files. For ephys, also count local recording sessions and probes from the file inventory. For a directory file, resource is its relative path."""
            recorder.actions.append(AgentAction("describe_source", f"{source}:{resource}"))
            try:
                description = self.data.describe(source, resource)
                description.update(self.scientific_guide.source(source))
                if "recording_inventory" in description:
                    recorder.add_sources([SearchResult("data", source, "local recording inventory", 0)])
                if "semantics" in description:
                    recorder.add_sources([SearchResult("catalog", "knowledge/data_catalog.yaml", source, 0)])
                return bounded(json.dumps(description, ensure_ascii=False, default=str))
            except Exception as exc:
                return bounded(json.dumps({"error": str(exc)[:500]}, ensure_ascii=False))

        @tool_decorator
        def search_data_catalog(query: str, source: str = "", limit: int = 6) -> str:
            """Search scientific definitions, keys, units, joins and caveats extracted from app2. Source may be behavior, behavior_metrics, openfield, ephys or alyx."""
            recorder.actions.append(AgentAction("search_data_catalog", query))
            results = self.scientific_guide.search(query, source, limit)
            if results:
                recorder.add_sources([SearchResult("catalog", "knowledge/data_catalog.yaml", query, 0)])
            return bounded(json.dumps(results, ensure_ascii=False, default=str))

        @tool_decorator
        def query_data(source: str, resource: str = "", filters_json: str = "{}",
                       columns: list[str] | None = None, limit: int = 100) -> str:
            """Read bounded rows from Alyx endpoint, SQLite table, Feather/CSV/Parquet, or tabular file in a configured directory. Filters are exact equality JSON."""
            recorder.actions.append(AgentAction("query_data", f"{source}:{resource}"))
            try:
                filters = json.loads(filters_json)
                result = self.data.query(source, resource, filters, columns, limit)
                recorder.add_sources([SearchResult("data", f"{source}/{resource}".rstrip("/"), "read-only query", 0)])
                return bounded(json.dumps(result, ensure_ascii=False, default=str))
            except Exception as exc:
                return bounded(json.dumps({"error": str(exc)[:500]}, ensure_ascii=False))

        @tool_decorator
        def query_database(source: str, sql: str, resource: str = "", limit: int = 500) -> str:
            """Run one read-only SQL SELECT over configured SQLite/Feather data or selected CSV/TSV/Parquet files in a directory such as ephys. Use a relative file path or a glob such as **/alf/probe*/clusters.metrics.csv as resource; matching files are combined as table data with a source_file column. Name needed columns (SELECT * is disabled). SQLite queries use real table names. The full selected file set is analyzed and at most limit result rows are returned. Use for counts, grouping, joins within those files, and CTE analyses. No Alyx SQL or writes."""
            recorder.actions.append(AgentAction("query_database", f"{source}:{resource}"))
            try:
                result = self.data.query_sql(source, sql, resource, limit)
                recorder.add_sources([SearchResult("data", f"{source}/{resource}".rstrip("/"), "read-only SQL query", 0)])
                return bounded(json.dumps(result, ensure_ascii=False, default=str))
            except Exception as exc:
                return bounded(json.dumps({"error": str(exc)[:500]}, ensure_ascii=False))

        @tool_decorator
        def aggregate_data(source: str, resource: str, field: str, operation: str = "mean",
                           filters_json: str = "{}", group_by: str = "") -> str:
            """Calculate count, mean, sum, min or max on a read-only data source, optionally grouped; Alyx coverage may be incomplete."""
            recorder.actions.append(AgentAction("aggregate_data", f"{source}:{resource}:{field}"))
            try:
                filters = json.loads(filters_json)
                result = self.data.aggregate(source, resource, field, operation, filters, group_by)
                recorder.add_sources([SearchResult("data", f"{source}/{resource}".rstrip("/"), "read-only aggregate", 0)])
                return bounded(json.dumps(result, ensure_ascii=False, default=str))
            except Exception as exc:
                return bounded(json.dumps({"error": str(exc)[:500]}, ensure_ascii=False))

        data_tools = [list_sources, describe_source, search_data_catalog, query_data, query_database, aggregate_data]
        execution_tools = []
        if self.sandbox is not None:
            @tool_decorator
            def execute_python_in_sandbox(code: str, timeout_seconds: int = 60) -> str:
                """Execute Python analysis in an isolated Docker container with pandas, NumPy, PyArrow, SciPy and scikit-learn installed. Configured data sources are mounted read-only as /mnt/data/0, /mnt/data/1, etc., in the same order as list_sources excluding Alyx. Use the source and schema tools first, then this for derived metrics, regressions, nested/event-array calculations, per-session/per-mouse aggregation, or analyses that cannot be expressed as a simple SQL query. Read only the columns needed from large Feather files. Print a compact JSON result including sample sizes and filters. Network is disabled, writes to source mounts are impossible, and execution is bounded by the timeout."""
                recorder.actions.append(AgentAction("execute_python_in_sandbox", "docker"))
                result = self.sandbox.execute(
                    ExecutionRequest(
                        code=code,
                        input_mounts=tuple(source.path for source in self.data_sources.sources.values()),
                        timeout_seconds=timeout_seconds,
                        network=False,
                    )
                )
                return bounded(json.dumps({"exit_code": result.exit_code, "stdout": result.stdout, "stderr": result.stderr}, ensure_ascii=False))

            execution_tools.append(execute_python_in_sandbox)

        source_mounts = [
            {"source": source.name, "container_path": f"/mnt/data/{index}", "kind": source.kind}
            for index, source in enumerate(self.data_sources.sources.values())
        ]
        skill_summary = "\n\n".join(skill.instructions for skill in self.skills)
        instructions = f"""You are lab-agent, a scientific assistant for a neuroscience laboratory.
Explore only the authorized local repositories and never write to them.
Support code-related claims with an exact `repository:path` citation.
Use the tools before asserting implementation details and clearly flag uncertainty.
Use the minimum number of tool calls needed; after a few useful results, synthesize an answer instead of repeating similar queries.
For data questions use search_data_catalog to understand scientific meanings and joins, then describe_source for the live schema. Use query_database for full-coverage SQL counts, grouping and CTEs over local tables. Use execute_python_in_sandbox for any derived or multi-step scientific computation, including event-array parsing, custom filters, regressions, per-session/per-mouse statistics, or calculations matching an existing dashboard plot. Do not say a calculation is unsupported merely because it is not a stored column: inspect the relevant dashboard implementation, reproduce its filters and formulas in sandbox code, and run it against the configured read-only data mounts. For large Feather files, load only required columns with PyArrow and process rows incrementally or in bounded batches; never load every column without need. Report the formula, inclusion filters, analysis unit, number of sessions and mice contributing, and missing/excluded rows. Distinguish a median across sessions from a median of per-mouse medians; if the user's wording leaves the estimand ambiguous, state the chosen interpretation or ask. If a tool is unavailable or fails, report its actual error rather than claiming the database is incomplete.
The sandbox data mounts, in exact source order, are: {json.dumps(source_mounts, ensure_ascii=False)}. They are read-only paths `/mnt/data/0`, `/mnt/data/1`, etc.; Alyx is not mounted. The sandbox has pandas, NumPy, PyArrow, SciPy and scikit-learn. It has no network access; never attempt to install packages or write into source data.
For data analyses, use an execution timeout suited to the workload (up to 600 seconds). Prefer compact JSON output with the estimate, unit, cohort counts, filters, and per-group summaries rather than printing raw rows.
For questions about the number of ephys recordings in the lab, use describe_source(source="ephys") and its recording_inventory; distinguish recording sessions (mouse/date) from probe recordings (mouse/date/probe). Alyx insertions are registered insertions, not evidence of local recordings. The catalog is a draft from dashboard code; verify fields against the live schema. Never assume every Alyx endpoint accepts the same filters. Report the coverage and limits of any aggregate, especially Alyx results.
Only claim code execution when the sandbox tool succeeds.
Answer in English unless the user explicitly asks for another language.
Available repositories: {', '.join(self.connector.repository_names) or 'none'}.

Available skills:
{skill_summary}
"""
        kwargs: dict[str, Any] = {
            "name": "lab-agent",
            "instructions": instructions,
            "tools": [search_local_code, list_repository_files, read_repository_file, inspect_git_status, *data_tools, *execution_tools],
        }
        if self.settings.model:
            kwargs["model"] = self.settings.model
        return Agent(**kwargs)

    def ask(
        self,
        query: str,
        history: list[dict[str, str]] | None = None,
        api_key: str | None = None,
    ) -> AgentResponse:
        self.sync()
        initial = self.search(query)
        if not (api_key or self.online):
            return self._offline_answer(query, initial)

        try:
            from agents import OpenAIProvider, RunConfig, Runner
        except ImportError as exc:
            raise RuntimeError(
                "Le paquet openai-agents est absent. Exécutez `pip install -e .`."
            ) from exc

        recorder = _RunRecorder()
        recorder.add_sources(initial)
        agent = self._build_sdk_agent(recorder)
        recent = (history or [])[-8:]
        transcript = "\n".join(f"{item['role']}: {item['content']}" for item in recent)
        context = "\n".join(f"- {r.citation}: {r.snippet}" for r in initial)
        prompt = f"""Historique récent :
{transcript or '(aucun)'}

Premiers résultats locaux (à vérifier avec les outils si nécessaire) :
{context or '(aucun)'}

Demande actuelle : {query}
"""
        run_config = None
        if api_key:
            run_config = RunConfig(
                model_provider=OpenAIProvider(api_key=api_key),
                trace_include_sensitive_data=False,
            )
        result = Runner.run_sync(agent, prompt, max_turns=30, run_config=run_config)
        return AgentResponse(
            answer=str(result.final_output),
            sources=tuple(recorder.sources.values()),
            actions=tuple(recorder.actions),
            online=True,
        )
