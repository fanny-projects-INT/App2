"""Curated scientific meanings extracted from the existing dashboard code."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

_STOP_WORDS = {"a", "au", "aux", "avec", "de", "des", "du", "en", "est", "la", "le", "les", "nos", "notre", "pour", "que", "quel", "quelle", "the", "of", "our", "what", "is"}


class ScientificGuide:
    def __init__(self, path: Path):
        self.path = path
        self.data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def source(self, name: str) -> dict[str, Any]:
        entry = self.data.get("sources", {}).get(name)
        if entry is None:
            return {}
        return {"catalog_status": self.data.get("status"), "semantics": entry,
                "guide_reference": str(self.path)}

    def search(self, query: str, source: str = "", limit: int = 6) -> list[dict[str, Any]]:
        terms = set(re.findall(r"[\w-]+", query.casefold())) - _STOP_WORDS
        if not terms:
            return []
        entries = []
        project = self.data.get("project", {})
        if not source:
            entries.append(("project", "project", project))
        for name, entry in self.data.get("sources", {}).items():
            if source and source != name:
                continue
            overview = {key: value for key, value in entry.items() if key not in {"concepts", "tables", "resources", "field_groups"}}
            entries.append((name, "overview", overview))
            for section in ("concepts", "tables", "resources", "field_groups"):
                for key, value in entry.get(section, {}).items():
                    entries.append((name, f"{section}.{key}", value))
        for relation in self.data.get("relations", []):
            if not source or any(side.startswith(source + ".") for side in (relation["left"], relation["right"])):
                entries.append(("relations", relation["left"] + " -> " + relation["right"], relation))
        ranked = []
        for name, key, content in entries:
            haystack = f"{name} {key} {content}".casefold()
            aliases = str(content.get("aliases", "")).casefold() if isinstance(content, dict) else ""
            score = sum(4 if term in key.casefold() else 3 if term in aliases else 1
                        for term in terms if term in haystack)
            if score:
                ranked.append((score, name, key, content))
        ranked.sort(key=lambda row: row[0], reverse=True)
        return [{"source": name, "entry": key, "content": content,
                 "guide_reference": str(self.path)} for _, name, key, content in ranked[:max(1, min(limit, 15))]]
