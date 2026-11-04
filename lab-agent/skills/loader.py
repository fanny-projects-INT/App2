from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Skill:
    name: str
    path: Path
    instructions: str


def discover_skills(root: Path) -> list[Skill]:
    skills: list[Skill] = []
    if not root.exists():
        return skills
    for path in sorted(root.glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        name = path.parent.name
        for line in text.splitlines():
            if line.lower().startswith("name:"):
                name = line.split(":", 1)[1].strip().strip('"\'')
                break
        skills.append(Skill(name=name, path=path, instructions=text))
    return skills

