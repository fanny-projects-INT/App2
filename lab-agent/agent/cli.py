from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from agent.service import LabAgentService
from config.settings import load_settings


def _init_config() -> None:
    target = Path("config/settings.yaml")
    source = Path("config/settings.example.yaml")
    if target.exists():
        print(f"Configuration déjà présente: {target}")
        return
    shutil.copyfile(source, target)
    print(f"Configuration créée: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="lab-agent")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="Créer config/settings.yaml")
    sub.add_parser("index", help="Indexer les repositories configurés")
    search = sub.add_parser("search", help="Rechercher dans l'index local")
    search.add_argument("query")
    ask = sub.add_parser("ask", help="Interroger l'agent")
    ask.add_argument("query")
    args = parser.parse_args()
    if args.command == "init":
        _init_config()
        return
    service = LabAgentService(load_settings())
    if args.command == "index":
        for report in service.sync():
            print(
                f"{report.repository}: {report.scanned} scannés, "
                f"{report.updated} mis à jour, {report.removed} supprimés"
            )
    elif args.command == "search":
        for result in service.search(args.query):
            print(f"[{result.citation}] {result.snippet}")
    elif args.command == "ask":
        print(service.ask(args.query).answer)


if __name__ == "__main__":
    main()

