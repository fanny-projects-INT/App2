"""Create or replace a local dashboard user without storing plaintext passwords."""

from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.auth import save_user  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Créer ou remplacer un utilisateur local")
    parser.add_argument("username", nargs="?", help="Nom de l'utilisateur")
    parser.add_argument("--role", choices=("admin", "user"), default="user")
    args = parser.parse_args()
    username = args.username or input("Utilisateur : ").strip()
    password = getpass.getpass("Mot de passe (12 caractères minimum) : ")
    confirmation = getpass.getpass("Confirmez le mot de passe : ")
    if password != confirmation:
        raise SystemExit("Les mots de passe ne correspondent pas.")
    save_user(username, password, role=args.role)
    print(f"Utilisateur '{username.casefold()}' enregistré avec le rôle '{args.role}'.")


if __name__ == "__main__":
    main()

