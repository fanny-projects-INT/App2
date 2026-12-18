# Plugin Claude du labo Cazettes

Donne à Claude Code les outils de l'assistant du labo : les repos de code (lecture seule), les données
(comportement, ephys, NAS en lecture seule), du Python sur le serveur du labo, et les conventions
d'analyse du labo (skills).

Claude tourne sur ton propre compte Claude ; seuls les outils tournent sur le serveur du labo.

## Installation (une fois)

1. Il faut un compte sur l'app du labo (https://cazettes-lab.com) : demande-le à la personne qui gère l'app.
2. Installe le plugin **cazettes-lab** depuis la bibliothèque de plugins de l'organisation dans Claude.
3. Connecte le connecteur **lab** du plugin :
   - dans l'app Claude, bouton **Connecter** sur la page du plugin ;
   - dans Claude Code, `/mcp`, puis choisis le serveur du plugin et **Authenticate**.
   Une page cazettes-lab.com s'ouvre : entre ton identifiant et ton mot de passe de l'app labo, puis **Allow**.
4. Ouvre une nouvelle conversation, puis demande par exemple : « Liste les sources de données du labo. »

Pas de jeton à créer. L'accès se renouvelle seul pendant 30 jours d'utilisation ; on peut le couper
sur la page **Agent** de l'app (bouton **Use in Claude**, liste des apps connectées).

## Ce que les outils peuvent et ne peuvent pas faire

- Lire le code des repos du labo et toutes les données, y compris le NAS.
- Faire tourner du Python sur le serveur du labo (au plus 2 à la fois, 8 Go chacun).
- **Rien modifier** : écrire, supprimer, lancer un programme ou aller sur Internet depuis ce Python
  est bloqué. Chaque appel est journalisé avec ton nom.


## Mettre à jour

Les skills sont générées depuis `lab-agent/claude_workspace` du repo de l'app :
`.venv\Scripts\python scripts\build_claude_plugin.py`. Ne les modifie pas ici.
