# lab-agent

`lab-agent` est un MVP d'assistant scientifique local-first pour un laboratoire de
neurosciences. Il indexe plusieurs repositories présents sur la machine, retrouve du code,
inspecte les changements Git non commités et peut laisser l'OpenAI Agents SDK choisir ses
outils de lecture et de recherche.

Le MVP est volontairement **en lecture seule**. Il ne modifie ni les repositories ni les
données et n'exécute aucun code généré sur l'hôte.

## Fonctionnalités disponibles

- index local incrémental SQLite FTS5, sans service externe ;
- recherche dans plusieurs repos et citations `repository:chemin` ;
- détection des créations, modifications et suppressions avant chaque question ;
- outils d'agent pour chercher, lister, lire une plage de lignes et consulter `git status` ;
- outils de lecture bornée pour les Feather, SQLite et répertoires de données utilisés par le dashboard ;
- compétences découvertes depuis `skills/*/SKILL.md` ;
- conversation via Streamlit, avec actions et sources visibles ;
- mode recherche locale utilisable sans clé API ;
- connecteur Alyx REST en lecture seule (credentials `ALYX_USERNAME` / `ALYX_PASSWORD`) ;
- requêtes SQL en lecture seule sur les bases locales et les fichiers tabulaires ;
- analyses Python libres dans une sandbox Docker isolée, sans exécution de code sur l'hôte.

Le connecteur Alyx réutilise aussi automatiquement la section `[alyx]` du fichier
`.streamlit/secrets.toml` déjà utilisé par le dashboard. Les credentials ne sont
jamais renvoyés comme sortie d'outil.

Les sources de données par défaut reprennent les chemins du dashboard (`APP_BEHAVIOR_DB`,
`APP_BEHAVIOR_METRICS_DB`, `APP_EPHYS_ROOT` et `APP_OPENFIELD_ROOT`). Les outils de données
de l'agent sont `list_sources`, `describe_source`, `search_data_catalog`, `query_data` et
`aggregate_data`. Ils couvrent Alyx, Feather, SQLite et les fichiers
CSV/TSV/Feather/Parquet/SQLite présents dans les répertoires configurés. Pour SQLite,
`resource` désigne une table ; pour un fichier SQLite dans un répertoire, utiliser
`chemin/relatif.sqlite::table`. Les autres fichiers d'un répertoire sont listés mais
ne sont pas interprétés comme des tables.

Les filtres de `query_data` et `aggregate_data` sont des égalités exactes. Pour une
analyse plus libre, `query_database` accepte une requête SQL `SELECT` (y compris les
CTE) sur une base SQLite ou un fichier SQLite, Feather, Parquet, CSV ou TSV local. Pour un
fichier situé dans un répertoire comme `ephys`, indiquer son chemin relatif dans `resource`.
On peut aussi passer un motif, par exemple `**/alf/probe*/clusters.metrics.csv`, pour
regrouper les fichiers correspondants dans une table `data` avec une colonne `source_file`.
La sélection est limitée à 1 000 fichiers et 512 Mio par requête.
Pour les fichiers tabulaires, la table s'appelle `data`; dans SQLite, les tables gardent
leurs noms. Il faut nommer les colonnes utilisées (`SELECT *` est bloqué pour limiter la
mémoire). Le calcul porte sur toute la base ou le fichier sélectionné, mais les lignes
renvoyées restent plafonnées. Les requêtes SQL sont en lecture seule et ne permettent pas
l'accès SQL à Alyx. Les fichiers NPY et les enregistrements SpikeGLX bruts ne sont pas
interrogeables par SQL. Les agrégations simples sur Alyx restent bornées et signalent leur
couverture potentiellement incomplète.

Pour les calculs dérivés que SQL n'exprime pas facilement (tableaux d'événements,
régressions, agrégations par session ou souris), l'agent dispose de
`execute_python_in_sandbox`. Il peut écrire et exécuter un script Python ad hoc sur les
sources configurées, plutôt que d'attendre une fonction dédiée à chaque question. La
sandbox embarque NumPy, pandas, PyArrow, SciPy et scikit-learn ; elle est isolée du réseau,
monte les données en lecture seule et limite chaque exécution à 2 CPU, 4 Gio de mémoire et
600 secondes. L'agent doit charger seulement les colonnes utiles et indiquer les filtres,
l'unité d'analyse et les effectifs utilisés.

Le contexte scientifique par source est maintenu dans `knowledge/data_catalog.yaml`.
Il reprend les définitions et règles déjà utilisées dans `app.py`,
`dashboard/plots/behavior.py`, `dashboard/arena.py`, les vues ephys et les vues Alyx :
grain des tables, clés, unités, calculs, filtres, limites d'interprétation, fichiers
ephys et relations entre sources. L'outil
`search_data_catalog` permet à l'agent de consulter ces définitions avant d'interroger
les bases. `describe_source` joint ces notes au schéma réel lu au moment de la question.
Le catalogue est dérivé du code du dashboard, pas encore validé par les scientifiques :
les champs doivent toujours être vérifiés sur le schéma vivant, et les définitions
scientifiques restent à confirmer par l'équipe. Pour enrichir le contexte, modifier cette
source de vérité en ajoutant des entrées sous la bonne source (en particulier
`concepts`, `tables`, `resources` ou `guidance`) plutôt que de placer des documents dans
`knowledge/`, qui n'est pas encore ingéré automatiquement.

Pour l'ephys, `describe_source("ephys")` construit un inventaire local des dossiers
`mouse/date/alf/probe*`. Un `spikes.times.npy` compte comme preuve d'un enregistrement
de probe ; le nombre de sessions distinctes regroupe ces probes par souris et date.
Les seules localisations anatomiques ou insertions enregistrées dans Alyx sont comptées
séparément. Cet inventaire lit les noms et la présence des fichiers, sans charger les
matrices de spikes ni modifier les données.

## Installation

Python 3.10 ou supérieur est requis.

```powershell
cd lab-agent
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
Copy-Item config/settings.example.yaml config/settings.yaml -Force
```

Pour activer les analyses Python, Docker Desktop doit être installé et démarré. Depuis
`lab-agent`, construisez l'image de calcul :

```powershell
$docker = Join-Path $env:LOCALAPPDATA "Programs\DockerDesktop\resources\bin\docker.exe"
if (-not (Test-Path $docker)) {
    $docker = (Get-Command docker -ErrorAction Stop).Source
}
& $docker build -t lab-agent-analysis:latest -f execution/Dockerfile execution
```

Dans `config/settings.yaml`, activez ensuite `execution.enabled` et configurez
`data_sources` avec les chemins locaux des bases à analyser. L'exemple de configuration
laisse volontairement l'exécution désactivée. Après toute modification de configuration
ou construction de l'image, redémarrez l'application pour que l'agent recharge ses outils
et ses sources. Si Docker est indisponible, l'agent ne bascule jamais vers une exécution
sur l'hôte.

Définissez `OPENAI_API_KEY` dans l'environnement pour activer le raisonnement de l'agent.
Sans clé, l'interface reste fonctionnelle et retourne les résultats de recherche locale.

```powershell
$env:OPENAI_API_KEY = "..."
```

Le SDK s'emploie avec un `Agent`, un `Runner` et des function tools, conformément au
[quickstart officiel](https://openai.github.io/openai-agents-python/quickstart/) et à la
[documentation des outils](https://openai.github.io/openai-agents-python/tools/).

## Configuration

Éditez `config/settings.yaml` :

```yaml
repositories:
  - name: pipeline-ephys
    path: D:/lab/repos/pipeline-ephys
    include: ["*.py", "*.md", "*.yaml"]
    exclude: [".git", ".venv", "__pycache__", "generated"]
```

Les chemins relatifs sont résolus depuis la racine de `lab-agent`. Chaque accès est vérifié
après résolution du chemin afin d'empêcher `../` de sortir d'un repo autorisé. Les fichiers
supérieurs à `max_file_bytes` et les motifs exclus ne sont pas indexés. Les emplacements et
fichiers sensibles courants (`.env`, `.streamlit`, `.aws`, `.ssh`, clés PEM, fichiers de
credentials) sont refusés par le code même si la configuration les autorise par erreur.

Attention : l'indexation est locale, mais lorsqu'une clé API est configurée, les extraits
nécessaires à une réponse peuvent être envoyés au modèle OpenAI. N'ajoutez que des repos dont
la politique de confidentialité autorise cet usage.

## Utilisation

```powershell
# Construire ou actualiser l'index
lab-agent index

# Recherche 100 % locale
lab-agent search "spike sorting"

# Question à l'agent (mode local si aucune clé n'est présente)
lab-agent ask "Où le taux de décharge est-il calculé ?"

# Interface web
streamlit run frontend/app.py
```

## Architecture

```text
agent/       orchestration Agents SDK et CLI
connectors/  repos locaux ; contrats NAS et Alyx
knowledge/   emplacement des protocoles, docs et publications
rag/         index lexical SQLite FTS5
skills/      compétences réutilisables au format SKILL.md
execution/   contrat de sandbox, sans fallback dangereux sur l'hôte
sync/        synchronisation incrémentale
catalog/     modèles et interface du catalogue expérimental
frontend/    interface Streamlit
tests/       tests unitaires
config/      chemins, limites et permissions
```

## Garanties et limites du MVP

| Domaine | État |
|---|---|
| Repos locaux | Implémenté, lecture seule |
| Modifications non commitées | Indexées depuis le système de fichiers ; `git status` disponible |
| RAG | Recherche lexicale FTS5 ; pas encore d'embeddings ni ingestion PDF |
| Skills | Découverte et ajout aux instructions de l'agent |
| NAS | Répertoires configurés accessibles en lecture seule ; formats tabulaires pris en charge |
| Alyx | Ressources REST en lecture seule si les credentials sont configurés |
| Catalogue | Découverte technique minimale des sources ; dictionnaires scientifiques à venir |
| Bases locales | Feather, SQLite et fichiers tabulaires des répertoires accessibles par les outils unifiés |
| Exécution Python | Backend Docker implémenté, désactivé par défaut ; aucun fallback sur l'hôte |
| Écriture dans les repos | Non disponible |

## Ajouter une compétence

Créez `skills/nom-de-la-competence/SKILL.md`. Donnez-lui un front matter avec `name` et
`description`, puis des instructions opérationnelles, les sources attendues et les limites de
sécurité. Le fichier est chargé au prochain démarrage de l'application.

## Tests

```powershell
python -m unittest discover -s tests -v
ruff check .
```

## Étapes suivantes recommandées

1. Valider la liste des repos et les règles de confidentialité avec l'équipe.
2. Ajouter l'ingestion des protocoles/PDF et une recherche hybride lexicale + embeddings.
3. Brancher Alyx en lecture seule et bâtir le catalogue avec des identifiants stables.
4. Monter le NAS en lecture seule et indexer uniquement les métadonnées utiles.
5. Ajouter les credentials Alyx/NAS en lecture seule et valider les chemins réellement montés.
6. Activer le backend Docker uniquement après installation de l'image, revue de sécurité et
   validation des limites CPU/RAM/temps.
7. Ajouter approbations humaines, journal d'audit et évaluations scientifiques avant toute
   capacité d'écriture.
