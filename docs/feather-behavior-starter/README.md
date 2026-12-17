# Analyse behavior VFT (Feather)

Kit de départ pour analyser le comportement des souris de la tâche de foraging virtuel à
partir de la base `full_db_all_rigs.feather`, avec Claude Code.

## Contenu

| fichier | rôle |
|---|---|
| `CLAUDE.md` | ce que Claude doit savoir : la donnée, les colonnes, les définitions du labo, les règles. Claude le lit automatiquement à chaque session. |
| `behavior_db.py` | chargement du Feather + définitions de référence (bouts correct/error/valid, taux d'erreur, une session par jour, échecs par bout). Mêmes résultats que le dashboard. |
| `requirements.txt` | dépendances Python. |

## Installation

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Accès au NAS `\\SynoINVIBE_Caze` nécessaire. Le fichier fait ~1 Go : pour aller plus vite,
copier-le en local et indiquer son chemin :

```powershell
Copy-Item "\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather" "$HOME\data\"
[Environment]::SetEnvironmentVariable("BEHAVIOR_FEATHER", "$HOME\data\full_db_all_rigs.feather", "User")
```

(Recopier de temps en temps : la base est régénérée régulièrement.)

Test :

```powershell
python behavior_db.py
```

affiche le nombre de souris et de sessions, et le nombre moyen de bouts valides et le taux
d'erreur par protocole.

## Utilisation en Python

```python
import behavior_db as bdb

df = bdb.load(bdb.SESSION_COLUMNS)              # seulement les colonnes utiles
df = bdb.last_version_per_day(df)               # une session par souris et par jour
df = bdb.add_bout_counts(df)                    # correct, error, valid, error_rate, valid_per_min…
task = df[(df["Protocol"] == 3) & (df["Probas"] == "0.9/0.3")]
```

## Coder avec Claude

1. Installer Claude Code (application desktop ou `npm install -g @anthropic-ai/claude-code`).
2. Ouvrir ce dossier dans Claude Code (ou `claude` dans un terminal ici).
3. Poser la question en langage naturel, par exemple :
   - « Trace la courbe d'apprentissage du taux d'erreur en Task 90/30, une ligne par souris et la moyenne ± SEM. »
   - « Compare la durée to lick entre bouts correct et error, par souris. »
   - « Pour VF3970, montre la vitesse en fonction de la position autour des arrivées au site. »

Claude lit `CLAUDE.md`, utilise `behavior_db.py`, écrit le script dans `analyses/` et les
figures dans `results/`. Vérifier les filtres et les n (souris / sessions) qu'il annonce.

Pour lui apprendre une nouvelle règle ou définition, l'ajouter dans `CLAUDE.md` (ou lui
demander : « ajoute dans CLAUDE.md que… »).
