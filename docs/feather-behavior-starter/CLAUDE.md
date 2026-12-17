# Analyse behavior VFT — instructions pour Claude

Ce repo sert à analyser le comportement des souris dans la tâche de foraging virtuel (VFT,
projet INVIBE, équipe Cazettes) à partir d'une seule source : le fichier Feather behavior.
Réponds en français, code et noms de variables en anglais.

## La donnée

- Fichier : `\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather`
  (~1 Go, ~2 300 lignes, 106 colonnes, régénéré régulièrement par le pipeline d'acquisition).
- **Lecture seule.** Ne jamais écrire, renommer ou déplacer ce fichier ni rien sur le NAS.
  Les résultats vont dans `results/` de ce repo.
- Si la variable d'environnement `BEHAVIOR_FEATHER` est définie, elle pointe vers une copie
  locale : l'utiliser (plus rapide que le NAS).
- **Toujours charger via `behavior_db.load(columns=[...])`** en ne demandant que les colonnes
  utiles : les colonnes listes (`Timestamps`, `Speed`, `Position`…) font l'essentiel du poids.
- Pour voir les colonnes sans tout lire : `behavior_db.columns()`.

## Grain et clés

- Une ligne = une session enregistrée = `Mouse_ID` × `Date` × `Version`. Une souris peut avoir
  plusieurs versions le même jour.
- `Mouse_ID` (ex. `VF3970`), `Date` et `Version` sont des chaînes ; `load()` convertit `Date`
  en datetime. IDs `000`, `001`, `VF000`, `VF001` = placeholders, retirés par défaut.
- Vue « une session par souris et par jour » = dernière Version :
  `behavior_db.last_version_per_day(df)`. C'est une règle de vue : ne pas l'appliquer quand la
  question porte sur les lignes stockées ou l'historique des versions.
- Les sessions d'une même souris sont des mesures répétées : agréger par souris avant de
  comparer des groupes, et toujours rapporter n souris et n sessions.

## Colonnes (types réels)

**Identité / session (scalaires)** : `Mouse_ID`, `Date`, `Version`, `Protocol` (int),
`Training Type`, `VR Type`, `Gender`, `Rig` (chaîne `'1.0'`, `'2.0'`… souvent vide),
`Recording Type`, `Session Dur` (**secondes**), `Number of days in experiment`,
`Number of days since last session`.

**Protocole et condition** : `Protocol` 1 = Training 1, 2 = Training 2, 3 = Task,
4 = Flexiflipping. `Probas` (`'0.9/0.3'`, `'0.9/0.1'`…) et `Theoretic Probas` (`'90/30'`) sont une
condition *dans* Task, pas un protocole. `Proba_val` (ajouté par `load`) = 2ᵉ composante.
`Proba Reward`, `Proba Switch` = valeurs mesurées sur la session.

**Par bout (listes, une valeur par bout)** : masques booléens `Correct Bouts`, `Error Bouts`,
`Missed Bouts`, `Manual Reward Bouts`, `Complete Bouts` ; `Bout Start Times`, `Bouts Duration`,
`Dur to lick`, `Dur lick`, `Dur to switch`, `Dur traveling`, `Rewards`, `Licks After`,
`Number of Licks`, `Licks Inside`, `Licks Outside`, `Time First Lick`, `Time Last Lick`,
`Position First Lick`, `Position Last Lick`, `Lick Rates`, `Speed on Enter`, `Travel Speed`,
`Distance to switch`, `Proba Reward by Bout`, `Proba Switch by Bout`, `Onsite Acc Start Time`,
`Number of Travel Pauses`, `Number of Pauses in Licking`…

**Par bout, listes de listes** : `Lick Epochs`, `Time to Lick Epochs`, `Time to Switch Epochs`,
`Traveling Epochs` (paires [début, fin]), `Times Rewarded Licks`, `Times Non Rewarded Licks`,
`Times Invalid Licks` (temps des licks par bout), `Time between Licks`, `Position Lick Inside`,
`Position Lick Outside`, `Pauses in Licking`, `Dur Travel Pauses`, `Start Time Travel Pauses`.

**Série temporelle (~20 Hz, une valeur par échantillon)** : `Timestamps` (s), `Speed`,
`Position`, `Bout for Timestamps` (numéro de bout de chaque échantillon).

**Résumés scalaires précalculés** : `Number of Bouts`, `Number of Correct/Error/Missed/Manual
Reward Bouts`, `Number of Rewarded/Non Rewarded/Invalid Licks`, `Total Number of Rewards`,
`Total Number of Licks`, `Mean Bout Dur`, `Mean Lick Rate on site`, `Time on site`, `Slope`,
`Intercept`…

Les listes contiennent des `None` (premiers bouts incomplets, bouts sans lick). Vérifier le
contenu d'une colonne sur une session avant d'en tirer une statistique, et ne pas supposer
qu'un compteur scalaire et le nombre d'événements de la liste correspondante sont égaux.

## Définitions du labo (toujours celles-ci)

- **Correct bout** : la souris a léché au site et l'a désactivé (`Correct Bouts`).
- **Error bout** : au moins un lick au site sans le désactiver (`Error Bouts`).
- **Valid bout** = correct + error = `Correct Bouts | Error Bouts`.
- **Missed bout** : aucun lick au site. Les manual reward bouts ne sont ni correct, ni error, ni
  missed ; le premier/dernier bout peut n'être classé nulle part. Les masques sont exclusifs.
- **Taux d'erreur** = error / valid = 1 − correct / valid.
- Taux par minute : diviser par `Session Dur / 60`.
- **Échecs consécutifs** : bouts valides, sessions Task (`Protocol == 3`) avec ≥ 50 correct
  bouts (`MIN_TASK_CORRECT_BOUTS`). Échecs/récompenses par bout :
  `behavior_db.failures_and_rewards_per_bout(row)`.
- Une arrivée au site n'est pas un lick. Il n'y a pas de colonne d'horodatage de désactivation
  du site : ne pas la déduire du dernier lick récompensé ni de `Time to Switch Epochs` (qui
  finit quand la souris quitte le site, pour les correct comme pour les error).

Ces définitions sont implémentées dans `behavior_db.py` (vérifiées identiques au dashboard du
labo). Les réutiliser plutôt que les réécrire ; si une analyse a besoin d'une autre
définition, le dire explicitement.

## Façon de travailler

- Avant une analyse : dire quels filtres (protocole, condition, souris, dates, règle de version)
  et quelle unité (lick, bout, session, souris) seront utilisés.
- Scripts d'analyse dans `analyses/`, figures et tableaux dans `results/` (PNG/SVG + CSV des
  données tracées). Un script = une question, exécutable seul.
- Figures : un message par figure, axes titrés avec unités, une ligne par souris + moyenne ±
  SEM pour les courbes d'apprentissage (x = index de session ou jours dans l'expérience).
- Ne jamais inventer une colonne, un fichier ou un résultat. Si une lecture échoue, donner
  l'erreur réelle.
- Associations = descriptives, sauf design qui permet mieux.
- Environnement : Python ≥ 3.10, `pip install -r requirements.txt`.
