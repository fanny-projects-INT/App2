# Connaissances du labo Cazettes (INVIBE) : brouillon de travail

> **Statut** : brouillon du 2026-12-17, écrit par Claude après exploration en lecture seule des repos `app2`, `global_package`, `ephys` et `analysis` (copies de travail dans `Documents/`), du repo GitHub `db_builder` (lu sur GitHub, non cloné), du Feather comportemental (miroir local) et de l'arborescence du NAS.
> **L'agent de l'app ne lit PAS ce fichier.** Une fois validé, il sera réparti entre `claude_workspace/CLAUDE.md` (l'essentiel), des skills (les procédures) et la doc de chaque repo (le détail technique).

**Comment lire ce fichier**
- ✅ : lu directement dans le code, la doc ou les données. La source est citée.
- 🔍 : contrôlé une deuxième fois par Claude lui-même.
- ❓ : inférence. **À confirmer.**
- Abréviations des sources :
  - `app:` = app2
  - `gp:` = global_package
  - `eph:` = ephys
  - `ana:` = analysis
  - `dbb:` = db_builder (GitHub, `src/utils/functions.py` = FN, `src/binary_loader.py` = BL, `src/analysis_columns.py` = AC)

La **partie A** rassemble ce qui est à peu près sûr. La **partie B** contient ce que tu dois valider ou trancher. La **partie C** liste les bugs et incohérences trouvés en chemin.

---

# PARTIE A : connaissances (à peu près sûres)

## A1. Le labo, les personnes, les repos

- Équipe de Fanny Cazettes (projet INVIBE). Des souris font une tâche de fourragement en réalité virtuelle (**VFT**, Virtual Foraging Task) en léchant à des sites de récompense. Le labo enregistre aussi en électrophysiologie Neuropixels et fait des tests d'arène (OFT, LDT, SIT). ✅
- Personnes citées dans le code :
  - Fanny Cazettes : superviseure ✅ `gp:README.md`.
  - Antoine Courbi : auteur de la CLI historique `VFTpy01.py`, du repo RL_Modeling et des notebooks « mice vs agent » ✅. ❓ Le compte git TonioElPuebloSchool est-il le sien ?
  - Katlyn Jumel : auteure du code d'analyse historique ✅ `ana:session_analysis_utils.py:2`.
  - Carole Marchese, Lucie et Aurélien : notebooks personnels dans `analysis` ✅.

| Repo | Rôle | Fait foi pour |
|---|---|---|
| `global_package` | Code des rigs : workflows Bonsai, GUI Tk de lancement (`py_ui/VFT_gui_01.py`, environ 4 800 lignes), métadonnées rigs et souris, intégration Alyx | Logique de la tâche, matériel, calibration, fichiers bruts |
| `db_builder` (GitHub, **pas en local, pas indexé par l'agent**) | Conversion brut → CSV par session → Feather `full_db_all_rigs.feather` | **Définition de toutes les colonnes du Feather** |
| `ephys` | Pipeline Neuropixels (tri, QC, export ALF, synchronisation) et histologie | Données ephys et alignement |
| `analysis` | Paquet `dataviz_toolkit` et notebooks partagés ou personnels | Analyses exploratoires (définitions parfois divergentes, voir A9) |
| `app2` | Dashboard React + FastAPI (cazettes-lab.com) et l'agent | Définitions **de référence** des métriques affichées |
| `alyx_virtual_foraging_task` (GitHub) | Injection des classeurs Excel des expérimentateurs dans Alyx | Historique Alyx |

Autres repos présents dans `Documents/`, non explorés : `Histo_repo`, `Human_task`. Sur GitHub : `RL_Modeling`, `foraging-task`, `flexible_computation` (thèse d'Antoine), `bamb_summer_school`.

## A2. La tâche VFT (telle que codée dans Bonsai)

**Géométrie** ✅ `gp:BonsaiFun/rig1/Task.bonsai`
- Le couloir fait 180 unités et tourne en **boucle infinie**. Il y a deux sites par tour.
- Site 1 = [48,39 ; 58,39], texture à rayures verticales **jaunes** et grises. Site 2 = [138,39 ; 148,39], rayures horizontales **bleues** et grises.
- Conversion : 1 unité = 139,2/180 cm (le site fait donc environ 7,7 cm) ✅ `ana:mice_vs_agent_utils.py`, `dbb:BL:998-1018`.

**Mouvement** ✅
- La roue est un encodeur rotatif lu sur Harp. Seule la marche **en avant** fait avancer.
- Le signal est filtré : 0,011 < Δ ≤ 0,15, puis multiplié par 0,7.

**Spout (tube de récompense)** ✅
- À l'entrée d'un site, le spout sort (servo à 1500 ; rentré = 1100), puis rentre à la sortie.
- Un TTL sur Digital0 reste haut tant que le spout est sorti.
- Le mouvement est gelé à l'entrée du site : **0,15 s en Task**, **2 s en 2ndTraining**.

**Détection des licks** ✅
- Caméra Spinnaker (Camera0), crop sur une ROI, seuil d'intensité 250-255, plus grande région détectée, aire > `LickDetectThreshold`.

**Récompense et changement d'état (cœur de la tâche)** ✅
- À **chaque lick** sur le site i actif, deux tirages **indépendants** ont lieu :
  - tirage ≤ `RewardProba` : une goutte (valve `Poke0Valve`) ;
  - tirage ≤ `SwitchProba` : « State Change », c'est-à-dire que le site courant s'éteint et **l'autre site devient actif**.
- La souris doit donc **alterner** entre les deux sites. Les probabilités s'appliquent **par lick, pas par bout**.
- `Probas = "0.9/0.3"` signifie **(probabilité de récompense, probabilité de switch)** par lick 🔍 `dbb:FN:941-942`.
- Récompense manuelle : touche du clavier, enregistrée dans `ManualReward.bin`. Elle passe aussi par la valve ✅.

**Protocoles** (colonne `Protocol` = `Training Type` dans le Feather, identiques à 100 %) ✅

| Code | Nom | Ce qui change |
|---|---|---|
| 1 | 1stTraining | Pas de déplacement (position figée sur un site). Chaque lick est récompensé à 90 %. Récompense automatique toutes les 30 s. Couleur du site alternée d'un jour à l'autre |
| 2 | 2ndTraining | Chaque entrée de site le réactive. Un switch n'éteint que le site courant : patch qui s'épuise, **pas d'alternance forcée**. Gel de 2 s |
| 3 | Task | Alternance forcée (voir plus haut) |
| 4 | Task_flexiflipping | Blocs cycliques (par défaut 100 bouts à 0,9/0,1, puis 100 bouts à 0,45/0,15). Probabilités programmées par bout |
| 5 | spontaneous_task | Écran gris, sans tâche. TTL de synchronisation aléatoires. Aucune session dans le Feather |
| 0 | inconnu | Valeur par défaut du builder |

- Il existe aussi DynProba (2 ou 3 blocs non cycliques, non lançable depuis la GUI, une seule souris : VF064) et TaskLaser (laser pendant 5 s sur un lick valide ; **il n'écrit aucune donnée**).
- **Variantes VR** : `Task` (High VR : patches, murs, indices proximaux, sol), `_NoCues_VR` (sans indices proximaux), `_Low_VR` et `_No_VR` (sans patches de site, et tous deux codés VR_type = 2). La GUI ne propose que High, NoCues et Low ✅ `gp:py_ui/VFT_gui_01.py:530-531`.

**Rigs** ✅ `gp:BonsaiFunction_MetaData/Rigs/*.json`

| Rig | Login | Texture de couloir | FOV | Particularités |
|---|---|---|---|---|
| rig1 | invibeadmin | 2ndcorridor.jpg | 100 | Bonsai 2.9.0 |
| rig2 | katly | 2ndcorridorB.jpg | 100 | |
| rig3 | rig4c | 2ndcorridorB | 100 | Seuil de lick historique de 400 |
| rig5 | invibe | 2ndcorridorB | 90 | Seulement Task et un TTL de test |

- La GUI ne lance plus que les workflows de `BonsaiFun/Externalized/`, paramétrés par les JSON des rigs et des souris (ROI de la caméra de lick).
- `BonsaiFun/rigN/` et `BonsaiFun_MiceDependant/` (environ 600 copies par souris) sont **historiques** ✅ `gp:BonsaiFunction_MetaData/README.md`.
- **Changement de comportement à la migration vers Externalized** : en legacy, le spout et le début de bout se déclenchaient à Z + 2,5 ; maintenant c'est à l'entrée réelle du site ✅ `gp:BonsaiFun/Externalized/README.md:23-26`.

## A3. Matériel, valve et calibration

- **Calibration** : 100 gouttes doivent peser **0,1 g**, donc **1 goutte = 1 µL**. La GUI calcule `durée × cible / poids mesuré` (règle de trois) 🔍 `gp:py_ui/VFT_gui_01.py:1532,1572,3695-3715`.
  - La valeur est appliquée seulement par « Set Valve Parameter », puis écrite dans `pydependencies/rigN/VFTfile.txt`.
  - Dernières durées : rig1 20 ms, rig2 20 ms, rig3 10 ms.
  - Le guide recommande une calibration hebdomadaire ✅.
- **La relation durée → volume n'est pas linéaire** : 100 gouttes pèsent environ 90 mg à 10 ms, 174 mg à 20 ms et 325 mg à 30 ms. Elle dépend aussi du volume dans la seringue, de la hauteur du tube et de la porte de la boîte ✅ `gp:SanityChecks/ValveCalibratonValues.xlsx`.
- **La tâche n'écrit jamais la durée d'ouverture de la valve.** Le volume d'une goutte est la dernière valeur écrite sur la carte Harp, et Harp l'oublie à l'extinction : il faut la ressaisir chaque matin ✅ (guide de lancement).
- `OpenValve` (purge) vaut 10 000 ms par défaut dans la GUI ✅.
- **Registres Harp** :
  - le builder détecte les récompenses dans `HarpEvents/Write_34`, masque 8 = `Poke0Valve` 🔍 `dbb:BL:184-191` ;
  - le servo du spout est dans `Write_103` (1500 = sorti) ✅ ;
  - l'encodeur est dans `Event_44` ✅.

## A4. Une session : de la GUI aux fichiers bruts

1. **Daily setup** dans la GUI : lecture de la position caméra/miroir, amorçage (5 gouttes), calibration ou « Set Valve Parameter », température et humidité du rig ✅.
2. **Run session** : saisie de l'ID souris, VR, protocole, RecType (0 = pas de NP, 1 = habituation, 2 = enregistrement), probabilités ou blocs, et observations (crottes, coopération, confort) ✅.
3. **Fichiers bruts** dans `VFT_data/<souris>/<AAAA-MM-JJ>_<version>_<protocole>/` sur le NAS ✅ :
   - `Lick.bin`, `StateChange.bin`, `ManualReward.bin` (float64, horloge Bonsai) ;
   - `Zposition.bin` (uint16 = z·65535/180) et `ZTimestamps.bin` ;
   - `MetaData.bin`, `Camera0Timestamps.bin`, `Camera0*.avi`, `HarpEvents/*.bin`.
   - **Il n'y a pas de `Reward.bin`.**
4. **Post-session** : `db_builder/src/binary_loader.py` (lancé **sur le rig**) produit `CSV_data/<souris>/<date>_<v>_<protocole>.csv` et un `.txt` de métadonnées. La vidéo est compressée en `CompressedCam_*.avi` + `.preview.mp4`, et le brut caméra est supprimé ✅.
5. **Alyx** : « Prepare Alyx Data » puis « Populate Alyx » ✅.
6. **Hebdomadaire** : bouton « Weekly Update », qui lance `builder_pipeline.py` (reconstruction du Feather) et une sauvegarde NAS vers le disque Toshiba ✅.

- **Version** d'une session = son numéro pour un couple (date, protocole), pas pour un jour ✅ `gp:VFT_gui_01.py:784-797`.
- Règles d'élevage tirées du guide : 1 mL d'eau par jour au total, eau à 2 % d'acide citrique le week-end, restriction hydrique une semaine après la chirurgie, **retrait de la souris si le taux de bouts est < 12 après 30 min** ✅ `gp:Documentation/LaunchingGuide.docx`.

## A5. Chaîne des données comportementales

```
Rig : GUI → Bonsai → fichiers .bin (NAS data/VFT_data/...)
  → binary_loader.py (sur le rig) → NAS data/CSV_data/<souris>/<date>_<v>_<protocole>.csv
      ├→ alyx_integration.py → session Alyx (trials, water_administration)
      └→ builder_pipeline.py (bouton GUI ou .bat) → NAS data/database/full_db_all_rigs.feather
            (l'ancien Feather est archivé dans saved_db/<AAAAMMJJ>/)
            → app2 : miroir local .cache/behavior/ (recopié si taille ou mtime changent, contrôle toutes les 30 min)
                → dashboard et bac à sable de l'agent
Classeurs Excel → alyx_virtual_foraging_task → Alyx → dashboard (onglet VFT sessions)
F:\Behavior (OFT/LDT/SIT) → dashboard/arena.py → arena_metrics.json (écrit sur F:)
```

- Le CSV est rééchantillonné à environ 21 lignes/s : une ligne sur 50, plus chaque lick, récompense et switch réinséré à son timestamp exact ✅ `dbb:BL:314-333`.
- **Rebuild complet le 2026-11-09** (commit `d645612`, « Correct VFT CSV preprocessing ») ✅.
- ❓ **Les rigs n'ont pas tous la même version de `db_builder`** : 203 sessions récentes n'ont pas `Complete Bouts` ni `Recording Type`.

## A6. Le Feather `full_db_all_rigs.feather`

**Identité d'une session** 🔍
- Une ligne = **Mouse_ID × Date × Protocol × Version** : 0 doublon sur ces 4 clés.
- (Mouse_ID, Date, Version) **n'est pas unique** : 15 doublons, les jours où une souris a fait deux protocoles.
- **Toujours utiliser `Mouse_ID`**, pas `Mouse` : F3967 ≠ VF3967 ✅.

**Volumes** 🔍 (miroir du 2026-12-09)
- 2315 sessions, 84 souris, du 2024-04-02 au 2026-12-09.
- Par protocole : P1 = 192, P2 = 1088, P3 = 1029, P4 = 6.
- Probas en P3 : 0.9/0.3 = 784 sessions, 0.9/0.2 = 121, 0.9/0.25 = 74, 0.6/0.2 = 15.
- **50/50 n'existe pas.**

**Types à connaître** ✅
- `Date` et `Version` sont des chaînes. `Rig` est une chaîne (`'1.0'`, `'2.0'`, `'3.0'`, `'NotFound'`, None).
- `Session Dur` est en secondes.
- Les séries temporelles (`Timestamps`, `Position`, `Speed`, `Bout for Timestamps`, `Reward Rate`) font environ 21 Hz.

**Granularité des colonnes**
- Scalaires par session.
- Listes par bout (index 0 = bout 0).
- Listes de listes par bout (`Times Rewarded Licks`…).
- Séries temporelles.

**Les bouts** ✅ `dbb:BL:646-679`, `dbb:FN:762-827`
- **P3/P4** : un bout = une visite de site. Les débuts alternent entre 48,4 et 138,4. **Le bout 0 est la période avant le premier site** (jamais classé, `Rewards[0] = 0` dans 100 % des sessions).
- **P2** : un nouveau bout commence à chaque State Change éloigné de plus de 10 unités du précédent (et non à chaque visite).
- **P1** : un seul bout (`Bout = 0` partout), `Correct Bouts = [True]`.
- `Number of Bouts` **inclut le bout 0**.

**Statut d'un bout dans le Feather**, calculé sur la fenêtre [début du bout, sortie du site] 🔍 :

| Statut | P2 | P3/P4 |
|---|---|---|
| correct | 2 State Changes, sans récompense manuelle | 1 ou 2 State Changes, sans récompense manuelle |
| error | 1 State Change | 0 State Change mais des licks |

- Dans les deux cas : **missed** = aucun lick ; **manual** = récompense manuelle dans la fenêtre.
- Les masques s'excluent mutuellement. Les bouts sans sortie observée (souvent le dernier) restent non classés.

**Colonnes trompeuses** ✅ `dbb:AC`, `dbb:FN`
- `Number of Rewarded Licks` = nombre **d'événements Reward** (gouttes) dans [début, sortie]. Ce ne sont pas des licks 🔍 `dbb:FN:493-495`.
- `Number of Non Rewarded Licks` = licks − gouttes dans la fenêtre. **Elle peut être négative.**
- `Time on site` = moyenne(Session Dur − durées de trajet). **Ce n'est pas le temps passé sur le site.**
- `Valid Precision` = (Error + Missed) / Number of Bouts. **Le nom est trompeur.**
- `Proba Reward` / `Proba Switch` sont des **estimations empiriques** en P2/P3 (sur les bouts corrects) et des **valeurs programmées** en P4.
- `Reward Rate` est une **série temporelle** (somme glissante sur 60 s), pas un scalaire.
- `Lick Rates` et `Proba … by Bout` n'ont pas la longueur de `Number of Bouts`.
- `Speed` est en cm/s (médiane glissante sur 5, valeurs < 0 mises à 0) ✅ `dbb:BL:998-1018`.

**Valeurs aberrantes**
- `Session Dur` > 3 h pour VF039 et VF040 le 2024-12-06 (environ 3,7·10⁶ s) et pour VF069 le 2025-12-11.
- 47 sessions durent moins de 60 s ✅.

## A7. Récompenses : quelle colonne pour quelle question

Les trois colonnes comptent **la même chose, des impulsions de valve**, mais sur trois fenêtres emboîtées 🔍 `dbb:FN:286-301,480-495`, `dbb:AC:129` :

| Colonne | Fenêtre | À utiliser pour |
|---|---|---|
| `Total Number of Rewards` | Toute la session, **récompenses manuelles et bout 0 compris** | L'eau reçue (en µL si la calibration est bonne) |
| `Number of Rewarded Licks` | [début du bout, sortie du site], bouts ≥ 1 | Les gouttes obtenues sur les sites |
| `Rewards` (par bout) | [début du bout, dernier State Change + 4 lignes] | Les gouttes avant déplétion. Utilisée pour `Slope` et pour la vue session du dashboard |

- Relation toujours vraie : sum(`Rewards`) ≤ `Number of Rewarded Licks` ≤ `Total Number of Rewards` ✅.
- **En P1**, `Rewards` et `Number of Rewarded Licks` valent 0, parce qu'il n'y a qu'un bout 0. Seule `Total Number of Rewards` compte l'eau (en moyenne 841 gouttes) 🔍.
- Environ 7 % des gouttes en Task tombent juste **après la sortie** d'un site : la souris lèche déjà le site suivant, mais la position est juste sous le seuil de découpage du builder ✅ (session VF077 2026-04-29). Les licks correspondants sont comptés comme « Outside/Invalid ».
- Le dashboard utilise **une 4e définition** : il compte par bout les licks de `Times Rewarded Licks` (un lick suivi d'une goutte dans les 3 lignes) ✅ `app:dashboard/plots/behavior.py:199-228`.

## A8. Définitions de référence (dashboard app2)

Le fichier canonique est `app:dashboard/plots/behavior.py`. Les figures sont calculées en Python et le frontend ne fait que les afficher ✅.

**Types de bouts et taux**
- **Valid** = correct OU error ; **taux d'erreur** = error / valid ✅ `behavior.py:126`.
- **Rewarded licks/min** = `Number of Rewarded Licks` / (`Session Dur`/60). C'est en réalité un **taux de gouttes** ✅ `behavior_figures.py:1019-1030`.
- **Proba_val** = 2e nombre de `Probas` (la probabilité de switch) ✅ `behavior.py:92-101`.

**Échecs consécutifs (CF)**
- Ce sont les licks non récompensés après la dernière goutte du bout. Deux calculs coexistent :
  - **niveau souris** (histogramme, KDE, régression) : recalcul à partir des timestamps (`_bout_event_counts`), uniquement sur **P3 à 0.9/0.3 avec au moins 50 bouts corrects** (`MIN_TASK_CORRECT_BOUTS`), bouts valides avec CF > 0, CF ≤ 30 et gouttes ≤ 7 pour la régression ✅ `behavior_figures.py:1082-1128` ;
  - **niveau session** : colonnes `Licks After` et `Rewards` du Feather, bouts valides avec CF > 0 et gouttes ≤ 7, **sans seuil de 50 ni filtre de proba** ✅ `behavior.py:265-292`.
- **Ces deux sources diffèrent** : `Rewards` dépasse le recalcul de +1 dans 18 % des bouts, et `Licks After` est inférieur au recalcul dans 10 % des bouts ✅ (200 sessions testées par l'exploration).

**Behavior analysis** : 7 panneaux (Valid bouts, Rewarded licks/min, Error bout rate, distribution des CF, gouttes vs CF, CF moyens, pente) ✅ `app:backend/behavior_analysis_figure.py`.

## A9. Le repo `analysis` : ce qu'il faut savoir

- **Source unique** des notebooks : le Feather du NAS, via `log.Parameters` (fichier `src/setup/parameters.txt`, ignoré par git) ✅.
- Modules ✅ :
  - `reward_distribution_utils` : histogramme de `Rewards` ;
  - `session_analysis_utils` (`PlotGenerator`) : figures d'une session ;
  - `post_session_analysis_utils` (`MouseSessionPlotter`) : courbes d'apprentissage ;
  - `general_analysis_utils` : version notebook des graphes de l'app, le plus récent ;
  - `mice_vs_agent_utils` : comparaison souris contre agents RL.
- **« Valid » n'a pas le même sens partout** ✅ :
  - dans `general_analysis_utils.py:256-292`, valid = **correct seul** et engaged = correct + error ;
  - dans le dashboard, valid = correct + error.
  - **Il faut toujours vérifier le masque utilisé avant de comparer des chiffres.**
- **Sites attribués par parité de l'index de bout, avec deux conventions opposées** ✅ :
  - `reward_distribution_utils:139-140` : pair = site 1 ;
  - `session_analysis_utils:86-90` : impair = site 1.
- La **distribution des récompenses** prend **tous** les bouts : bout 0, missed et manual (environ 10 gouttes chacun) ✅ `reward_distribution_utils.py:132-137`.
- **Trois définitions du reward rate** circulent (analysis best_session, mice_vs_agent, dashboard) ✅.
- Exemples de stratégie fixés dans le code : **VF074 = « inference-based »** (pente plate) et **VF051 = « stimulus-bound »** (pente forte) ✅ `general_analysis_utils.py:1494-1533`.
- Filtres de souris codés en dur : ≥ VF049, en excluant VF054, VF055, VF057 et VF063 ✅ `general_analysis_utils.py:1303-1312`.

## A10. Électrophysiologie

**Où sont les données** ✅
- `\\SynoINVIBE_Caze\INVIBE_team_Cazettes\coregistration_db` : brut (`rec/`), histologie, `auto_alignment/`, tracks brainreg. Ce sont aussi **les anciens tris**.
- `\\...\ephys` : **tous les résultats de tri depuis le 2026-12-10** (`alf`, `spikepack`, `ks`, `bombcell`, `motion`, `shift`, `sorting_analyzer`).
- `D:\coregistration_db` : copie de travail du PC de traitement.
- L'app lit `ephys/` si les résultats y sont, sinon `coregistration_db` ✅ `app:dashboard/ephys.py:120-144`.

**Nommage** ✅
- Session `SOURIS_AAAA_MM_JJ`, rangée dans `<racine>/<souris>/<AAAA_MM_JJ>/`.
- `rec/probe00` est obligatoire, `probe01` est optionnelle (double insertion). Fichiers SpikeGLX `*.imec0.*` et `*.imec1.*`.

**Pipeline** (`eph:pipeline/pipeline_run.py`, détail dans `eph:pipeline/README.md`) ✅
1. Copie depuis le NAS avec contrôle SHA-256.
2. Compression mtscomp en `.cbin`.
3. phase_shift, détection des mauvais canaux, passe-bande 300-6000 Hz, interpolation, CAR médiane.
4. Correction de mouvement DREDge (kriging).
5. Kilosort4 (`nblocks = 0` : sa propre correction de dérive est désactivée ; Th 8/7).
6. SortingAnalyzer.
7. Contrôle qualité **Bombcell**.
8. Export **ALF** (IBL).
9. **spikepack** (Zarr).
10. **Synchronisation** comportement/ephys.
11. Publication sur le NAS.

**Bug historique** 🔍 `app:dashboard/ephys.py:117`
- Du **2026-09-17 au ~2026-12-10**, l'analyzer recevait le signal **non filtré**. Formes d'onde, profondeurs, amplitudes, métriques, labels Bombcell et RMS de cette période sont faux.
- L'app affiche un statut : `reprocessed` / `original` / `outdated` / `missing`.

**Bombcell (seuils MUA du labo)** ✅ `eph:pipeline/config.py:106-114`
- |amplitude_median| ≥ 30 µV, SNR ≥ 5, amplitude_cutoff ≤ 0,2, num_spikes ≥ 300, sliding_rp_violation ≤ 0,1, presence_ratio ≥ 0,5.
- Labels possibles : `good`, `mua`, `noise`, `non_soma_good`, `non_soma_mua`.
- **Une métrique NaN passe le niveau MUA** (`nan_policy="ignore"`).

**« Good » n'a pas le même sens partout** ✅
- Dans l'app : `bombcell_label == "good"` strict.
- Dans le log du pipeline et dans spikepack : good + non_soma_good.
- **La colonne `label` (0/1) de `clusters.metrics.csv` n'est PAS Bombcell** : c'est la règle « good » par défaut de l'export IBL.

**ALF** ✅
- `spikes.times` est en secondes, sur l'horloge ephys. `spikes.depths` vient de `spike_locations`.
- `clusters.metrics.csv` contient `amplitude_median, snr, amplitude_cutoff, num_spikes, sliding_rp_violation, presence_ratio, isi_violations_*, label`. **Il ne contient ni `drift_ptp` ni `firing_rate`.**

**Synchronisation** ✅ `eph:pipeline/pipeline_utils.py:1050-1462`
- On ajuste `t_comportement = a·t_ephys + b`, puis on écrit le résultat dans `shift/probeXX/alignment_affine.json`.
- Signal utilisé : ligne numérique 6 du mot de synchronisation SpikeGLX (fichier LF), appariée aux `Bout Start Times` du Feather.
- Contrôle qualité : ≥ 80 % d'événements appariés, résidu médian ≤ 100 ms, p95 ≤ 200 ms. Valeurs typiques : 87-94 % appariés, médiane < 1 ms, dérive de +10 à +13 ppm.
- Quand il y a plusieurs `Version` le même jour, chaque version est testée et la meilleure est gardée (`behavior_version` dans le json).

**Histologie** ✅
- Tracks brainreg, puis `convert_xyz.py` → `xyz_picks.json`, puis GUI d'alignement IBL (clone non modifié), qui écrit `channel_locations.json`.
- L'auto-alignement (`auto_alignment.py` : décodeurs de régions et DTW IBL) produit une proposition.
- **Le choix final se fait dans l'app** (onglet Alignment) : `auto_alignment/probeXX/alignment_choice.json` (manuel ou auto, décalage, note de confiance).
- La région d'une unité est celle de son canal de pic.

**Cibles dans l'app** ✅ `app:backend/recordings_bridge.py:36-107`
- **ALM** = MOs dans un disque de 1 mm autour de AP +2,5 / ML ±1,5 mm.
- **CP** et **ORB** sont définis par leur acronyme Allen.
- Bregma CCF = [5739, 5400, 332] µm, inclinaison « flat-skull » de 5°.

**Ce que l'app affiche** ✅
- Activité régionale : seulement les régions avec ≥ 10 unités good dans le replay, ≥ 3 dans Population.
- Réponses peri-événements z-scorées (arrival, first_lick, first_reward, leave), **essais corrects seulement**.

## A11. Alyx

- Serveur `https://cazettes.iblcore.org`, lab `cazetteslab`, projet `VirtualForaging` ✅.
- Ce que pousse la GUI ✅ `gp:py_ui/alyx_integration.py:72-158`, 423-478 :
  - `n_trials = max(Bout)`, **sans le bout 0** (décalage de −1 avec `Number of Bouts`) ;
  - `n_correct_trials` vient de la colonne CSV `Correct Bout` (**exactement 1 State Change en Task**, alors que le Feather accepte 1 ou 2) ;
  - `water_administration.total` = nombre d'impulsions de valve, **manuelles comprises**, affiché en « µL » ; la valeur envoyée vaut total/1000 en mL ;
  - `reward_rate` inclut les récompenses manuelles.
- Anciens codes de protocole : VF-1, VF-2, VF-T, NP-H (habituation NP) et NP-R (enregistrement NP), convertis en 1stTraining, 2ndTraining, Task et Flexiflipping ✅.
- Depuis le 2026-10-02, les blocs sont stockés explicitement (`blocks.reward_probabilities`, `switch_probabilities`, `bout_counts`) ✅.
- Le tableau « VFT sessions » du dashboard lit **Alyx**. Session viewer et Behavior analysis lisent **le Feather**. **Les chiffres peuvent donc différer d'un onglet à l'autre** ✅.

## A12. Arène (open field)

- `F:\Behavior\<souris>\OFT|LDT\<AAAA_MM_JJ>\` : 34 souris (VF064 à VF097), 94 sessions. Le LDT a lieu le lendemain de l'OFT. Les vidéos SIT sont dans `incomming/SIT` (paires alone/visitor) ✅.
- Pose estimée avec ❓ Lightning Pose (scorer `heatmap_mhcrnn_tracker`) et comportements étiquetés (Rearing, wall_rearing, Grooming, Freezing) ✅.
- Métriques calculées par l'app (`app:dashboard/arena.py`) ✅ :
  - 16 px/cm, centre entre 300 et 700 px, vraisemblance ≥ 0,5, vitesses > 100 cm/s écartées ;
  - résultat écrit dans `arena_metrics.json`, dans le dossier de chaque session.
- `F:\behavior_metrics.sqlite` ne contient **que des métriques d'arène** (OFT/LDT, 27 sessions). Il est **figé depuis le 2026-09-14** et sert seulement de repli ✅.

## A13. L'app (repères pour l'agent)

- Pages ✅ :
  - **Home** : compteurs, cerveau 3D, timeline Alyx ;
  - **Mouse data** : All mice, VFT sessions, Arena sessions, Session viewer, Behavior analysis, Tracking ;
  - **Recordings** : catalogue, puis par enregistrement Alignment, Session replay, Activity, Units, Histology ;
  - **Agent**.
- Rafraîchissement des caches toutes les 30 min (`APP_REFRESH_MINUTES`) ✅.
- Exclusions et chemins ✅ :
  - souris de test exclues : 000, 001, VF000, VF001 ;
  - chemin du Feather codé en dur dans `app:backend/config.py:18`.
- **L'app écrit à deux endroits** : choix et confiance d'alignement sur le NAS, `arena_metrics.json` sur F: ✅.

---

# PARTIE B : à valider ou à trancher

> Réponds directement sous chaque question, ou dis-moi « ok » pour accepter mon hypothèse ❓.

## B1. Définitions à fixer (le plus important pour l'agent)

1. **« Valid bout »** : correct + error (dashboard) ou correct seul (`analysis/general_analysis_utils`) ? *Hypothèse : le dashboard fait foi.*
2. **Bout « correct » en Task** : exactement 1 State Change (CSV, Alyx) ou 1 ou 2 (Feather) ? Que signifient 2 State Changes dans un même bout en Task ?
3. **Récompenses par bout** : laquelle fait référence entre `Rewards` (Feather), le recalcul depuis les timestamps (dashboard, niveau souris) et `Number of Rewarded Licks` ? Faut-il unifier la vue session et la vue souris du dashboard, qui utilisent des sources différentes ?
4. **Échecs consécutifs** : `Licks After` (Feather) ou le recalcul ? Quel seuil d'inclusion : 50 bouts corrects (dashboard) ou 100 bouts avec CF > 0 (analysis) ?
5. **Une session par jour** : faut-il garder la dernière version, toutes les versions, ou une session par (date, protocole) ? La règle actuelle de l'agent (« dernière Version ») peut supprimer une session d'un autre protocole le même jour.
6. **Site 1 et site 2** : quelle convention de parité ? Le bout 1 est-il toujours le site jaune ?
7. **« Good unit »** : faut-il compter `non_soma_good` ?
8. **Restreindre les analyses d'échecs à switch = 0,3** : est-ce voulu ? Comment traiter les sessions à blocs (`"90/30; 45/15"` est ignoré par le parseur) ?

## B2. Faits à confirmer

9. Le volume cible est-il bien **1 µL par goutte** sur tous les rigs ? Où sont archivées les calibrations ?
10. La règle « retirer la souris si le taux de bouts est < 12 après 30 min » est-elle toujours en vigueur ?
11. Que transporte la ligne de synchronisation 6 (une impulsion par début de bout ?), et pourquoi environ 10 % des événements ne s'apparient-ils pas ?
12. Que signifient Recording Type 3 (opto ?), `Uninterpreted Field 7`, Rig = `'NotFound'`, SDT dans Alyx (= LDT ?) ?
13. VF074 « inference-based » et VF051 « stimulus-bound » : sont-ce des exemples validés scientifiquement ?
14. Pourquoi exclure VF054, VF055, VF057, VF063 et les souris < VF049 dans « best session » ?
15. Le schéma 3D du rig (`app2/docs/rig-schematic`, sondes à 3°, Sensapex surélevés) correspond-il à un montage réel ou à un projet ?
16. Le seuil de détection des licks est-il retouché à la main à chaque session ? À la migration, il est passé de 400 (rig3) à 100 partout.
17. Quels anciens notebooks (`test/create_reward_distribution`, `Lucie/first_notebook`, `post_session_analysis`) sont encore utilisés ? Plusieurs sont cassés.

## B3. Décisions à prendre

18. ~~Ajouter `db_builder` aux repos de l'agent~~ **Fait le 2026-12-17** : cloné dans `Documents/db_builder` et déclaré dans `settings.yaml`. ⚠️ Deux notebooks de `db_builder/test/` contiennent le **mot de passe du NAS en clair**, et il est dans l'historique git. Ils sont exclus de l'agent et tout secret écrit en dur est masqué. **À faire de ton côté : changer ce mot de passe et le retirer des notebooks.**
19. Où ranger la connaissance validée : quelles parties dans `global_package`, `ephys` ou `analysis`, et quelles parties restent centrales ?
20. Le contexte scientifique (hypothèses, cohortes en cours, qui travaille sur quoi) est absent du code. Peux-tu le dicter, ou existe-t-il une page Notion à lire ?

---

# PARTIE C : bugs et incohérences repérés

## C1. Risque pour les données (à regarder en premier)

- **Mot de passe du NAS en clair dans `db_builder`** : on le trouve dans `test/test_vf077_flexiflipping_binary_loader.ipynb` et `test/update_flexiflipping_csv_and_database.ipynb` (ligne `os.environ['SMB_PASSWORD'] = …`). Il est committé, donc présent dans l'historique git et lisible par tous ceux qui ont accès au repo. **Il faut changer ce mot de passe**, puis le lire depuis une variable d'environnement 🔍.
- **Le pipeline ephys supprime le `.bin` brut du NAS** après vérification du `.cbin` (SHA1), alors que le commentaire de `config.py` dit que les originaux du NAS restent intacts 🔍 `eph:pipeline/pipeline_run.py:182-213` vs `eph:pipeline/config.py:116-118`. Est-ce voulu ? La compression mtscomp est sans perte ❓.
- **Le volume réel d'une goutte dépend de l'état de la carte Harp.** La tâche n'écrit jamais la durée d'ouverture. Après un OpenValve à 10 000 ms sans « Set Valve Parameter », ou après un redémarrage, les gouttes peuvent être énormes ✅.
- ❓ **Workflows NoCues_VR et DynProba** : leur chemin d'enregistrement n'a pas de lettre de lecteur et n'est pas remappé. Sur rig2 et rig3, les données pourraient ne pas arriver là où le post-traitement les cherche ✅ `gp:BonsaiFun/generate_externalized_workflows.py:376`.
- **TaskLaser n'enregistre aucune donnée** (groupe Write désactivé) ✅.
- **ID souris tronqué** par `mouse_id[2:5]` : VF3965 à VF3970 deviennent tous « 396 » dans `MetaData.bin` ✅ `gp:VFT_gui_01.py:1057`.
- **Seuil de lick perdu à la migration** vers Externalized ✅.

## C2. Unités et étiquettes fausses

- Les « µL » partout (GUI, Alyx, dashboard) sont des **nombres d'impulsions**. C'est juste seulement si la calibration donne exactement 1 µL par goutte. Ils incluent aussi les récompenses manuelles.
- « Rewarded licks » compte des gouttes. `Time on site` et `Valid Precision` ne mesurent pas ce que leur nom annonce.
- Faute de frappe « Flexifliping » dans le dashboard ✅ `app:dashboard/plots/behavior.py:37`.
- `_recording_code` ramène le code 3 à 0 ; NP-R est classé Flexiflipping dans l'app, mais Task dans la GUI ✅ `app:dashboard/alyx_normalization.py:95,113-118`.

## C3. Bugs dans l'app

- `EphysService.analysis()` prend la dernière version comportementale du jour **sans vérifier `behavior_version`** : par exemple VF069 2025-12-04 est alignée sur v1 mais affichée avec v3 ✅ `app:backend/ephys_bridge.py:523-530`.
- La figure de sélectivité QC utilise toujours les seuils Bombcell intégrés (avec `drift_ptp` et `rp_contamination`, absents du CSV) au lieu de ceux de la config ✅ `app:dashboard/ephys.py:1171-1221`.
- « Review: Required » est toujours affiché, car `review_required` est codé à True ✅.
- `_session_cards` compte la longueur de `Correct Bouts`, c'est-à-dire **tous** les bouts ✅ `app:backend/ephys_bridge.py:308`.
- Les sessions sont cherchées par Date + Version sans le protocole, donc de façon ambiguë les jours à deux protocoles ✅ `app:backend/behavior_bridge.py:246,384`.
- Les rôles admin et user ne sont vérifiés par aucune route ✅.

## C4. Bugs dans `analysis`

- `Training Type` est un entier, mais `post_session_analysis_utils` le compare à `'1'`, `'2'` et `'3'` : les fonds de phase sont vides, et ❓ `> '1'` lève une TypeError.
- Dans `post_session` : la courbe Rewards vaut toujours 0, la CF est fausse, la figure « Proportion of errors » trace le lick rate, le statut des bouts utilise `len()` au lieu de `sum()`, et la distribution normalisée vaut toujours 1 ✅.
- Dépendances non déclarées : brokenaxes, python-dotenv, opencv, openpyxl. Plusieurs imports cassés ✅.

## C5. Ce que la connaissance actuelle de l'agent dit de faux

À corriger dans `claude_workspace/CLAUDE.md`, `knowledge/data_catalog.yaml` et la skill `ephys-data` :
- Grain du Feather : il faut **Mouse_ID × Date × Protocol × Version**, et non Mouse_ID × Date × Version.
- « Probas est une condition de Task, ex. 50/50 » : en réalité Probas existe en P2, P3 et P4, et 50/50 n'existe pas.
- Il manque les colonnes de récompense, la règle sur P1, le bout 0 et les colonnes trompeuses.
- « rewarded_lick_rate n'est pas le taux de récompense » : c'est faux, c'est essentiellement un taux de gouttes.
- `behavior_metrics` est décrit comme des métriques comportementales VFT : ce sont des métriques d'arène, figées. La table `sit_sessions` n'existe pas, et le tracking est probablement Lightning Pose, pas DeepLabCut.
- Ephys :
  - l'agent ne regarde que `coregistration_db`, donc les anciens tris, et ignore `ephys/` ;
  - `drift_ptp` est annoncé dans `clusters.metrics.csv` alors qu'il n'y est pas ;
  - « probe00 = ALM, probe01 = STR » est obsolète ;
  - le bug de filtrage du 2026-09-17 n'est pas mentionné.
- L'agent ne voit pas le NAS dans son bac à sable (les chemins UNC ne sont pas montés). Il ne peut donc pas lire les spikes ephys avec `run_python`.
