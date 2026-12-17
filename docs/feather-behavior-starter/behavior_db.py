"""Chargement et définitions de référence pour la base behavior VFT (Feather).

Les définitions (bouts correct / error / valid, taux d'erreur, une session par
souris et par jour, échecs et récompenses par bout) reprennent celles du
dashboard du labo (app2: dashboard/plots/behavior.py). Garder ce fichier aligné
avec lui : si une définition change là-bas, la changer ici.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as feather

NAS_PATH = Path(r"\\SynoINVIBE_Caze\INVIBE_team_Cazettes\data\database\full_db_all_rigs.feather")
# Copie locale conseillée (le fichier fait ~1 Go) : définir BEHAVIOR_FEATHER pour la pointer.
DEFAULT_PATH = Path(os.environ.get("BEHAVIOR_FEATHER", NAS_PATH))

PLACEHOLDER_IDS = {"000", "001", "VF000", "VF001"}
PROTOCOL_LABELS = {1: "Training 1", 2: "Training 2", 3: "Task", 4: "Flexiflipping"}
MIN_TASK_CORRECT_BOUTS = 50  # règle d'inclusion des analyses d'échecs consécutifs

SESSION_COLUMNS = [
    "Mouse_ID", "Date", "Version", "Protocol", "Probas", "Theoretic Probas", "Rig",
    "Session Dur", "Number of Bouts", "Correct Bouts", "Error Bouts", "Missed Bouts",
    "Manual Reward Bouts",
]


def columns(path: Path | str = DEFAULT_PATH) -> list[str]:
    """Noms des colonnes, sans lire les données."""
    return feather.read_table(path, memory_map=True).schema.names


def load(columns: list[str] | None = None, path: Path | str = DEFAULT_PATH,
         mice: list[str] | None = None, drop_placeholders: bool = True) -> pd.DataFrame:
    """Lit le Feather (seulement les colonnes demandées) et normalise les clés.

    Toujours passer ``columns`` : les colonnes listes (Timestamps, Speed, Position…)
    pèsent l'essentiel du fichier.
    """
    if columns is not None:
        columns = list(dict.fromkeys(["Mouse_ID", "Date", "Version", *columns]))
    table = feather.read_table(path, columns=columns, memory_map=True)
    df = table.to_pandas()
    df["Mouse_ID"] = df["Mouse_ID"].astype(str)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Version"] = df["Version"].astype(str)
    if "Protocol" in df:
        df["Protocol"] = pd.to_numeric(df["Protocol"], errors="coerce").astype("Int64")
    if "Probas" in df:
        df["Proba_val"] = df["Probas"].apply(parse_proba)
    if drop_placeholders:
        df = df[~df["Mouse_ID"].isin(PLACEHOLDER_IDS)]
    if mice is not None:
        df = df[df["Mouse_ID"].isin([str(m) for m in mice])]
    return df.sort_values(["Mouse_ID", "Date", "Version"], kind="stable").reset_index(drop=True)


def last_version_per_day(df: pd.DataFrame) -> pd.DataFrame:
    """Une session par souris et par jour = la dernière Version (règle des vues du dashboard)."""
    df = df.assign(_v=pd.to_numeric(df["Version"], errors="coerce"))
    df = df.sort_values(["Mouse_ID", "Date", "_v", "Version"], kind="stable")
    return df.groupby(["Mouse_ID", "Date"], as_index=False, sort=False).last().drop(columns="_v")


def parse_proba(p) -> float | None:
    """'0.9/0.3' -> 0.3 (seconde composante). Garder le libellé d'origine pour les rapports."""
    if p is None or (isinstance(p, float) and pd.isna(p)) or "/" not in str(p):
        return None
    try:
        return float(str(p).split("/")[1])
    except ValueError:
        return None


def _mask(value, size: int | None = None) -> np.ndarray:
    arr = np.zeros(0, bool) if value is None else np.asarray(value, dtype=bool).ravel()
    if size is None:
        return arr
    out = np.zeros(size, bool)
    out[: min(size, len(arr))] = arr[:size]
    return out


def bout_masks(row) -> dict[str, np.ndarray]:
    """Masques booléens par bout, alignés sur la même longueur."""
    names = {"correct": "Correct Bouts", "error": "Error Bouts",
             "missed": "Missed Bouts", "manual": "Manual Reward Bouts"}
    raw = {k: row.get(c) for k, c in names.items()}
    size = max(len(_mask(v)) for v in raw.values())
    masks = {k: _mask(v, size) for k, v in raw.items()}
    masks["valid"] = masks["correct"] | masks["error"]
    return masks


def add_bout_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Ajoute correct, error, valid, missed, error_rate, minutes, valid_per_min."""
    counts = df.apply(lambda r: {k: int(m.sum()) for k, m in bout_masks(r).items()}, axis=1)
    out = df.join(pd.DataFrame(list(counts), index=df.index))
    out["error_rate"] = np.where(out["valid"] > 0, out["error"] / out["valid"].where(out["valid"] > 0), np.nan)
    if "Session Dur" in out:
        out["minutes"] = out["Session Dur"] / 60
        out["valid_per_min"] = out["valid"] / out["minutes"].where(out["minutes"] > 0)
    return out


def _flat_times(value) -> np.ndarray:
    if value is None:
        return np.zeros(0)
    parts = [np.asarray(v, dtype=float).ravel() for v in value] if len(value) and np.ndim(value[0]) else [np.asarray(value, dtype=float)]
    arr = np.concatenate(parts) if parts else np.zeros(0)
    return np.sort(arr[~np.isnan(arr)])


def failures_and_rewards_per_bout(row) -> tuple[list[int], list[int]]:
    """Échecs (licks non récompensés après la dernière récompense) et récompenses par bout.

    Colonnes nécessaires : Timestamps, Bout for Timestamps, Times Rewarded Licks,
    Times Non Rewarded Licks. Même logique que compute_failures / count_reward_per_bout
    du dashboard.
    """
    timestamps = np.asarray(row.get("Timestamps") if row.get("Timestamps") is not None else [], dtype=float)
    bouts = np.asarray(row.get("Bout for Timestamps") if row.get("Bout for Timestamps") is not None else [], dtype=float)
    if not len(timestamps) or not len(bouts):
        return [], []
    ids, first, inverse = np.unique(bouts, return_index=True, return_inverse=True)
    last = np.full(len(ids), -1, dtype=np.int64)
    np.maximum.at(last, inverse, np.arange(len(bouts)))
    starts, ends = timestamps[first], timestamps[last]
    ok = (ids == ids) & (starts <= ends)
    rewarded = _flat_times(row.get("Times Rewarded Licks"))
    non_rewarded = _flat_times(row.get("Times Non Rewarded Licks"))
    left = np.searchsorted(rewarded, starts, side="left")
    right = np.searchsorted(rewarded, ends, side="right")
    rewards = np.where(ok, right - left, 0)
    fail_left = np.searchsorted(non_rewarded, starts, side="left")
    has_reward = ok & (rewards > 0)
    fail_left[has_reward] = np.searchsorted(non_rewarded, rewarded[right[has_reward] - 1], side="right")
    failures = np.where(ok, np.searchsorted(non_rewarded, ends, side="right") - fail_left, 0)
    return failures.tolist(), rewards.tolist()


if __name__ == "__main__":
    sessions = add_bout_counts(last_version_per_day(load(SESSION_COLUMNS)))
    print(f"{sessions['Mouse_ID'].nunique()} souris, {len(sessions)} sessions "
          f"({sessions['Date'].min():%Y-%m-%d} -> {sessions['Date'].max():%Y-%m-%d})")
    print(sessions.groupby("Protocol")[["valid", "error_rate"]].mean().round(3))
