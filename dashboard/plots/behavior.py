"""Behavior calculations shared by the figures and the API.

Bout vocabulary (lab definitions, used everywhere in the app):

- correct bout: the mouse licked at the site and deactivated it ("Correct Bouts").
- error bout: the mouse licked at least once at the site without deactivating it
  ("Error Bouts").
- valid bout: the mouse licked at least once at the site, i.e. correct or error.
- missed bout: the mouse did not lick at the site ("Missed Bouts").

Manual reward bouts are not valid bouts. Error rate = error / valid = 1 - correct / valid.
"""

import ast

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


# Task sessions need at least this many correct bouts to enter the consecutive-failure analyses.
MIN_TASK_CORRECT_BOUTS = 50

# Colours of each bout outcome (session timeline bars, replay timeline background).
BOUT_OUTCOME_COLORS = {
    "Correct": "#3E9B6E",
    "Error": "#E39B3B",
    "Missed": "#D2504C",
    "Manual reward": "#4F86C6",
    "Unclassified": "#AEB8C4",
}

PROTOCOL_LABELS = {
    1: "Training 1",
    2: "Training 2",
    3: "Task",
    4: "Flexifliping",
}


# =============================================================================
# BASIC HELPERS
# =============================================================================
def ensure_list(x):
    if isinstance(x, list):
        return x
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, str):
        try:
            return ast.literal_eval(x)
        except Exception:
            return []
    return []


def ensure_array(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, list):
        try:
            return np.asarray(x)
        except Exception:
            return np.array([], dtype=float)
    if isinstance(x, str):
        try:
            val = ast.literal_eval(x)
            return np.asarray(val)
        except Exception:
            return np.array([], dtype=float)
    return np.array([], dtype=float)


def flatten_nested_times(x):
    arr = ensure_array(x)

    if arr.size == 0:
        return []

    if len(arr) > 0 and isinstance(arr[0], (list, np.ndarray)):
        out = []
        for block in arr:
            if isinstance(block, np.ndarray):
                out.extend(block.tolist())
            else:
                out.extend(list(block))
        return out

    return arr.tolist()


def parse_proba(p):
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return None
    p = str(p)
    if "/" not in p:
        return None
    try:
        return float(p.split("/")[1])
    except Exception:
        return None


def _fit_length(mask, target_len):
    if target_len is None:
        return mask
    out = np.zeros(int(target_len), dtype=bool)
    size = min(len(mask), int(target_len))
    out[:size] = mask[:size]
    return out


def correct_bout_mask_from_row(row, target_len=None):
    """Correct bouts: the mouse licked at the site and deactivated it ("Correct Bouts").

    ``target_len`` pads with False or truncates.
    """
    return _fit_length(ensure_array(row.get("Correct Bouts")).astype(bool), target_len)


def error_bout_mask_from_row(row, target_len=None):
    """Error bouts: at least one lick at the site without deactivating it ("Error Bouts")."""
    return _fit_length(ensure_array(row.get("Error Bouts")).astype(bool), target_len)


def valid_bout_mask_from_row(row, target_len=None):
    """Valid bouts: at least one lick at the site, i.e. correct or error bouts.

    Missed bouts (no lick at the site) and manual reward bouts are excluded.
    This is the bout set of every consecutive-failure analysis.
    """
    correct = ensure_array(row.get("Correct Bouts")).astype(bool)
    error = ensure_array(row.get("Error Bouts")).astype(bool)
    size = max(len(correct), len(error)) if target_len is None else int(target_len)
    return _fit_length(correct, size) | _fit_length(error, size)


def count_correct_bouts(row):
    """Number of correct bouts (licked and deactivated the site)."""
    return int(correct_bout_mask_from_row(row).sum())


def count_valid_bouts(row):
    """Number of valid bouts (at least one lick at the site): correct + error."""
    return int(valid_bout_mask_from_row(row).sum())


def fit_exponential_trend_with_band(y_values):
    y = np.asarray(y_values, dtype=float)
    x = np.arange(len(y), dtype=float)

    mask = np.isfinite(y) & (y > 0)
    x_fit = x[mask]
    y_fit = y[mask]

    if len(y_fit) < 2:
        return None

    log_y = np.log(y_fit)

    model = LinearRegression()
    model.fit(x_fit.reshape(-1, 1), log_y)

    log_pred = model.predict(x_fit.reshape(-1, 1))
    residuals = log_y - log_pred
    sigma_log = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0

    a = float(np.exp(model.intercept_))
    b = float(model.coef_[0])

    x_smooth = np.linspace(x.min(), x.max(), 300)
    y_smooth = a * np.exp(b * x_smooth)

    y_lower = y_smooth * np.exp(-sigma_log)
    y_upper = y_smooth * np.exp(+sigma_log)

    return {
        "x_smooth": x_smooth,
        "y_smooth": y_smooth,
        "y_lower": y_lower,
        "y_upper": y_upper,
    }


def prepare_mouse_dataframe(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Date_norm"] = df["Date"].dt.normalize()
    df["Mouse_ID"] = df["Mouse_ID"].astype(str)
    df["Version"] = df["Version"].astype(str)
    df["Protocol"] = pd.to_numeric(df["Protocol"], errors="coerce").astype("Int64")
    df["Proba_val"] = df["Probas"].apply(parse_proba)
    return df.sort_values(["Mouse_ID", "Date", "Version"]).reset_index(drop=True)


# =============================================================================
# CORE ANALYSIS
# =============================================================================
def _bout_event_counts(row):
    """Count events using one grouping pass and binary searches per bout.

    Preserve the original first/last sample bounds, including unsorted input,
    duplicate event times, and NaN bout identifiers (which have no samples).
    """
    timestamps = ensure_array(row.get("Timestamps"))
    bouts = ensure_array(row.get("Bout for Timestamps"))
    if len(timestamps) == 0 or len(bouts) == 0:
        return [], []
    identifiers, first, inverse = np.unique(bouts, return_index=True, return_inverse=True)
    last = np.full(len(identifiers), -1, dtype=np.int64)
    np.maximum.at(last, inverse, np.arange(len(bouts)))
    starts, ends = timestamps[first], timestamps[last]
    valid = (identifiers == identifiers) & (starts <= ends)
    rewarded = np.sort(np.asarray(flatten_nested_times(row.get("Times Rewarded Licks", [])), dtype=float))
    non_rewarded = np.sort(np.asarray(flatten_nested_times(row.get("Times Non Rewarded Licks", [])), dtype=float))
    rewarded = rewarded[~np.isnan(rewarded)]
    non_rewarded = non_rewarded[~np.isnan(non_rewarded)]
    left = np.searchsorted(rewarded, starts, side="left")
    right = np.searchsorted(rewarded, ends, side="right")
    rewards = np.where(valid, right - left, 0)
    failure_left = np.searchsorted(non_rewarded, starts, side="left")
    has_reward = valid & (rewards > 0)
    failure_left[has_reward] = np.searchsorted(
        non_rewarded, rewarded[right[has_reward] - 1], side="right"
    )
    failures = np.where(valid, np.searchsorted(non_rewarded, ends, side="right") - failure_left, 0)
    return failures.tolist(), rewards.tolist()


def compute_failures(row):
    return _bout_event_counts(row)[0]


def count_reward_per_bout(row):
    return _bout_event_counts(row)[1]


def count_licks(row, lick_type):
    column_map = {
        "rewarded": "Times Rewarded Licks",
        "non_rewarded": "Times Non Rewarded Licks",
        "invalid": "Times Invalid Licks",
    }
    column_name = column_map.get(lick_type)

    if not column_name:
        return 0

    data = ensure_array(row.get(column_name))
    if len(data) == 0:
        return 0

    if len(data) > 0 and isinstance(data[0], (list, np.ndarray)):
        return sum(len(x) for x in data)

    return len(data)


# =============================================================================
# OVERVIEW PLOTS
# =============================================================================
# =============================================================================
# SESSION FOCUS PLOTS
# =============================================================================
def prepare_session_arrays(session, reward_cut=7):
    """Rewards and consecutive failures of one session's valid bouts, like the mouse-level plots."""
    rewards = np.asarray(ensure_list(session["Rewards"]), dtype=float)
    failures = np.asarray(ensure_list(session["Licks After"]), dtype=float)
    valid_bouts = valid_bout_mask_from_row(session)

    n = min(len(rewards), len(failures), len(valid_bouts))
    rewards = rewards[:n]
    failures = failures[:n]
    valid_bouts = valid_bouts[:n]

    rewards = rewards[valid_bouts]
    failures = failures[valid_bouts]

    mask = np.isfinite(rewards) & np.isfinite(failures)
    rewards = rewards[mask]
    failures = failures[mask]

    mask = failures > 0
    rewards = rewards[mask]
    failures = failures[mask]

    mask = rewards <= reward_cut
    rewards = rewards[mask]
    failures = failures[mask]

    return rewards, failures, int(np.sum(valid_bouts))


# =============================================================================
# CALENDAR HELPERS
# =============================================================================
# =============================================================================
# SESSION FOCUS - BOUT TIMELINE
# =============================================================================
def extract_bout_timeline_data(session):
    timestamps = ensure_array(session.get("Timestamps")).astype(float)
    bouts = ensure_array(session.get("Bout for Timestamps"))

    rewarded = flatten_nested_times(session.get("Times Rewarded Licks", []))
    non_rewarded = flatten_nested_times(session.get("Times Non Rewarded Licks", []))

    # Per-bout boolean masks, indexed like the sorted bout ids.
    def mask(column):
        return ensure_array(session.get(column, [])).astype(bool).reshape(-1)

    outcome_masks = [
        ("Correct", mask("Correct Bouts")),
        ("Error", mask("Error Bouts")),
        ("Missed", mask("Missed Bouts")),
        ("Manual reward", mask("Manual Reward Bouts")),
    ]

    if len(timestamps) == 0 or len(bouts) == 0:
        return None

    n = min(len(timestamps), len(bouts))
    timestamps = timestamps[:n]
    bouts = bouts[:n]

    unique_bouts = np.unique(bouts)
    unique_bouts_sorted = np.sort(unique_bouts)

    rows = []
    for i, b in enumerate(unique_bouts_sorted):
        mask = bouts == b
        t = timestamps[mask]

        if len(t) == 0:
            continue

        t_start = float(np.min(t))
        t_end = float(np.max(t))
        duration = max(t_end - t_start, 1e-6)

        r = sum(t_start <= x <= t_end for x in rewarded)
        nr = sum(t_start <= x <= t_end for x in non_rewarded)
        outcome = next((name for name, values in outcome_masks if i < len(values) and values[i]), "Unclassified")
        m = 1 if outcome == "Manual reward" else 0

        rows.append((b, t_start, t_end, duration, r, nr, m, outcome, i))

    if not rows:
        return None

    arr = np.array(rows, dtype=object)
    return {
        "bout_id": arr[:, 0],
        "t_start": arr[:, 1].astype(float),
        "t_end": arr[:, 2].astype(float),
        "duration": arr[:, 3].astype(float),
        "rewarded": arr[:, 4].astype(float),
        "non_rewarded": arr[:, 5].astype(float),
        "manual": arr[:, 6].astype(float),
        "outcome": arr[:, 7].astype(str),
        "bout_index": arr[:, 8].astype(int),
    }


