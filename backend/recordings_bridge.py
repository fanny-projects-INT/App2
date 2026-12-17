"""Lab-wide recordings catalog and probe-in-atlas geometry for the Recordings page.

One row per probe insertion found on the NAS (see ``ephys_bridge.discover``):
unit counts (Bombcell), good units per target region (ALM / CP / ORB),
motion drift (DREDge displacement), the auto-alignment proposal, the
behavior clock sync and the insertion geometry in Allen CCF / bregma space.
Rows are memoized by the modification time of their source files, so a
periodic snapshot refresh only re-reads recordings that changed.
"""

from __future__ import annotations

import base64
from datetime import datetime
from functools import lru_cache
from io import BytesIO
import json
import os
from pathlib import Path
import re
import threading

import numpy as np
import pandas as pd
from PIL import Image

from dashboard import ephys
from backend.ephys_bridge import (
    ALIGNMENT_CHOICES, ALIGNMENT_CONFIDENCES, CONFIDENCE_KEYS, alignment_choice_path, alignment_in_use, casefold_path, result_path, results_sorted_at, results_status, manual_shift_of, manual_shifted_path,
    proposed_locations_path, read_alignment_choice,
)


# Allen CCF position of bregma, in µm, as (AP, DV, ML) – same convention as the probe tracks.
BREGMA_APDVML = np.array([5400.0, 332.0, 5739.0])
TARGET_REGIONS = ("ALM", "CP", "ORB")
TARGET_STRUCTURES = {"CP": "CP", "ORB": "ORB"}
# Display colours of the target volumes (ALM red, ORB green, CP blue).
TARGET_COLORS = {"ALM": "#e5484d", "CP": "#3b82f6", "ORB": "#2fa36b"}

# ALM is not an Allen structure: it is the part of MOs around AP +2.5 mm, ML ±1.5 mm from
# bregma (Guo et al. 2014; Li et al. 2015). Here: MOs within 1 mm of that point in the
# horizontal plane, so every cortical layer below it is included.
MOS_ID = 993
# Cosmos divisions (the region decoders' classes) by Allen structure id.
COSMOS_IDS = {315: "Isocortex", 698: "OLF", 1089: "HPF", 703: "CTXsp", 623: "CNU", 549: "TH",
              1097: "HY", 313: "MB", 1065: "HB", 512: "CB"}
# A decoder "prefers" a placement when its mean log-probability per channel is better by this much.
DECODER_MARGIN = 0.2
ALM_CENTER_UM = (2500.0, 1500.0)  # (AP, |ML|) from bregma
ALM_RADIUS_UM = 1000.0

# The Allen CCF is pitched nose-down by about 5° relative to a flat skull (bregma and lambda at
# the same DV; see the iblatlas docs). Everything displayed (meshes, coronal sections, tracks,
# bregma coordinates, angles) is turned nose-up by this angle around bregma, so the viewers are
# in flat-skull space. Atlas lookups (regions, ALM) stay in native CCF.
FLAT_SKULL_PITCH_DEG = 5.0
# Bregma-lambda distance of the adult C57BL/6 mouse skull (Paxinos & Franklin), in µm.
BREGMA_LAMBDA_UM = 4200.0
_PITCH_COS = float(np.cos(np.radians(FLAT_SKULL_PITCH_DEG)))
_PITCH_SIN = float(np.sin(np.radians(FLAT_SKULL_PITCH_DEG)))


def to_flat_skull(points_apdvml) -> np.ndarray:
    """CCF (AP, DV, ML) µm -> flat-skull (AP, DV, ML) µm, same axes, turned nose-up around bregma."""
    points = np.asarray(points_apdvml, dtype=float)
    ap = points[..., 0] - BREGMA_APDVML[0]
    dv = points[..., 1] - BREGMA_APDVML[1]
    out = points.copy()
    # AP grows posterior, DV grows ventral: nose-up lifts anterior points (smaller DV).
    out[..., 0] = BREGMA_APDVML[0] + ap * _PITCH_COS - dv * _PITCH_SIN
    out[..., 1] = BREGMA_APDVML[1] + ap * _PITCH_SIN + dv * _PITCH_COS
    return out


def from_flat_skull(points_apdvml) -> np.ndarray:
    """Inverse of :func:`to_flat_skull`."""
    points = np.asarray(points_apdvml, dtype=float)
    ap = points[..., 0] - BREGMA_APDVML[0]
    dv = points[..., 1] - BREGMA_APDVML[1]
    out = points.copy()
    out[..., 0] = BREGMA_APDVML[0] + ap * _PITCH_COS + dv * _PITCH_SIN
    out[..., 1] = BREGMA_APDVML[1] - ap * _PITCH_SIN + dv * _PITCH_COS
    return out


def in_alm(ap_um, ml_um) -> bool:
    """``ap_um``/``ml_um``: bregma-relative µm (AP positive anterior)."""
    try:
        ap, ml = float(ap_um), float(ml_um)
    except (TypeError, ValueError):
        return False
    if not (np.isfinite(ap) and np.isfinite(ml)):
        return False
    return float(np.hypot(ap - ALM_CENTER_UM[0], abs(ml) - ALM_CENTER_UM[1])) <= ALM_RADIUS_UM


def target_of(acronym: str | None, ap_um=None, ml_um=None) -> str | None:
    """Target of a site: ALM needs the position (MOs inside the ALM disc), CP / ORB only the acronym."""
    value = str(acronym or "")
    if value.startswith("MOs"):
        return "ALM" if in_alm(ap_um, ml_um) else None
    if value == "CP":
        return "CP"
    if value.startswith("ORB"):
        return "ORB"
    return None


def _json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _finite(value, digits: int = 2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if np.isfinite(number) else None


# -- Allen atlas ---------------------------------------------------------------------


class AllenAtlas:
    """Structure colors, annotation slices and decimated meshes of the 25 µm Allen atlas."""

    def __init__(self, atlas_dir: Path):
        self.atlas_dir = Path(atlas_dir)
        self._lock = threading.Lock()
        self._structures: dict | None = None

    @property
    def structures(self) -> dict:
        with self._lock:
            if self._structures is None:
                records = []
                path = self.atlas_dir / "structures.json"
                if path.is_file():
                    with path.open(encoding="utf-8") as handle:
                        records = json.load(handle)
                self._structures = {
                    "by_acronym": {str(item["acronym"]): item for item in records},
                    "by_id": {int(item["id"]): item for item in records},
                }
            return self._structures

    def color(self, acronym: str | None) -> str:
        item = self.structures["by_acronym"].get(str(acronym or ""))
        if not item:
            return "#5b6675"
        red, green, blue = item.get("rgb_triplet", [120, 130, 140])
        return f"#{int(red):02x}{int(green):02x}{int(blue):02x}"

    def cosmos(self, acronym: str | None) -> str:
        """Cosmos-level parent (the 10 major divisions, ``root`` for fibre tracts/ventricles, ``void`` outside)."""
        value = str(acronym or "")
        if value in ("", "void", "unassigned"):
            return "void"
        item = self.structures["by_acronym"].get(value)
        if not item:
            return "root"
        for structure_id in reversed(item.get("structure_id_path") or []):
            name = COSMOS_IDS.get(int(structure_id))
            if name:
                return name
        return "root"

    def name(self, acronym: str | None) -> str:
        item = self.structures["by_acronym"].get(str(acronym or ""))
        return str(item["name"]) if item else str(acronym or "Outside brain")

    @property
    def annotation_path(self) -> Path:
        return self.atlas_dir / "annotation.tiff"

    def coronal_png(self, index: int) -> bytes | None:
        return _coronal_png(str(self.annotation_path), str(self.atlas_dir / "structures.json"), int(index))

    def meshes(self) -> dict:
        return _atlas_meshes(str(self.atlas_dir))

    def region_mesh(self, acronym: str) -> dict | None:
        """Decimated flat-skull mesh of one Allen structure (e.g. an area added to the recordings filter), None if unknown."""
        return _structure_mesh(str(self.atlas_dir), acronym, 110.0)

    def dorsal_png(self) -> bytes | None:
        return _dorsal_png(str(self.annotation_path), str(self.atlas_dir / "structures.json"))


def _decimate(vertices: np.ndarray, faces: np.ndarray, cell_um: float) -> tuple[np.ndarray, np.ndarray]:
    """Vertex-clustering decimation: merge vertices sharing a cell, drop collapsed faces."""
    keys = np.floor(vertices / cell_um).astype(np.int64)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    merged = np.zeros((len(counts), 3), dtype=float)
    np.add.at(merged, inverse, vertices)
    merged /= counts[:, None]
    remapped = inverse[faces]
    keep = (remapped[:, 0] != remapped[:, 1]) & (remapped[:, 1] != remapped[:, 2]) & (remapped[:, 0] != remapped[:, 2])
    return merged, remapped[keep]


@lru_cache(maxsize=2)
def _structures(atlas_dir: str) -> dict:
    """Allen structures by acronym."""
    path = Path(atlas_dir) / "structures.json"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return {str(item["acronym"]): item for item in json.load(handle)}


@lru_cache(maxsize=64)
def _structure_mesh(atlas_dir: str, acronym: str, cell_um: float) -> dict | None:
    """Mesh of an Allen structure in flat-skull (AP, DV, ML) µm, like the probe tracks; None if it has no mesh."""
    item = _structures(atlas_dir).get(acronym, {"id": 997} if acronym == "root" else None)
    if item is None:
        return None
    path = Path(atlas_dir) / "meshes" / f"{int(item['id'])}.obj"
    if not path.is_file():
        return None
    vertices, faces = ephys.load_obj_mesh(str(path), ())
    vertices, faces = _decimate(np.asarray(vertices, dtype=float), np.asarray(faces), cell_um)
    vertices = to_flat_skull(vertices)
    red, green, blue = item.get("rgb_triplet", [200, 200, 200])
    return {
        "acronym": acronym, "name": item.get("name", acronym),
        "color": f"#{int(red):02x}{int(green):02x}{int(blue):02x}",
        "ap": np.round(vertices[:, 0]).astype(int).tolist(),
        "dv": np.round(vertices[:, 1]).astype(int).tolist(),
        "ml": np.round(vertices[:, 2]).astype(int).tolist(),
        "i": faces[:, 0].astype(int).tolist(), "j": faces[:, 1].astype(int).tolist(), "k": faces[:, 2].astype(int).tolist(),
    }


@lru_cache(maxsize=2)
def _atlas_meshes(atlas_dir: str) -> dict:
    atlas = Path(atlas_dir)
    structures_path = atlas / "structures.json"

    def payload(acronym: str, cell_um: float) -> dict | None:
        return _structure_mesh(atlas_dir, acronym, cell_um)

    brain = payload("root", 190.0)
    regions = {}
    alm = _alm_mesh(str(atlas / "annotation.tiff"), str(structures_path))
    if alm:
        regions["ALM"] = alm
    for target, acronym in TARGET_STRUCTURES.items():
        mesh = payload(acronym, 110.0)
        if mesh:
            regions[target] = {**mesh, "color": TARGET_COLORS[target]}
    return {
        "available": brain is not None,
        "brain": brain,
        "regions": regions,
        "bregma": {"ap": float(BREGMA_APDVML[0]), "dv": float(BREGMA_APDVML[1]), "ml": float(BREGMA_APDVML[2])},
        # Flat skull: lambda is level with bregma, BREGMA_LAMBDA_UM behind it.
        "lambda": {"ap": float(BREGMA_APDVML[0] + BREGMA_LAMBDA_UM), "dv": float(BREGMA_APDVML[1]), "ml": float(BREGMA_APDVML[2])},
        "shape": [528, 320, 456], "resolution_um": 25,
        "space": "flat_skull", "pitch_deg": FLAT_SKULL_PITCH_DEG,
    }


def _voxel_surface(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Boundary faces of a voxel mask: vertices in voxel-corner units, triangles."""
    padded = np.pad(mask.astype(bool), 1)
    corners, triangles = [], []
    quad = {
        0: np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 0, 1]]),
        1: np.array([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]),
        2: np.array([[0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]),
    }
    for axis in range(3):
        upper = [slice(None)] * 3
        lower = [slice(None)] * 3
        upper[axis], lower[axis] = slice(1, None), slice(None, -1)
        cells = np.argwhere(padded[tuple(upper)] != padded[tuple(lower)])
        if not len(cells):
            continue
        base = sum(len(item) for item in corners)
        points = (cells[:, None, :] + quad[axis][None, :, :]).reshape(-1, 3)
        index = base + np.arange(len(cells))[:, None] * 4
        triangles.append(np.concatenate([index + np.array([0, 1, 2]), index + np.array([0, 2, 3])]))
        corners.append(points)
    if not corners:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64)
    vertices = np.concatenate(corners) - 1.0  # undo the padding
    faces = np.concatenate(triangles)
    unique, inverse = np.unique(vertices, axis=0, return_inverse=True)
    return unique, inverse.reshape(-1)[faces]


@lru_cache(maxsize=2)
def _alm_mesh(annotation_path: str, structures_path: str) -> dict | None:
    """ALM volume (MOs voxels inside the ALM disc, both hemispheres) as a decimated surface."""
    if not Path(annotation_path).is_file() or not Path(structures_path).is_file():
        return None
    with open(structures_path, encoding="utf-8") as handle:
        mos_ids = np.array([int(item["id"]) for item in json.load(handle) if MOS_ID in (item.get("structure_id_path") or [])])
    resolution = 25.0
    # CCF AP increases towards posterior: bregma AP +a µm is CCF AP 5400 - a.
    first = max(0, int((BREGMA_APDVML[0] - ALM_CENTER_UM[0] - ALM_RADIUS_UM) // resolution) - 1)
    last = int((BREGMA_APDVML[0] - ALM_CENTER_UM[0] + ALM_RADIUS_UM) // resolution) + 2
    slices = []
    with Image.open(annotation_path) as image:
        last = min(last, image.n_frames)
        for index in range(first, last):
            image.seek(index)
            slices.append(np.isin(np.asarray(image), mos_ids))
    if not slices:
        return None
    mos = np.stack(slices)  # (AP, DV, ML)
    ap_bregma = BREGMA_APDVML[0] - (np.arange(first, last) + 0.5) * resolution
    ml_bregma = (np.arange(mos.shape[2]) + 0.5) * resolution - BREGMA_APDVML[2]
    disc = np.hypot(ap_bregma[:, None] - ALM_CENTER_UM[0], np.abs(ml_bregma)[None, :] - ALM_CENTER_UM[1]) <= ALM_RADIUS_UM
    mask = mos & disc[:, None, :]
    if not mask.any():
        return None
    vertices, faces = _voxel_surface(mask)
    vertices = vertices * resolution + np.array([first * resolution, 0.0, 0.0])
    vertices, faces = _decimate(vertices, faces, 110.0)
    vertices = to_flat_skull(vertices)
    return {
        "acronym": "ALM", "name": "Anterior lateral motor cortex (MOs, AP +2.5 / ML ±1.5 mm, r 1 mm)",
        "color": TARGET_COLORS["ALM"],
        "ap": np.round(vertices[:, 0]).astype(int).tolist(),
        "dv": np.round(vertices[:, 1]).astype(int).tolist(),
        "ml": np.round(vertices[:, 2]).astype(int).tolist(),
        "i": faces[:, 0].astype(int).tolist(), "j": faces[:, 1].astype(int).tolist(), "k": faces[:, 2].astype(int).tolist(),
    }


ATLAS_IMAGE_SCALE = 4


def _smooth_upsample(labels: np.ndarray, scale: int = ATLAS_IMAGE_SCALE, sigma: float = 0.7) -> np.ndarray:
    """Labels at ``scale`` times the atlas resolution with smooth region borders: each region's mask is
    blurred, upsampled linearly, and every fine pixel takes the region with the highest value."""
    from scipy.ndimage import find_objects, gaussian_filter, zoom
    unique, inverse = np.unique(labels, return_inverse=True)
    index = inverse.reshape(labels.shape) + 1
    shape = (labels.shape[0] * scale, labels.shape[1] * scale)
    best = np.full(shape, -1.0, dtype=np.float32)
    out = np.zeros(shape, dtype=labels.dtype)
    pad = 3
    for k, box in enumerate(find_objects(index), start=1):
        if box is None:
            continue
        y0, y1 = max(0, box[0].start - pad), min(labels.shape[0], box[0].stop + pad)
        x0, x1 = max(0, box[1].start - pad), min(labels.shape[1], box[1].stop + pad)
        mask = gaussian_filter((index[y0:y1, x0:x1] == k).astype(np.float32), sigma)
        fine = zoom(mask, scale, order=1, grid_mode=True, mode="nearest")
        target = best[y0 * scale:y1 * scale, x0 * scale:x1 * scale]
        better = fine > target
        target[better] = fine[better]
        out[y0 * scale:y1 * scale, x0 * scale:x1 * scale][better] = unique[k - 1]
    return out


def _label_rgba(labels: np.ndarray, structures_path: str, scale: int = ATLAS_IMAGE_SCALE) -> np.ndarray:
    """Light Allen colors with thin grey region borders and a darker brain outline, transparent outside;
    drawn at ``scale`` times the atlas resolution so it stays sharp when zoomed."""
    colors = {}
    if Path(structures_path).is_file():
        with open(structures_path, encoding="utf-8") as handle:
            colors = {int(item["id"]): item.get("rgb_triplet", [200, 200, 200]) for item in json.load(handle)}
    if scale > 1:
        labels = _smooth_upsample(labels, scale)
    unique, inverse = np.unique(labels, return_inverse=True)
    palette = np.array([colors.get(int(value), [190, 196, 204]) for value in unique], dtype=float)
    rgb = palette[inverse.reshape(labels.shape)]
    rgb = rgb * 0.72 + 255.0 * 0.28
    inside = labels > 0
    edges = inside & ((labels != np.roll(labels, 1, axis=0)) | (labels != np.roll(labels, 1, axis=1)))
    rgb[edges] = rgb[edges] * 0.62 + np.array([70.0, 82.0, 96.0]) * 0.38
    outline = inside != np.roll(inside, 1, axis=0)
    outline |= inside != np.roll(inside, 1, axis=1)
    rgba = np.zeros((*labels.shape, 4), dtype=np.uint8)
    rgba[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(inside, 255, 0)
    rgba[outline, :3] = [96, 110, 126]
    rgba[outline, 3] = 255
    return rgba


@lru_cache(maxsize=1)
def _dorsal_png(annotation_path: str, structures_path: str) -> bytes | None:
    """Flat-skull top view: rows = AP (index * 25 µm, anterior up), columns = ML; the most dorsal region."""
    path = Path(annotation_path)
    if not path.is_file():
        return None
    resolution = 25.0
    with Image.open(path) as image:
        n_frames = image.n_frames
        image.seek(0)
        n_rows, n_cols = np.asarray(image).shape
        labels = np.zeros((n_frames, n_cols), dtype=np.int64)
        best_dv = np.full((n_frames, n_cols), np.inf)
        for frame in range(n_frames):
            image.seek(frame)
            section = np.asarray(image)
            inside = section > 0
            columns = np.flatnonzero(inside.any(axis=0))
            if not len(columns):
                continue
            top = inside[:, columns].argmax(axis=0)  # first (most dorsal) brain voxel of each column
            native = np.column_stack([np.full(len(columns), frame * resolution), top * resolution, columns * resolution])
            flat = to_flat_skull(native)
            ap_index = np.round(flat[:, 0] / resolution).astype(int)
            ok = (ap_index >= 0) & (ap_index < n_frames)
            for column, row, dv, label in zip(columns[ok], ap_index[ok], flat[ok, 1], section[top[ok], columns[ok]]):
                if dv < best_dv[row, column]:
                    best_dv[row, column], labels[row, column] = dv, label
    # The 5° turn leaves some AP rows without a sample: fill a pixel from its AP neighbours.
    for _ in range(2):
        empty = labels == 0
        before, after = np.roll(labels, 1, axis=0), np.roll(labels, -1, axis=0)
        fill = empty & (before > 0) & (after > 0)
        labels[fill] = before[fill]
    # Cortical layers -> their area (MOs1 -> MOs), so the map shows area borders, not layer stripes.
    if Path(structures_path).is_file():
        with open(structures_path, encoding="utf-8") as handle:
            records = json.load(handle)
        layer = re.compile(r"(\d[ab]?|2/3)$")
        parent = {int(item["id"]): int(item["structure_id_path"][-2]) for item in records
                  if layer.search(str(item["acronym"])) and len(item.get("structure_id_path") or []) > 1}
        unique, inverse = np.unique(labels, return_inverse=True)
        labels = np.array([parent.get(int(value), int(value)) for value in unique], dtype=np.int64)[inverse].reshape(labels.shape)
    buffer = BytesIO()
    Image.fromarray(_label_rgba(labels, structures_path), "RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@lru_cache(maxsize=96)
def _coronal_png(annotation_path: str, structures_path: str, index: int) -> bytes | None:
    path = Path(annotation_path)
    if not path.is_file():
        return None
    resolution = 25.0
    with Image.open(path) as image:
        if not 0 <= index < image.n_frames:
            return None
        n_frames = image.n_frames
        image.seek(0)
        n_rows, n_cols = np.asarray(image).shape
        # Flat-skull coronal plane at AP = index * 25 µm: the pitch is around the ML axis, so each
        # pixel row (one DV) maps to a single native frame and row, shared by the whole row.
        flat = np.column_stack([np.full(n_rows, index * resolution), np.arange(n_rows) * resolution, np.zeros(n_rows)])
        native = np.round(from_flat_skull(flat)[:, :2] / resolution).astype(int)
        labels = np.zeros((n_rows, n_cols), dtype=np.int64)
        valid = (native[:, 0] >= 0) & (native[:, 0] < n_frames) & (native[:, 1] >= 0) & (native[:, 1] < n_rows)
        for frame in np.unique(native[valid, 0]):
            image.seek(int(frame))
            source = np.asarray(image)
            rows = np.flatnonzero(valid & (native[:, 0] == frame))
            labels[rows] = source[native[rows, 1]]
    rgba = _label_rgba(labels, structures_path)
    buffer = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


MANUAL_SHIFT_STEP_UM = 50
MANUAL_SHIFT_MAX_UM = 3000


def track_direction(points: np.ndarray) -> np.ndarray | None:
    """Unit direction (IBL x=ML, y=AP, z=DV) of the straight line fitted to ``points``, pointing up (towards the surface)."""
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)] if points.ndim == 2 else np.empty((0, 3))
    if len(points) < 2:
        return None
    _, _, vt = np.linalg.svd(points - points.mean(axis=0))
    direction = vt[0]
    return direction if direction[2] >= 0 else -direction


def allen_regions_at(xyz: np.ndarray, annotation_path: Path, atlas: AllenAtlas) -> tuple[np.ndarray, list[str]]:
    """Allen annotation id and acronym at IBL (x=ML, y=AP, z=DV) µm positions; ``void`` outside the brain."""
    xyz = np.asarray(xyz, float).reshape(-1, 3)
    # Annotation frames are coronal sections along AP.
    ccf = np.column_stack([BREGMA_APDVML[0] - xyz[:, 1], BREGMA_APDVML[1] - xyz[:, 2], BREGMA_APDVML[2] + xyz[:, 0]])
    voxel = np.round(ccf / 25.0).astype(int)
    ids = np.zeros(len(voxel), dtype=np.int64)
    with Image.open(annotation_path) as image:
        for frame in np.unique(voxel[:, 0]):
            if not 0 <= frame < image.n_frames:
                continue
            image.seek(int(frame))
            labels = np.asarray(image)
            rows = np.flatnonzero(voxel[:, 0] == frame)
            dv, ml = voxel[rows, 1], voxel[rows, 2]
            ok = (dv >= 0) & (dv < labels.shape[0]) & (ml >= 0) & (ml < labels.shape[1])
            ids[rows[ok]] = labels[dv[ok], ml[ok]]
    by_id = atlas.structures["by_id"]
    acronyms = ["void" if not value else str(by_id.get(int(value), {}).get("acronym", "root")) for value in ids]
    return ids, acronyms


def track_context(shank: pd.DataFrame, direction: np.ndarray, annotation_path: Path, atlas: AllenAtlas,
                  reach_um: float = MANUAL_SHIFT_MAX_UM, step_um: float = 20.0) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Regions along the straight track beyond both ends of the probe, up to ``reach_um`` away.

    Same geometry as ``shift_manual_locations``: positions continue from the tip and from the top
    site along ``direction`` (towards the surface). Returns axial µm (< 0 below the tip, > top above),
    acronyms and (AP, ML) positions.
    """
    axial = shank["axial"].to_numpy(float)
    xyz = shank[["ml", "ap", "dv"]].to_numpy(float)
    steps = np.arange(step_um, reach_um + step_um / 2, step_um)
    below = xyz[0] - steps[:, None] * direction
    above = xyz[-1] + steps[:, None] * direction
    positions = np.vstack([below[::-1], above])
    depths = np.concatenate([axial[0] - steps[::-1], axial[-1] + steps])
    _, acronyms = allen_regions_at(positions, annotation_path, atlas)
    return depths, acronyms, positions[:, [1, 0]]


def shift_manual_locations(locations: dict, shift_um: float, annotation_path: Path, atlas: AllenAtlas,
                           picks: np.ndarray | None = None) -> dict:
    """Manual channel locations moved by ``shift_um`` along the probe track (> 0: towards the surface).

    Like the offset of the IBL alignment GUI, every channel is translated by the same distance along
    the track, whose direction is fitted to the histology picks (``picks``, IBL µm) or, without them,
    to the channels. Each channel's Allen region is then read again from the 25 µm annotation.
    """
    channels = _channel_table(locations)
    if len(channels) < 2:
        raise ValueError("The manual alignment has too few channels to be shifted")
    current = channels[["ml", "ap", "dv"]].to_numpy(float)
    direction = track_direction(picks) if picks is not None else None
    if direction is None:
        direction = track_direction(current)
    if direction is None:
        raise ValueError("Cannot find the direction of the probe track")
    moved = current + float(shift_um) * direction
    ids, acronyms = allen_regions_at(moved, annotation_path, atlas)

    shifted = {key: value for key, value in locations.items() if not str(key).startswith("channel_")}
    for order, channel in enumerate(channels["channel"].astype(int)):
        source = dict(locations.get(f"channel_{channel}", {}))
        source.update({"x": round(float(moved[order, 0]), 2), "y": round(float(moved[order, 1]), 2), "z": round(float(moved[order, 2]), 2),
                       "brain_region": acronyms[order], "brain_region_id": int(ids[order])})
        shifted[f"channel_{channel}"] = source
    return shifted


# -- one recording -------------------------------------------------------------------


def _channel_table(locations: dict) -> pd.DataFrame:
    rows = []
    for name, location in locations.items():
        suffix = str(name).rsplit("_", 1)[-1]
        if not str(name).startswith("channel_") or not suffix.isdigit() or not isinstance(location, dict):
            continue
        xyz = [location.get(axis) for axis in ("x", "y", "z")]
        if any(value is None for value in xyz):
            continue
        rows.append({
            "channel": int(suffix), "axial": float(location.get("axial", np.nan)),
            "ml": float(xyz[0]), "ap": float(xyz[1]), "dv": float(xyz[2]),
            "region": str(location.get("brain_region") or "void"),
        })
    return pd.DataFrame(rows, columns=["channel", "axial", "ml", "ap", "dv", "region"])


def alignment_delta_um(initial: dict, used: dict) -> float | None:
    """Median move of the channels along the track from the initial manual alignment to the one in use.

    Every channel present in both tables is compared, so this does not depend on the tip alone
    nor on how far up the histology track was annotated. > 0: towards the surface (same sign as
    the manual shift). A pure shift gives exactly the shift; the auto-alignment, which also
    stretches the track, gives its median displacement.
    """
    first, second = _channel_table(initial), _channel_table(used)
    both = first.merge(second, on="channel", suffixes=("_a", "_b"))
    if len(both) < 2:
        return None
    start = both[["ml_a", "ap_a", "dv_a"]].to_numpy(float)
    moved = both[["ml_b", "ap_b", "dv_b"]].to_numpy(float) - start
    direction = track_direction(start)
    if direction is None:
        return None
    return float(np.median(moved @ direction))


def _ccf(frame: pd.DataFrame) -> np.ndarray:
    """IBL bregma-relative (x=ML, y=AP, z=DV, µm) -> Allen CCF (AP, DV, ML) µm."""
    return np.column_stack([
        BREGMA_APDVML[0] - frame["ap"].to_numpy(float),
        BREGMA_APDVML[1] - frame["dv"].to_numpy(float),
        BREGMA_APDVML[2] + frame["ml"].to_numpy(float),
    ])


def _shank(channels: pd.DataFrame) -> pd.DataFrame:
    """One row per electrode depth (two columns of sites averaged), tip first."""
    if channels.empty:
        return channels
    grouped = channels.groupby("axial", as_index=False).agg(
        ml=("ml", "mean"), ap=("ap", "mean"), dv=("dv", "mean"),
        region=("region", lambda values: values.mode().iat[0]),
    )
    return grouped.sort_values("axial").reset_index(drop=True)


def _segments(axial: np.ndarray, regions: list[str], atlas: AllenAtlas, positions: np.ndarray | None = None) -> list[dict]:
    """``positions``: optional (N, 2) bregma-relative (AP, ML) µm per site, needed to tell ALM."""
    if not len(axial):
        return []
    spacing = float(np.median(np.diff(axial))) if len(axial) > 1 else 20.0
    spacing = spacing if np.isfinite(spacing) and spacing > 0 else 20.0
    segments = []
    start = 0
    for index in range(1, len(axial) + 1):
        if index == len(axial) or regions[index] != regions[start]:
            acronym = regions[start]
            middle = (start + index - 1) // 2
            position = positions[middle] if positions is not None and len(positions) == len(axial) else (None, None)
            segments.append({
                "acronym": acronym, "name": atlas.name(acronym), "color": atlas.color(acronym),
                "target": target_of(acronym, position[0], position[1]),
                "from_um": round(float(axial[start]) - spacing / 2, 1),
                "to_um": round(float(axial[index - 1]) + spacing / 2, 1),
            })
            start = index
    return segments


def _geometry(points_ccf: np.ndarray, annotation: Image.Image | None, frame_cache: dict) -> dict | None:
    if len(points_ccf) < 2 or not np.isfinite(points_ccf).all():
        return None
    fitted, rmse = ephys.fit_straight_probe(points_ccf)
    if annotation is not None:
        try:
            clipped, entry = ephys.clip_line_to_brain(fitted, annotation, frame_cache)
        except (OSError, ValueError, IndexError):
            clipped, entry = fitted, fitted[np.argmin(fitted[:, 1])]
    else:
        clipped, entry = fitted, fitted[np.argmin(fitted[:, 1])]
    tip = fitted[int(np.argmax(fitted[:, 1]))]
    # Entry is found in native CCF (brain surface of the annotation); what is reported is flat-skull.
    entry, tip = to_flat_skull(entry), to_flat_skull(tip)
    direction = tip - entry
    length = float(np.linalg.norm(direction))
    unit = direction / length if length > 0 else np.array([0.0, 1.0, 0.0])
    # Flat-skull angle from vertical, and azimuth in the horizontal plane measured from the bregma -> lambda axis
    # (0° = towards lambda, i.e. posterior; +90° = towards the left; -90° = towards the right; ±180° = anterior).
    theta = float(np.degrees(np.arccos(np.clip(unit[1], -1, 1))))
    phi = float(np.degrees(np.arctan2(-unit[2], unit[0])))  # -180..180

    def bregma(point):
        return {
            "ap": round(float(BREGMA_APDVML[0] - point[0]) / 1000, 3),
            "ml": round(float(point[2] - BREGMA_APDVML[2]) / 1000, 3),
            "dv": round(float(BREGMA_APDVML[1] - point[1]) / 1000, 3),
        }

    return {
        "entry_ccf": np.round(entry, 1).tolist(), "tip_ccf": np.round(tip, 1).tolist(),
        "entry": bregma(entry), "tip": bregma(tip),
        "depth_mm": round(length / 1000, 3), "theta_deg": round(theta, 1), "phi_deg": round(phi, 1),
        "fit_rmse_um": round(float(rmse), 1),
    }


def _units(session_dir: Path, probe: str, shank: pd.DataFrame, channels: pd.DataFrame, duration_s: float | None) -> dict:
    labels_path = result_path(session_dir, "bombcell", probe, "bombcell_labels.csv")
    alf = result_path(session_dir, "alf", probe)
    empty = {"available": False, "total": None, "good": None, "mua": None, "noise": None, "non_soma": None,
             "targets": {name: None for name in TARGET_REGIONS}, "other": None, "regions": [], "good_units": [], "medians": {}}
    if not labels_path.is_file():
        return empty
    labels = pd.read_csv(labels_path, index_col=0)
    if "bombcell_label" not in labels.columns:
        return empty
    labels.index = labels.index.astype(int)
    units = pd.DataFrame({"label": labels["bombcell_label"].astype(str)})
    peak_path = casefold_path(alf, "clusters.channels.npy")
    if peak_path.is_file():
        peaks = np.load(peak_path)
        units["channel"] = units.index.map(lambda unit: int(peaks[unit]) if 0 <= unit < len(peaks) else -1)
    else:
        units["channel"] = -1
    by_channel = channels.set_index("channel") if not channels.empty else pd.DataFrame(columns=["axial", "region"])
    units["region"] = units["channel"].map(by_channel["region"]) if not by_channel.empty else None
    units["axial"] = units["channel"].map(by_channel["axial"]) if not by_channel.empty else np.nan
    units["ap"] = units["channel"].map(by_channel["ap"]) if not by_channel.empty else np.nan
    units["ml"] = units["channel"].map(by_channel["ml"]) if not by_channel.empty else np.nan
    units["region"] = units["region"].fillna("unassigned").astype(str)
    metrics_path = casefold_path(alf, "clusters.metrics.csv")
    if metrics_path.is_file():
        metrics = pd.read_csv(metrics_path)
        if "cluster_id" in metrics.columns:
            keep = [column for column in ["cluster_id", "num_spikes", "amplitude_median", "snr", "presence_ratio", "drift_ptp"] if column in metrics.columns]
            metrics = metrics[keep].drop_duplicates("cluster_id").set_index("cluster_id")
            units = units.join(metrics, how="left")
    if "num_spikes" in units and duration_s:
        units["firing_rate"] = pd.to_numeric(units["num_spikes"], errors="coerce") / duration_s
    label = units["label"].str.lower()
    good = units[label == "good"]
    good_targets = [target_of(region, ap, ml) for region, ap, ml in zip(good["region"], good["ap"], good["ml"])]
    targets = {name: int(sum(target == name for target in good_targets)) for name in TARGET_REGIONS}
    region_counts = (
        units.assign(is_good=label == "good")
        .groupby("region").agg(total=("label", "size"), good=("is_good", "sum"), depth=("axial", "median"))
        .sort_values("depth", na_position="last")
    )
    medians = {}
    for column in ["firing_rate", "amplitude_median", "snr", "presence_ratio", "drift_ptp"]:
        if column in good:
            medians[column] = _finite(pd.to_numeric(good[column], errors="coerce").median(), 2)
    good_units = []
    for unit, item in good.iterrows():
        if not np.isfinite(item.get("axial", np.nan)):
            continue
        good_units.append([
            int(unit), round(float(item["axial"]), 1),
            _finite(item.get("firing_rate"), 2), _finite(item.get("amplitude_median"), 1), item["region"],
        ])
    return {
        "available": True,
        "total": int(len(units)), "good": int(len(good)),
        "mua": int((label == "mua").sum()), "noise": int((label == "noise").sum()),
        "non_soma": int(label.str.contains("non").sum()),
        "targets": targets, "other": int(len(good) - sum(targets.values())),
        "regions": [
            {"acronym": region, "good": int(row.good), "total": int(row.total), "target": target_of(region)}
            for region, row in region_counts.iterrows()
        ],
        "good_units": good_units, "medians": medians,
    }


def _duration_s(session_dir: Path, probe: str) -> float | None:
    rec = casefold_path(session_dir, "rec", probe)
    if rec.is_dir():
        for meta in sorted(rec.glob("*.ap.meta")):
            try:
                match = re.search(r"^fileTimeSecs=([0-9.eE+-]+)", meta.read_text(encoding="utf-8", errors="ignore"), re.M)
            except OSError:
                match = None
            if match:
                return float(match.group(1))
    stamps = result_path(session_dir, "alf", probe, "_iblqc_ephysTimeRmsAP.timestamps.npy")
    if stamps.is_file():
        try:
            values = np.load(stamps)
            return float(np.nanmax(values)) if values.size else None
        except (OSError, ValueError):
            return None
    return None


def _motion(session_dir: Path, probe: str) -> dict:
    folder = result_path(session_dir, "motion", probe, "motion")
    displacement_path = folder / "displacement_seg0.npy"
    if not displacement_path.is_file():
        return {"available": False}
    displacement = np.asarray(np.load(displacement_path), dtype=float)
    if displacement.ndim == 1:
        displacement = displacement[:, None]
    times_path = folder / "temporal_bins_s_seg0.npy"
    depths_path = folder / "spatial_bins_um.npy"
    times = np.load(times_path).astype(float) if times_path.is_file() else np.arange(len(displacement), dtype=float)
    depths = np.load(depths_path).astype(float) if depths_path.is_file() else np.arange(displacement.shape[1], dtype=float)
    ranges = np.nanpercentile(displacement, 99, axis=0) - np.nanpercentile(displacement, 1, axis=0)
    bins = min(240, len(times))
    edges = np.linspace(0, len(times), bins + 1).astype(int)
    trace_times = [round(float(times[start:stop].mean()) / 60, 2) for start, stop in zip(edges[:-1], edges[1:]) if stop > start]
    traces = [
        [round(float(np.nanmean(displacement[start:stop, column])), 1) for start, stop in zip(edges[:-1], edges[1:]) if stop > start]
        for column in range(displacement.shape[1])
    ]
    return {
        "available": True,
        "drift_um": _finite(np.nanmedian(ranges), 1), "drift_max_um": _finite(np.nanmax(ranges), 1),
        "time_min": trace_times, "depths_um": np.round(depths, 0).tolist(), "traces": traces,
    }


def _sync(session_dir: Path, probe: str) -> dict:
    values = _json(result_path(session_dir, "shift", probe, "alignment_affine.json"))
    if not values:
        return {"available": False}
    return {
        "available": True, "qc_pass": bool(values.get("qc_pass", False)),
        "drift_ppm": _finite(values.get("drift_ppm"), 2),
        "offset_s": _finite(values.get("b"), 3),
        "residual_ms": _finite(1000 * float(values.get("residual_median_abs_s", np.nan)), 3),
        "residual_p95_ms": _finite(1000 * float(values.get("residual_p95_abs_s", np.nan)), 3),
        "match_fraction": _finite(values.get("match_fraction"), 3),
        "matched_events": values.get("n_matched_events"),
        "behavior_version": values.get("behavior_version"),
        "qc_reasons": values.get("qc_reasons") or [],
    }


def _auto_alignment(session_dir: Path, probe: str, atlas: AllenAtlas) -> dict:
    folder = casefold_path(session_dir, "auto_alignment", probe)
    proposal = _json(folder / "alignment_proposal.json")
    if not proposal:
        return {"available": False}
    proposed = _shank(_channel_table(_json(folder / "channel_locations.proposed.json")))
    shank_ccf = to_flat_skull(_ccf(proposed)[::4]) if not proposed.empty else np.empty((0, 3))
    return {
        "available": True, "status": proposal.get("status"),
        "review_required": bool(proposal.get("review_required", False)),
        "method": proposal.get("method"),
        "offset_um": _finite(proposal.get("descriptive_delta_offset_um"), 1),
        "scale": _finite(proposal.get("descriptive_affine_scale"), 4),
        "p_good": _finite(proposal.get("mean_p_good"), 3),
        "valid_fraction": _finite(proposal.get("valid_fraction"), 3),
        "models": proposal.get("models") or {},
        "has_figure": (folder / "alignment_comparison.png").is_file(),
        "segments": _segments(proposed["axial"].to_numpy(float), proposed["region"].tolist(), atlas, proposed[["ap", "ml"]].to_numpy(float)) if not proposed.empty else [],
        "shank_ccf": np.round(shank_ccf, 0).astype(int).tolist(),
        "shank_regions": (proposed_regions := [str(region) for region in proposed["region"].tolist()[::4]] if not proposed.empty else []),
        "shank_colors": [atlas.color(region) for region in proposed_regions],
    }


def _histology(session_dir: Path, probe: str, source: str) -> dict:
    history = _json(casefold_path(session_dir, "alf", probe, "prev_alignments.json"))
    aligned_at = sorted(history)[-1] if history else None
    return {
        "source": source, "aligned": source == "IBL adjusted", "aligned_at": aligned_at, "alignments": len(history),
        "has_xyz_picks": casefold_path(session_dir, "alf", probe, "xyz_picks.json").is_file(),
        "has_channel_locations": casefold_path(session_dir, "alf", probe, "channel_locations.json").is_file(),
    }


def _signature(row) -> tuple:
    session_dir = Path(row.session_dir)
    watched = [
        Path(row.path),
        result_path(session_dir, "bombcell", row.probe, "bombcell_labels.csv"),
        result_path(session_dir, "alf", row.probe, "clusters.metrics.csv"),
        casefold_path(session_dir, "alf", row.probe, "prev_alignments.json"),
        casefold_path(session_dir, "alf", row.probe, "xyz_picks.json"),
        casefold_path(session_dir, "alf", row.probe, "channel_locations.json"),
        result_path(session_dir, "shift", row.probe, "alignment_affine.json"),
        casefold_path(session_dir, "auto_alignment", row.probe, "alignment_proposal.json"),
        alignment_choice_path(session_dir, row.probe),
        result_path(session_dir, "motion", row.probe, "motion", "displacement_seg0.npy"),
    ]
    stamps = []
    for path in watched:
        try:
            stat = path.stat()
            stamps.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append((str(path), None, None))
    return tuple(stamps)


def _alignment_delta(session_dir: Path, probe: str, row) -> float | None:
    """Δ of the alignment in use (manual, shifted manual or auto) vs the initial manual one."""
    if row.source != "IBL adjusted":
        return None
    initial_path = casefold_path(session_dir, "alf", probe, "channel_locations.json")
    used_path = Path(row.path)
    if not initial_path.is_file():
        return None
    if used_path.resolve() == initial_path.resolve():
        return 0.0
    return alignment_delta_um(_json(initial_path), _json(used_path))


def summarize_recording(row, atlas: AllenAtlas, annotation: Image.Image | None, frame_cache: dict) -> dict:
    session_dir = Path(row.session_dir)
    probe = str(row.probe)
    if row.source == "IBL adjusted":
        channels = _channel_table(_json(Path(row.path)))
        shank = _shank(channels)
        points = _ccf(shank) if not shank.empty else np.empty((0, 3))
        axial = shank["axial"].to_numpy(float) if not shank.empty else np.empty(0)
        regions = shank["region"].tolist() if not shank.empty else []
        positions = shank[["ap", "ml"]].to_numpy(float) if not shank.empty else None
    else:
        channels = pd.DataFrame(columns=["channel", "axial", "ml", "ap", "dv", "region"])
        points = np.asarray(np.load(row.path), dtype=float)
        regions_path = Path(row.path).with_suffix(".csv")
        table = pd.read_csv(regions_path) if regions_path.is_file() else pd.DataFrame()
        distance_column = next((column for column in table.columns if column.startswith("Distance")), None)
        if distance_column and "Region acronym" in table and len(table) == len(points):
            distance = table[distance_column].to_numpy(float)
            axial = distance.max() - distance  # µm from the deepest point, like the IBL axial coordinate
            regions = table["Region acronym"].fillna("void").astype(str).tolist()
            order = np.argsort(axial)
            points, axial, regions = points[order], axial[order], [regions[index] for index in order]
        else:
            axial, regions = np.empty(0), []
        shank = pd.DataFrame({"axial": axial, "region": regions})
        positions = np.column_stack([BREGMA_APDVML[0] - points[:, 0], points[:, 2] - BREGMA_APDVML[2]]) if len(points) == len(axial) and len(points) else None
    duration = _duration_s(session_dir, probe)
    units = _units(session_dir, probe, shank, channels, duration)
    step = max(1, len(points) // 96)
    region_codes = regions[::step]
    return {
        "id": f"{row.mouse}|{row.date}|{probe}",
        "mouse": str(row.mouse), "date": str(row.date), "probe": probe,
        "duration_min": round(duration / 60, 1) if duration else None,
        "histology": _histology(session_dir, probe, str(row.source)),
        # reprocessed (ephys/), original, outdated (unfiltered-analyzer bug) or missing.
        "results": results_status(session_dir, probe),
        "sorted_at": results_sorted_at(session_dir, probe),
        "units": units,
        "motion": _motion(session_dir, probe),
        "sync": _sync(session_dir, probe),
        "auto_alignment": _auto_alignment(session_dir, probe, atlas),
        # Which alignment the regions, units and track above come from, and who chose it.
        "alignment": {"used": getattr(row, "alignment", None) if getattr(row, "alignment", None) in ALIGNMENT_CHOICES else "manual",
                      **read_alignment_choice(session_dir, probe),
                      "delta_um": _finite(_alignment_delta(session_dir, probe, row), 0)},
        "geometry": _geometry(points, annotation, frame_cache),
        "segments": _segments(np.asarray(axial, float), list(regions), atlas, positions),
        "shank_ccf": np.round(to_flat_skull(points[::step]), 0).astype(int).tolist() if len(points) else [],
        "shank_regions": region_codes,
        "shank_colors": [atlas.color(region) for region in region_codes],
    }


def _per_depth(axial: np.ndarray, values: pd.DataFrame) -> pd.DataFrame:
    """Average the two sites of each depth row."""
    frame = values.copy()
    frame["axial"] = axial
    return frame.groupby("axial", as_index=False).mean(numeric_only=True).sort_values("axial")


def _cosmos_color(name: str, atlas: AllenAtlas) -> str:
    """Cosmos colour, with outside-the-brain dark and "root" (fibre tracts, ventricles) light grey."""
    return {"void": "#2b3646", "root": "#d5dbe3"}.get(name) or atlas.color(name)


def _cosmos_segments(axial: np.ndarray, labels: list[str], atlas: AllenAtlas) -> list[dict]:
    segments = _segments(np.asarray(axial, float), list(labels), atlas)
    return [{"acronym": item["acronym"], "color": _cosmos_color(item["acronym"], atlas),
             "from_um": item["from_um"], "to_um": item["to_um"]} for item in segments]


def auto_alignment_profile(session_dir: Path, probe: str, atlas: AllenAtlas) -> dict | None:
    """Current alignment, auto-alignment and the two region decoders along the probe, per depth.

    The decoders (XGBoost, ProbeTransformer) read the electrophysiology only. For each placement
    (current / auto) the atlas region of every channel is scored by the decoders' probability of
    that Cosmos region; ``delta`` is the mean log-probability per channel of the auto placement
    minus the current one (> 0: the decoder prefers the auto-alignment).
    """
    folder = casefold_path(session_dir, "auto_alignment", probe)
    proposal = _json(folder / "alignment_proposal.json")
    if not proposal:
        return None
    features_path = folder / "channel_features.pqt"
    features = pd.read_parquet(features_path, columns=["axial_um"]).reset_index() if features_path.is_file() else pd.DataFrame()
    proposed = _channel_table(_json(folder / "channel_locations.proposed.json"))
    proposed_raw = _json(folder / "channel_locations.proposed.json")
    manual_path = casefold_path(session_dir, "alf", probe, "channel_locations.json")
    if manual_shift_of(read_alignment_choice(session_dir, probe)) and manual_shifted_path(session_dir, probe).is_file():
        manual_path = manual_shifted_path(session_dir, probe)
    current = _channel_table(_json(manual_path))
    initial_path = casefold_path(session_dir, "alf", probe, "channel_locations.json")
    initial = current if initial_path == manual_path else _channel_table(_json(initial_path))
    picks = _json(casefold_path(session_dir, "alf", probe, "xyz_picks.json")).get("xyz_picks")

    def context(table: pd.DataFrame) -> dict | None:
        """Regions beyond both probe ends, so a shift preview shows what comes into view."""
        if len(table) < 2 or not atlas.annotation_path.is_file():
            return None
        direction = track_direction(np.asarray(picks, float)) if picks else None
        if direction is None:
            direction = track_direction(table[["ml", "ap", "dv"]].to_numpy(float))
        if direction is None:
            return None
        depths, acronyms, positions = track_context(_shank(table), direction, atlas.annotation_path, atlas)
        segments = []
        for side in (depths < 0, depths >= 0):
            if side.any():
                segments += _segments(depths[side], [acronyms[i] for i in np.flatnonzero(side)], atlas, positions[side])
        cosmos = []
        for side in (depths < 0, depths >= 0):
            if side.any():
                cosmos += _cosmos_segments(depths[side], [atlas.cosmos(acronyms[i]) for i in np.flatnonzero(side)], atlas)
        return {"segments": segments, "cosmos": cosmos}

    def placement(table: pd.DataFrame) -> dict:
        if table.empty:
            return {"segments": [], "cosmos": []}
        shank = _shank(table)
        positions = shank[["ap", "ml"]].to_numpy(float)
        axial = shank["axial"].to_numpy(float)
        return {
            "segments": _segments(axial, shank["region"].tolist(), atlas, positions),
            "cosmos": _cosmos_segments(axial, [atlas.cosmos(region) for region in shank["region"]], atlas),
        }

    p_good = []
    if proposed_raw:
        rows = [(float(item.get("axial", np.nan)), item.get("alignment_p_good")) for key, item in proposed_raw.items()
                if str(key).startswith("channel_") and isinstance(item, dict)]
        frame = pd.DataFrame(rows, columns=["axial", "p"]).dropna()
        frame["p"] = pd.to_numeric(frame["p"], errors="coerce")
        p_good = [[round(float(a), 1), round(float(v), 3)] for a, v in frame.groupby("axial")["p"].mean().items() if np.isfinite(v)]

    decoders = {}
    for key, name, label in (("xgb", "channel_predictions.pqt", "XGBoost"), ("tf", "channel_predictions.transformer.pqt", "ProbeTransformer")):
        path = folder / name
        if not path.is_file() or features.empty:
            continue
        prediction = pd.read_parquet(path).reset_index()
        prediction = prediction.merge(features[["channel", "axial_um"]], on="channel", how="left")
        columns = [column for column in prediction.columns if column.startswith("p_")]
        probabilities = prediction[columns].astype(float).copy()
        if "p_void_fluid" in probabilities:
            probabilities["p_void"] = probabilities.get("p_void", 0) + probabilities.pop("p_void_fluid")
        classes = [column[2:] for column in probabilities.columns]
        depth = _per_depth(prediction["axial_um"].to_numpy(float), probabilities)
        values = depth[probabilities.columns].to_numpy(float)
        best = values.argmax(axis=1)
        labels = [classes[index] for index in best]

        def score(table: pd.DataFrame) -> float | None:
            if table.empty:
                return None
            merged = prediction[["channel"]].join(probabilities).merge(table[["channel", "region"]], on="channel", how="inner")
            if merged.empty:
                return None
            cosmos = merged["region"].map(atlas.cosmos)
            p = np.array([merged.at[index, f"p_{name}"] if f"p_{name}" in merged else 0.0 for index, name in zip(merged.index, cosmos)], float)
            return float(np.mean(np.log(np.maximum(p, 1e-4))))

        current_score, auto_score = score(current), score(proposed)
        delta = None if current_score is None or auto_score is None else round(auto_score - current_score, 3)
        decoders[key] = {
            "label": label,
            "segments": _cosmos_segments(depth["axial"].to_numpy(float), labels, atlas),
            "confidence": [[round(float(a), 1), round(float(v), 3)] for a, v in zip(depth["axial"], values.max(axis=1))],
            # Every class, for the stacked "all classes" plot: one probability row per depth.
            "classes": [{"acronym": name, "color": _cosmos_color(name, atlas)} for name in classes],
            "stack": [[round(float(a), 1), [round(float(v), 3) for v in row]] for a, row in zip(depth["axial"], values)],
            "delta": delta,
            "prefers": None if delta is None else "auto" if delta >= DECODER_MARGIN else "current" if delta <= -DECODER_MARGIN else "tie",
        }

    votes = [item["prefers"] for item in decoders.values()]
    if len(votes) == 2 and votes[0] == votes[1] and votes[0] in ("auto", "current"):
        verdict = "confirmed" if votes[0] == "auto" else "rejected"
    elif votes and all(vote == "tie" for vote in votes):
        verdict = "similar"
    else:
        verdict = "uncertain" if votes else None
    return {
        "available": True,
        "offset_um": _finite(proposal.get("descriptive_delta_offset_um"), 1),
        "p_good": _finite(proposal.get("mean_p_good"), 3),
        "review_required": bool(proposal.get("review_required", False)),
        # Histology alignment as traced (no shift), the manual one with its saved shift, and the auto proposal.
        "histology": placement(initial),
        "current": {**placement(current), "context": context(current)},
        "auto": placement(proposed),
        "rms": _rms_column(session_dir, probe),
        "p_good_profile": p_good,
        "decoders": decoders,
        "verdict": verdict,
        "margin": DECODER_MARGIN,
    }


def _rms_column(session_dir: Path, probe: str) -> dict | None:
    """Saved AP-band RMS (IBL QC) as a depth × time image for the alignment plot, one row per probe row
    (channels at the same depth averaged), surface at the top. None when the probe has no saved RMS."""
    folder = result_path(session_dir, "alf", probe)
    files = [folder / f"_iblqc_ephysTimeRmsAP.{suffix}.npy" for suffix in ("rms", "timestamps")]
    if not all(path.is_file() for path in files):
        return None
    try:
        values = np.asarray(np.load(files[0]), dtype=np.float64)  # time × channel
        times = np.asarray(np.load(files[1]), dtype=np.float64)
        coords_path = folder / "channels.localCoordinates.npy"
        depth = np.load(coords_path)[:, 1].astype(float) if coords_path.is_file() else np.arange(values.shape[1]) * 10.0
    except (OSError, ValueError):
        return None
    n = min(values.shape[1], len(depth))
    values, depth = values[:, :n], depth[:n]
    if np.nanmax(values) < 1e-2:  # stored in volts
        values = values * 1e6
    rows = np.unique(depth)[::-1]
    by_row = np.stack([np.nanmean(values[:, depth == row], axis=1) for row in rows])  # depth × time
    edges = np.linspace(0, by_row.shape[1], min(120, by_row.shape[1]) + 1).astype(int)
    binned = np.stack([np.sqrt(np.nanmean(by_row[:, a:b] ** 2, axis=1)) for a, b in zip(edges[:-1], edges[1:]) if b > a], axis=1)
    low, high = np.nanpercentile(binned, [2, 98])
    scaled = np.clip((binned - low) / max(high - low, 1e-9), 0, 1)
    from matplotlib import colormaps
    rgba = (colormaps["inferno"](np.nan_to_num(scaled)) * 255).astype(np.uint8)
    buffer = BytesIO()
    Image.fromarray(rgba, "RGBA").save(buffer, format="PNG")
    step = float(np.median(np.diff(rows[::-1]))) if len(rows) > 1 else 20.0
    profile = np.sqrt(np.nanmean(by_row ** 2, axis=1))
    return {
        "image": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
        "from_um": round(float(rows[-1] - step / 2), 1), "to_um": round(float(rows[0] + step / 2), 1),
        "minutes": round(float(times[-1] - times[0]) / 60, 1) if len(times) > 1 else None,
        "vmin": round(float(low), 1), "vmax": round(float(high), 1),
        "profile": [[round(float(d), 1), round(float(v), 2)] for d, v in zip(rows, profile) if np.isfinite(v)],
    }


def _write_json_atomic(target: Path, payload: dict) -> None:
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, target)


class RecordingsService:
    def __init__(self, ephys_root: Path, atlas_dir: Path, index_loader):
        self.ephys_root = Path(ephys_root)
        self.atlas = AllenAtlas(atlas_dir)
        self.index_loader = index_loader
        self._memo: dict[str, tuple[tuple, dict]] = {}
        self._lock = threading.Lock()

    def catalog(self) -> dict:
        frame = self.index_loader()
        rows = []
        errors = []
        annotation = Image.open(self.atlas.annotation_path) if self.atlas.annotation_path.is_file() else None
        frame_cache: dict = {}
        try:
            for row in frame.sort_values(["date", "mouse", "probe"], ascending=[False, True, True]).itertuples(index=False):
                key = f"{row.mouse}|{row.date}|{row.probe}"
                try:
                    signature = _signature(row)
                    with self._lock:
                        cached = self._memo.get(key)
                    if cached and cached[0] == signature:
                        rows.append(cached[1])
                        continue
                    summary = summarize_recording(row, self.atlas, annotation, frame_cache)
                    with self._lock:
                        self._memo[key] = (signature, summary)
                    rows.append(summary)
                except Exception as error:  # noqa: BLE001 - one broken folder must not hide the others
                    errors.append({"id": key, "error": f"{type(error).__name__}: {error}"})
        finally:
            if annotation is not None:
                annotation.close()
        return {"items": rows, "errors": errors, "targets": list(TARGET_REGIONS)}

    def _session_dir(self, mouse: str, date: str, probe: str) -> Path | None:
        frame = self.index_loader()
        rows = frame[(frame["mouse"].astype(str) == mouse) & (frame["date"] == date) & (frame["probe"] == probe)]
        return None if rows.empty else Path(rows.iloc[0]["session_dir"])

    def auto_alignment_profile(self, mouse: str, date: str, probe: str) -> dict | None:
        """Along-probe comparison for the auto-alignment card (see ``auto_alignment_profile``)."""
        session_dir = self._session_dir(mouse, date, probe)
        return None if session_dir is None else auto_alignment_profile(session_dir, probe, self.atlas)

    def summarize_one(self, index_row) -> dict:
        """Summary of one probe (memoised like ``catalog``), after a change to that probe only."""
        key = f"{index_row.mouse}|{index_row.date}|{index_row.probe}"
        annotation = Image.open(self.atlas.annotation_path) if self.atlas.annotation_path.is_file() else None
        try:
            summary = summarize_recording(index_row, self.atlas, annotation, {})
        finally:
            if annotation is not None:
                annotation.close()
        with self._lock:
            self._memo[key] = (_signature(index_row), summary)
        return summary

    def set_alignment_choice(self, mouse: str, date: str, probe: str, choice: str, user: str, manual_shift_um: int | None = None) -> None:
        """Save which alignment the probe uses (and the shift of the manual one), next to the proposal on the NAS.

        A non-zero ``manual_shift_um`` also writes the shifted manual channel table
        (``channel_locations.manual_shifted.json``); ``None`` keeps the saved shift.
        """
        if choice not in ALIGNMENT_CHOICES:
            raise ValueError(f"Unknown alignment: {choice}")
        session_dir = self._session_dir(mouse, date, probe)
        if session_dir is None:
            raise LookupError("Recording not found")
        if choice == "auto" and not proposed_locations_path(session_dir, probe).is_file():
            raise LookupError("No auto-alignment proposal for this probe")
        saved = read_alignment_choice(session_dir, probe)
        shift = manual_shift_of(saved) if manual_shift_um is None else int(manual_shift_um)
        if shift % MANUAL_SHIFT_STEP_UM or abs(shift) > MANUAL_SHIFT_MAX_UM:
            raise ValueError(f"The manual shift must be a multiple of {MANUAL_SHIFT_STEP_UM} µm within ±{MANUAL_SHIFT_MAX_UM} µm")
        folder = casefold_path(session_dir, "auto_alignment", probe)
        if not folder.is_dir():
            if not shift and choice == "manual" and not saved:
                raise LookupError("No auto-alignment folder for this probe")
            folder.mkdir(parents=True, exist_ok=True)
        shifted_path = manual_shifted_path(session_dir, probe)
        if shift:
            manual = _json(casefold_path(session_dir, "alf", probe, "channel_locations.json"))
            if not manual:
                raise LookupError("No manual alignment (alf/channel_locations.json) to shift")
            if not self.atlas.annotation_path.is_file():
                raise LookupError("The Allen annotation volume is not installed on the server")
            picks = _json(casefold_path(session_dir, "alf", probe, "xyz_picks.json")).get("xyz_picks")
            _write_json_atomic(shifted_path, shift_manual_locations(manual, shift, self.atlas.annotation_path, self.atlas,
                                                                    np.asarray(picks, float) if picks else None))
        elif shifted_path.is_file():
            shifted_path.unlink()
        payload = {"choice": choice, "manual_shift_um": shift,
                   "decided_at": datetime.now().isoformat(timespec="seconds"), "decided_by": user,
                   # The confidence is kept: it is rated separately (set_alignment_confidence).
                   **{key: saved[key] for key in CONFIDENCE_KEYS if key in saved}}
        _write_json_atomic(alignment_choice_path(session_dir, probe), payload)

    def set_alignment_confidence(self, mouse: str, date: str, probe: str, confidence: str | None, note: str | None, user: str) -> None:
        """Save how coherent the Alignment tab is for a probe (high / medium / low, with an optional note), in the
        same file as the manual / auto choice and the shift. ``None`` clears it; the choice is left untouched."""
        if confidence is not None and confidence not in ALIGNMENT_CONFIDENCES:
            raise ValueError(f"Unknown confidence: {confidence}")
        session_dir = self._session_dir(mouse, date, probe)
        if session_dir is None:
            raise LookupError("Recording not found")
        payload = {key: value for key, value in read_alignment_choice(session_dir, probe).items() if key not in CONFIDENCE_KEYS}
        if confidence is not None:
            payload.update({"confidence": confidence, "confidence_note": (note or "").strip()[:500],
                            "confidence_at": datetime.now().isoformat(timespec="seconds"), "confidence_by": user})
        path = alignment_choice_path(session_dir, probe)
        if payload:
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(path, payload)
        elif path.is_file():
            path.unlink()

    def auto_alignment_figure(self, mouse: str, date: str, probe: str) -> Path | None:
        frame = self.index_loader()
        rows = frame[(frame["mouse"].astype(str) == mouse) & (frame["date"] == date) & (frame["probe"] == probe)]
        if rows.empty:
            return None
        path = casefold_path(Path(rows.iloc[0]["session_dir"]), "auto_alignment", probe, "alignment_comparison.png")
        return path if path.is_file() else None
