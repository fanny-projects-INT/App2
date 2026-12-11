"""Resample original histology using the saved sample-to-atlas deformation fields."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import logging
import numpy as np
log = logging.getLogger(__name__)
import tifffile
from scipy.ndimage import gaussian_filter, label, map_coordinates


@lru_cache(maxsize=2)
def _deformation(folder, signatures):
    fields = [tifffile.memmap(Path(folder) / f"deformation_field_{i}.tiff") for i in range(3)]
    shape = np.array(fields[0].shape)
    grid = np.stack(np.meshgrid(*[np.linspace(0, s - 1, 12) for s in shape], indexing="ij")).reshape(3, -1)
    mapped = np.stack([map_coordinates(f, grid, order=1, prefilter=False) for f in fields])
    affine = np.linalg.lstsq(np.column_stack([grid.T, np.ones(grid.shape[1])]), mapped.T, rcond=None)[0]
    return fields, shape, affine, np.linalg.inv(affine[:3].T)


def inverse_coordinates(folder, index, height=80, width=114):
    folder = Path(folder)
    signatures = tuple((p.stat().st_mtime_ns, p.stat().st_size)
                       for p in (folder / f"deformation_field_{i}.tiff" for i in range(3)))
    fields, shape, affine, inverse_affine = _deformation(str(folder), signatures)
    with tifffile.TiffFile(folder / "downsampled_standard.tiff") as standard:
        atlas_shape = standard.series[0].shape
    if not 0 <= index < atlas_shape[0]:
        raise IndexError("Coronal slice out of bounds")
    yy, xx = np.meshgrid(np.linspace(0, atlas_shape[1] - 1, height),
                         np.linspace(0, atlas_shape[2] - 1, width), indexing="ij")
    target = np.stack([np.full_like(yy, index), yy, xx]).reshape(3, -1) * .025
    coordinates = inverse_affine @ (target - affine[3, :, None])
    for _ in range(24):
        mapped = np.stack([map_coordinates(f, coordinates, order=1, mode="nearest", prefilter=False) for f in fields])
        delta = inverse_affine @ (target - mapped)
        coordinates += np.clip(delta, -15, 15) * .8
        if np.max(np.abs(delta)) < 1e-4:
            break
    mapped = np.stack([map_coordinates(f, coordinates, order=1, mode="nearest", prefilter=False) for f in fields])
    error = np.linalg.norm(mapped - target, axis=0)
    valid = (error < .025) & np.all((coordinates >= 0) & (coordinates <= shape[:, None] - 1), axis=0)
    return coordinates.reshape(3, height, width), valid.reshape(height, width), error


@lru_cache(maxsize=4)
def _sample_volume(path, signature):
    return tifffile.memmap(path)


def native_histology_info(folder):
    folder = Path(folder)
    paths = [folder.parent / 'fiji' / f'brain_C{i}.tif' for i in range(2)]
    available = tuple(path.exists() for path in paths)
    path = next(path for path in paths if path.exists())
    with tifffile.TiffFile(path) as source:
        shape = source.series[0].shape
    return shape, available


def native_histology_slice(folder, index, channel, height=1140, width=1140):
    path = Path(folder).parent / 'fiji' / f'brain_C{channel}.tif'
    with tifffile.TiffFile(path) as source:
        shape = source.series[0].shape
        if not 0 <= index < shape[0]:
            raise IndexError(index)
        frame = source.pages[index].asarray() if len(source.pages) == shape[0] else tifffile.memmap(path)[index]
        yy, xx = np.meshgrid(np.linspace(0, shape[1]-1, height), np.linspace(0, shape[2]-1, width), indexing='ij')
        return map_coordinates(frame.astype(np.float32), [yy, xx], order=1, prefilter=False)


def _otsu(values: np.ndarray) -> float:
    """Otsu threshold of a 1-D sample (no scikit-image on the server)."""
    counts, edges = np.histogram(values, bins=256)
    centres = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(counts)
    mean = np.cumsum(counts * centres)
    total, grand = weight[-1], mean[-1]
    between = (grand * weight / total - mean) ** 2 / np.maximum(weight * (total - weight), 1) * total
    return float(centres[np.argmax(between)])


def _read_crop(path, index, box, step=1):
    """Rows y0:y1:step, columns x0:x1:step of slice ``index``. For an uncompressed stack only the block of
    rows y0:y1 is read, in one request (a few MB instead of the whole slice)."""
    y0, y1, x0, x1 = box
    with tifffile.TiffFile(path) as source:
        page = source.pages[int(index)]
        if page.compression == 1 and page.is_contiguous and page.dtype is not None:
            width, dtype = page.shape[1], page.dtype.newbyteorder(source.byteorder)
            handle = source.filehandle
            handle.seek(page.dataoffsets[0] + y0 * width * dtype.itemsize)
            block = np.frombuffer(handle.read((y1 - y0) * width * dtype.itemsize), dtype=dtype).reshape(y1 - y0, width)
            return block[::step, x0:x1:step]
        return page.asarray()[y0:y1:step, x0:x1:step]


@lru_cache(maxsize=8)
def _native_layout(fiji_folder, signature):
    """Brain bounding box (in native pixels) and per-channel display limits, from 16 slices read at 1/8."""
    del signature
    folder = Path(fiji_folder)
    channels = [c for c in range(2) if (folder / f"brain_C{c}.tif").exists()]
    stride, stacks = 8, {}
    for channel in channels:
        path = folder / f"brain_C{channel}.tif"
        with tifffile.TiffFile(path) as source:
            count, height, width = source.series[0].shape
        picks = np.unique(np.linspace(count * .05, count * .95, 16).astype(int))
        stacks[channel] = np.stack([_read_crop(path, i, (0, height, 0, width), stride) for i in picks]).astype(np.float32)
    # Each channel scaled by its own bright level, so a dim channel still counts in the brain mask.
    summed = sum(stack / max(float(np.percentile(stack, 99.5)), 1.0) for stack in stacks.values())
    smooth = gaussian_filter(summed, (0, 2, 2))
    threshold = _otsu(smooth.ravel())
    projection = smooth.max(axis=0) > threshold
    labels, found = label(projection)
    if found:
        sizes = np.bincount(labels.ravel())[1:]
        projection = labels == (int(np.argmax(sizes)) + 1)  # the brain, not the holder or specks
    rows, cols = np.flatnonzero(projection.any(axis=1)), np.flatnonzero(projection.any(axis=0))
    if not len(rows):
        y0, y1, x0, x1 = 0, height, 0, width
    else:
        y0, y1, x0, x1 = rows[0] * stride, (rows[-1] + 1) * stride, cols[0] * stride, (cols[-1] + 1) * stride
    margin = int(.04 * max(y1 - y0, x1 - x0))
    box = (max(0, y0 - margin), min(height, y1 + margin), max(0, x0 - margin), min(width, x1 + margin))
    inside = smooth > threshold  # tissue pixels of every sampled slice
    return {"count": int(count), "box": box, "limits": auto_limits({c: stack[inside] for c, stack in stacks.items()}), "channels": channels}


PROBE_CHANNEL = 1  # DiI: the brightest-tailed channel in every mouse but VF074, where both channels have bright spots


def auto_limits(tissue):
    """Display limits per channel from its tissue pixels.

    The anatomy channel spans its tissue (2nd-99.6th percentile). The probe channel (DiI, C1) starts at its
    tissue median and ends at its 99.9th percentile, so the brain is dark and the track stands out."""
    stats = {c: np.percentile(v, (2, 50, 95, 99.6, 99.9)) for c, v in tissue.items() if v.size}
    tails = {c: (p[4] - p[1]) / max(p[2] - p[1], 1.0) for c, p in stats.items()}
    log.info("histology tails %s", {c: round(float(t), 2) for c, t in tails.items()})
    probe = PROBE_CHANNEL if PROBE_CHANNEL in stats and len(stats) > 1 else None
    sparse = probe is not None
    limits = {}
    for c, p in stats.items():
        low, high = (p[1], p[4]) if sparse and c == probe else (p[0], p[3])
        limits[c] = (float(low), float(max(high, low + 1)))
    return limits


LAYOUT_CACHE = Path(__file__).resolve().parents[1] / ".cache" / "histology"


def native_layout(fiji_folder):
    """Layout of a mouse's stack, computed once (~15 s over the network) and kept on the local disk."""
    folder = Path(fiji_folder)
    signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.glob("brain_C*.tif")))
    key = hashlib.sha1(repr((str(folder), signature)).encode()).hexdigest()[:16]
    saved = LAYOUT_CACHE / f"{folder.parent.name}_{key}_v5.json"  # v5: auto contrast per channel
    try:
        value = json.loads(saved.read_text(encoding="utf-8"))
        return {**value, "box": tuple(value["box"]), "limits": {int(k): tuple(v) for k, v in value["limits"].items()}}
    except (OSError, ValueError, KeyError):
        pass
    value = _native_layout(str(folder), signature)
    try:
        LAYOUT_CACHE.mkdir(parents=True, exist_ok=True)
        plain = {"count": value["count"], "channels": value["channels"], "box": [int(v) for v in value["box"]],
                 "limits": {str(k): [float(a), float(b)] for k, (a, b) in value["limits"].items()}}
        saved.write_text(json.dumps(plain), encoding="utf-8")
    except OSError:
        pass
    return value


def native_histology_view(fiji_folder, index, mode="0", max_size=1100, preview=False):
    """One native slice cropped to the brain, with fixed per-channel contrast (the same for every slice).

    ``mode``: "0" or "1" for one channel in grey, "merge" for channel 0 in green and channel 1 in magenta.
    Returns an RGB uint8 array.
    """
    layout = native_layout(fiji_folder)
    if not 0 <= index < layout["count"]:
        raise IndexError(index)
    y0, y1, x0, x1 = layout["box"]
    scale = min(1.0, max_size / max(y1 - y0, x1 - x0))
    size = (max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale)))
    wanted = layout["channels"] if mode == "merge" else [int(mode)]
    planes = {}
    for channel in wanted:
        if channel not in layout["channels"]:
            raise IndexError(channel)
        # A preview skips rows and columns while reading (a few hundred KB), the full view reads the crop.
        step = max(1, int(max(y1 - y0, x1 - x0) // max_size)) if preview else 1
        frame = _read_crop(Path(fiji_folder) / f"brain_C{channel}.tif", index, (y0, y1, x0, x1), step).astype(np.float32)
        low, high = layout["limits"][channel]
        frame = np.clip((frame - low) / max(high - low, 1.0), 0, 1) ** 0.85
        from PIL import Image
        resample = Image.Resampling.BILINEAR if preview else Image.Resampling.LANCZOS
        planes[channel] = np.asarray(Image.fromarray((frame * 255).astype(np.uint8)).resize(size, resample))
    if mode != "merge":
        plane = planes[wanted[0]]
        return np.dstack([plane, plane, plane])
    green = planes.get(0, np.zeros(size[::-1], np.uint8))
    magenta = planes.get(1, np.zeros(size[::-1], np.uint8))
    return np.dstack([magenta, green, magenta])

