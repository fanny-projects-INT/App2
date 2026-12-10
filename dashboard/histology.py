"""Resample original histology using the saved sample-to-atlas deformation fields."""
from functools import lru_cache
from pathlib import Path

import numpy as np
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


@lru_cache(maxsize=8)
def _native_layout(fiji_folder, signature):
    """Brain bounding box (in native pixels) and per-channel display limits, from 24 slices read at 1/8."""
    del signature
    folder = Path(fiji_folder)
    channels = [c for c in range(2) if (folder / f"brain_C{c}.tif").exists()]
    stride, stacks = 8, {}
    for channel in channels:
        with tifffile.TiffFile(folder / f"brain_C{channel}.tif") as source:
            count, height, width = source.series[0].shape
            picks = np.unique(np.linspace(count * .05, count * .95, 24).astype(int))
            stacks[channel] = np.stack([source.pages[int(i)].asarray()[::stride, ::stride] for i in picks]).astype(np.float32)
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
    limits = {channel: tuple(float(v) for v in np.percentile(stack[inside], (2, 99.6))) for channel, stack in stacks.items()}
    return {"count": int(count), "box": box, "limits": limits, "channels": channels}


def native_layout(fiji_folder):
    folder = Path(fiji_folder)
    signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(folder.glob("brain_C*.tif")))
    return _native_layout(str(folder), signature)


def native_histology_view(fiji_folder, index, mode="0", max_size=1100):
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
        with tifffile.TiffFile(Path(fiji_folder) / f"brain_C{channel}.tif") as source:
            frame = source.pages[int(index)].asarray()[y0:y1, x0:x1].astype(np.float32)
        low, high = layout["limits"][channel]
        frame = np.clip((frame - low) / max(high - low, 1.0), 0, 1) ** 0.85
        from PIL import Image
        planes[channel] = np.asarray(Image.fromarray((frame * 255).astype(np.uint8)).resize(size, Image.Resampling.LANCZOS))
    if mode != "merge":
        plane = planes[wanted[0]]
        return np.dstack([plane, plane, plane])
    green = planes.get(0, np.zeros(size[::-1], np.uint8))
    magenta = planes.get(1, np.zeros(size[::-1], np.uint8))
    return np.dstack([magenta, green, magenta])

