"""Resample original histology using the saved sample-to-atlas deformation fields."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates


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


