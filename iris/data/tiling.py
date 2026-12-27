"""Cut a slide into a grid of tiles, keeping only tiles that contain tissue.

We do NOT save tile images to disk (that would be hundreds of GB). We save the
tile *coordinates* only, and read pixels on the fly when extracting features.
"""
from concurrent.futures import FIRST_EXCEPTION, wait
from pathlib import Path
import threading

import numpy as np
import openslide
from PIL import Image

from iris.config import TileConfig
from iris.data.tissue import tissue_mask


def open_slide(path: Path):
    """An OpenSlide slide, or for OME-TIFF files (e.g. PBGG), an OmeTiffSlide that behaves like one."""
    if str(path).lower().endswith((".ome.tif", ".ome.tiff")):
        return OmeTiffSlide(path)
    return openslide.OpenSlide(str(path))


class OmeTiffSlide:
    """The part of OpenSlide's interface that Iris uses, for pyramidal OME-TIFF files.

    OpenSlide cannot open OME-TIFF (PBGG, Tolkach et al. 2023, is stored this way), so this reads
    it with tifffile + zarr: only the tiles a region needs are decoded. Provides level_dimensions,
    level_downsamples, properties (microns per pixel) and read_region; areas outside the image
    are white, like empty glass.
    """

    def __init__(self, path):
        import re
        import tifffile
        import zarr
        self._tif = tifffile.TiffFile(str(path))
        series = self._tif.series[0]
        assert series.axes == "YXS" and series.dtype == np.uint8, f"unexpected image layout {series.axes} {series.dtype}"
        # Threads share this one file. The lock covers moving to a place in the file and reading there, not
        # the decoding (a lock around all of read_region would make 4 threads as slow as 1).
        group = zarr.open(series.aszarr(lock=threading.RLock()), mode="r")
        self._levels = [group[str(i)] for i in range(len(series.levels))]
        self.level_dimensions = tuple((a.shape[1], a.shape[0]) for a in self._levels)
        W0 = self.level_dimensions[0][0]
        self.level_downsamples = tuple(W0 / w for w, _ in self.level_dimensions)
        self.level_count = len(self._levels)
        ome = self._tif.ome_metadata or ""
        mpp = re.findall(r'PhysicalSizeX="([^"]+)"', ome)
        unit = re.findall(r'PhysicalSizeXUnit="([^"]+)"', ome)
        assert not unit or unit[0] in ("µm", "um", "\u00b5m"), f"unexpected unit {unit[0]}"
        self.properties = {openslide.PROPERTY_NAME_MPP_X: mpp[0]} if mpp else {}

    def read_region(self, location, level, size) -> Image.Image:
        """Like OpenSlide: location in level-0 pixels, size in pixels of `level`."""
        a = self._levels[level]
        d = self.level_downsamples[level]
        x, y = int(location[0] / d), int(location[1] / d)
        w, h = size
        out = np.full((h, w, 3), 255, np.uint8)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, a.shape[1]), min(y + h, a.shape[0])
        if x1 > x0 and y1 > y0:
            out[y0 - y: y1 - y, x0 - x: x1 - x] = a[y0:y1, x0:x1]
        return Image.fromarray(out)

    def close(self):
        self._tif.close()


def thumbnail(slide: openslide.OpenSlide, level: int) -> np.ndarray:
    """Read a whole pyramid level as RGB. Only do this for the small levels!"""
    w, h = slide.level_dimensions[level]
    return np.asarray(slide.read_region((0, 0), level, (w, h)).convert("RGB"))


def tile_coords(slide: openslide.OpenSlide, cfg: TileConfig) -> np.ndarray:
    """Return an (N, 2) int array of tile top-left corners in LEVEL-0 pixels.

    Level-0 coordinates are what openslide.read_region() expects, whatever
    level you read from, so we always store them that way.
    """
    if cfg.level >= slide.level_count:
        raise ValueError(f"slide has {slide.level_count} level(s), can't tile at level {cfg.level}")
    mask_level = cfg.mask_level if cfg.mask_level >= 0 else slide.level_count - 1
    mask = tissue_mask(thumbnail(slide, mask_level))

    down_tile = slide.level_downsamples[cfg.level]      # tile level -> level 0
    down_mask = slide.level_downsamples[mask_level]     # mask level -> level 0
    tile_l0 = cfg.tile_size * down_tile                  # tile side in level-0 px
    tile_in_mask = tile_l0 / down_mask                   # tile side in mask px

    W0, H0 = slide.level_dimensions[0]
    coords = []
    for y in np.arange(0, H0 - tile_l0 + 1, tile_l0):
        for x in np.arange(0, W0 - tile_l0 + 1, tile_l0):
            my, mx = int(y / down_mask), int(x / down_mask)
            s = max(1, int(round(tile_in_mask)))
            patch = mask[my : my + s, mx : mx + s]
            if patch.size and patch.mean() >= cfg.min_tissue:
                coords.append((int(x), int(y)))
    return np.array(coords, dtype=np.int64).reshape(-1, 2)


def read_batch(pool, load, coords) -> list:
    """[load(xy) for xy in coords] on a thread pool; returns or fails only once EVERY read has ended.

    pool.map gives up at the first tile that fails, while other threads may still be reading. Closing
    the slide at that moment frees memory they are using, which can crash Python. Waiting first makes
    it safe to close the slide right after this call, also after an error or Ctrl-C.
    """
    futures = []
    try:
        for xy in coords:
            futures.append(pool.submit(load, xy))
        wait(futures, return_when=FIRST_EXCEPTION)
    finally:
        for f in futures:
            f.cancel()                       # does nothing to reads that ended; drops those not started
        wait(futures)
    return [f.result() for f in futures]     # raises the first tile's error, if any


def read_tile(slide: openslide.OpenSlide, xy, cfg: TileConfig) -> np.ndarray:
    x, y = int(xy[0]), int(xy[1])
    img = slide.read_region((x, y), cfg.level, (cfg.tile_size, cfg.tile_size))
    return np.array(img.convert("RGB"))  # writable copy (avoids a torch warning)


# ---------------------------------------------------------------------------------------------
# Tiling by MICRONS, for slides from other datasets (scripts/13_external_features.py).
#
# The PANDA 20x tiles are 256 px at level 0, which is 0.486 um/px (Radboud) or 0.503 um/px
# (Karolinska): about 128 x 128 um of tissue. A slide scanned at 40x (0.25 um/px) needs a
# 512 px square for the same tissue. So for other slides we work in microns: read the square
# that covers TILE_UM of tissue at the sharpest level that is not finer than needed, then shrink
# it to 256 px. Iris then sees the same amount of tissue at the same zoom as in training.
# ---------------------------------------------------------------------------------------------
TARGET_MPP = 0.5            # um per pixel of the tiles Iris sees (PANDA 20x: 0.486 to 0.503)
MASK_MPP = 8.0              # um per pixel of the tissue mask (PANDA: lowest level, about 8)


def slide_mpp(slide: openslide.OpenSlide) -> float:
    """Microns per pixel at level 0, from the slide file. Stops if the file does not say."""
    try:
        return float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
    except (KeyError, ValueError):
        raise ValueError("slide has no microns-per-pixel information: cannot match PANDA's zoom")


class MicronTiler:
    """Tile coordinates and tile reading for one slide, by microns instead of pyramid level."""

    def __init__(self, slide: openslide.OpenSlide, tile_size: int = 256, target_mpp: float = TARGET_MPP,
                 min_tissue: float = 0.25):
        self.slide, self.tile_size, self.min_tissue = slide, tile_size, min_tissue
        self.mpp0 = slide_mpp(slide)
        self.tile_l0 = tile_size * target_mpp / self.mpp0           # tile side in level-0 pixels
        # sharpest level whose pixels are not bigger than target_mpp (never enlarge a tile)
        ok = [lv for lv, d in enumerate(slide.level_downsamples) if self.mpp0 * d <= target_mpp * 1.01]
        self.level = max(ok)
        self.read_px = int(round(self.tile_l0 / slide.level_downsamples[self.level]))

    def coords(self) -> np.ndarray:
        """(N, 2) level-0 corners of the tiles with at least min_tissue tissue (same grid idea as tile_coords)."""
        s = self.slide
        mpps = [self.mpp0 * d for d in s.level_downsamples]
        mask_level = int(np.argmin([abs(np.log(m / MASK_MPP)) for m in mpps]))
        mask = tissue_mask(thumbnail(s, mask_level))
        down_mask = s.level_downsamples[mask_level]
        side = max(1, int(round(self.tile_l0 / down_mask)))
        W0, H0 = s.level_dimensions[0]
        out = []
        for y in np.arange(0, H0 - self.tile_l0 + 1, self.tile_l0):
            for x in np.arange(0, W0 - self.tile_l0 + 1, self.tile_l0):
                my, mx = int(y / down_mask), int(x / down_mask)
                patch = mask[my: my + side, mx: mx + side]
                if patch.size and patch.mean() >= self.min_tissue:
                    out.append((int(round(x)), int(round(y))))
        return np.array(out, dtype=np.int64).reshape(-1, 2)

    def read(self, xy) -> np.ndarray:
        """One RGB tile (tile_size x tile_size) covering tile_l0 level-0 pixels from corner xy."""
        img = self.slide.read_region((int(xy[0]), int(xy[1])), self.level, (self.read_px, self.read_px)).convert("RGB")
        if self.read_px != self.tile_size:
            img = img.resize((self.tile_size, self.tile_size), Image.Resampling.BOX)
        return np.array(img)


def interior_tiles(coords: np.ndarray, step: float) -> np.ndarray:
    """True for tiles whose 8 neighbouring grid positions all hold tiles too (not on a tissue edge).

    coords: level-0 top-left corners of the tiles; step: tile size in level-0 pixels (the grid
    spacing). Used to leave out core edges and small fragments (experiments.md, 2026-11-29).
    """
    g = np.rint((coords - coords.min(0)) / step).astype(int)   # grid position of each tile
    assert len({tuple(p) for p in g}) == len(g), "two tiles on the same grid position"
    grid = np.zeros(g.max(0) + 3, bool)
    grid[g[:, 0] + 1, g[:, 1] + 1] = True
    full = np.ones(len(g), bool)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            full &= grid[g[:, 0] + 1 + dx, g[:, 1] + 1 + dy]
    return full


def core_tiles(coords: np.ndarray, step: float, min_group: int = 20) -> np.ndarray:
    """True for tiles in groups of at least `min_group` touching tiles (whole cores, edges included).

    Groups are 8-neighbour connected tiles on the tile grid; smaller groups are fragments
    (experiments.md, 2026-11-29: a gentler alternative to interior_tiles).
    """
    from scipy import ndimage
    g = np.rint((coords - coords.min(0)) / step).astype(int)
    grid = np.zeros(g.max(0) + 1, bool)
    grid[g[:, 0], g[:, 1]] = True
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3)))
    tile_label = labels[g[:, 0], g[:, 1]]
    return np.bincount(tile_label)[tile_label] >= min_group


MIN_GROUP = 20      # frozen 2026-11-29 (experiments.md): do not change without a new decision rule


def tiles_to_grade(coords: np.ndarray, step: float) -> np.ndarray:
    """Iris's tile rule, adopted and frozen on 2026-11-29: which tiles a slide is graded from.

    Tiles in groups of fewer than MIN_GROUP touching tiles (small tissue fragments, about 0.3 mm²
    at 20x) are left out; whole cores keep all their tiles. A slide left with fewer than MIN_GROUP
    tiles keeps all of them. On PANDA this changes nothing measurable; on PAR it removed most of
    the over-grading. step: tile size in level-0 pixels.
    """
    keep = core_tiles(coords, step, MIN_GROUP)
    return keep if keep.sum() >= MIN_GROUP else np.ones(len(coords), bool)
