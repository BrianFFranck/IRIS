"""Tests for Iris's frozen tile rule (iris/data/tiling.py, tiles_to_grade; adopted 2026-11-29).

Fake tile grids only: no slides, no models. Run: pytest tests/test_frozen_rule.py

The rule: tiles in groups of fewer than 20 touching tiles (8 neighbours, diagonals count) are
small fragments and are left out; a slide left with fewer than 20 tiles keeps all of them.
If one of these tests fails, the grades in experiments.md can no longer be reproduced.
"""
import numpy as np

from iris.data.tiling import MIN_GROUP, TARGET_MPP, tiles_to_grade

STEP = 256                          # PANDA 20x: tiles 256 px apart at level 0


def block(col, row, w, h, step=STEP):
    """Level-0 corners of a w x h block of tiles whose top-left tile sits at grid position (col, row)."""
    return [((col + i) * step, (row + j) * step) for j in range(h) for i in range(w)]


def coords(*groups):
    return np.array([xy for g in groups for xy in g], dtype=np.int64)


def test_rule_is_still_the_frozen_one():
    assert MIN_GROUP == 20


def test_fragment_of_19_left_out_and_group_of_20_kept():
    core = block(0, 0, 10, 10)               # 100 tiles: a whole core
    frag19 = block(20, 0, 19, 1)             # a line of 19 tiles, far from the core
    group20 = block(0, 20, 20, 1)            # a line of 20 tiles
    keep = tiles_to_grade(coords(core, frag19, group20), STEP)
    assert keep[:100].all(), "the core must keep all its tiles"
    assert not keep[100:119].any(), "a group of 19 tiles is a fragment: left out"
    assert keep[119:].all(), "a group of exactly 20 tiles is kept"


def test_diagonal_tiles_count_as_touching():
    core = block(0, 0, 10, 10)
    diagonal = [((30 + k) * STEP, k * STEP) for k in range(20)]    # 20 tiles touching only at corners
    keep = tiles_to_grade(coords(core, diagonal), STEP)
    assert keep.all(), "20 tiles joined at their corners are one group of 20, not 20 groups of 1"


def test_a_gap_of_one_tile_splits_a_group():
    left, right = block(0, 0, 10, 1), block(11, 0, 10, 1)          # 10 + 10 tiles, one empty position between
    core = block(0, 10, 10, 10)
    keep = tiles_to_grade(coords(left, right, core), STEP)
    assert not keep[:20].any(), "two groups of 10 are two fragments, even side by side"
    assert keep[20:].all()


def test_slide_with_only_fragments_keeps_everything():
    frags = [block(15 * k, 0, 3, 3) for k in range(5)]              # 5 fragments of 9 tiles, nothing else
    keep = tiles_to_grade(coords(*frags), STEP)
    assert keep.all(), "fewer than 20 tiles would be left: the slide keeps all its tiles"


def test_tile_order_does_not_matter():
    c = coords(block(0, 0, 10, 10), block(20, 0, 19, 1), block(0, 20, 20, 1))
    order = np.random.default_rng(0).permutation(len(c))
    assert (tiles_to_grade(c[order], STEP) == tiles_to_grade(c, STEP)[order]).all()


def test_external_slide_grid_with_rounded_corners():
    """PAR, 0.2506 um/px: a tile is 510.8 level-0 px, so corners are rounded and not evenly spaced.
    The grid step used for grading (as in scripts/14_grade_external.py) must still find whole cores."""
    mpp = 0.2506
    tile_l0 = 256 * TARGET_MPP / mpp                               # same formula as MicronTiler.tile_l0
    core = [(int(round((200 + i) * tile_l0)), int(round((300 + j) * tile_l0))) for j in range(8) for i in range(8)]
    frag = [(int(round((230 + i) * tile_l0)), int(round(300 * tile_l0))) for i in range(5)]
    keep = tiles_to_grade(np.array(core + frag, dtype=np.int64), 256 * TARGET_MPP / mpp)
    assert keep[:64].all(), "the 8 x 8 core must stay one group despite the rounding"
    assert not keep[64:].any(), "the 5-tile fragment is left out"
