"""Tests for reading slides: OME-TIFF files (PBGG), the download size check, and closing a slide safely.

Everything is made inside the test: a tiny OME-TIFF written with tifffile, and a small web server
on this computer that can cut a download short on purpose. No internet, no real slides.
Run: pytest tests/test_external_io.py
"""
import http.server
import importlib.util
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import openslide
import pytest
import tifffile
import torch

from iris.data.tiling import OmeTiffSlide, open_slide, read_batch

MPP = 0.2305                                   # PBGG's Hamamatsu S360


# ---------------------------------------------------------------- OME-TIFF (PBGG format)

@pytest.fixture(scope="module", params=["none", "jpeg2000"])
def ome(request, tmp_path_factory):
    """A 2-level pyramidal OME-TIFF like PBGG's, uncompressed or JPEG 2000 (as PBGG is stored)."""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)
    path = tmp_path_factory.mktemp("ome") / f"fake_{request.param}.ome.tiff"
    comp = None if request.param == "none" else "jpeg2000"
    with tifffile.TiffWriter(path, bigtiff=True, ome=True) as tif:
        tif.write(base, subifds=1, tile=(256, 256), photometric="rgb", compression=comp,
                  metadata={"axes": "YXS", "PhysicalSizeX": MPP, "PhysicalSizeXUnit": "µm",
                            "PhysicalSizeY": MPP, "PhysicalSizeYUnit": "µm"})
        tif.write(base[::2, ::2], subfiletype=1, tile=(256, 256), photometric="rgb", compression=comp)
    # what the file holds after compression, read directly with tifffile
    levels = [tifffile.imread(path, series=0, level=k) for k in range(2)]
    return path, levels


def test_open_slide_picks_the_ome_reader(ome):
    path, _ = ome
    assert isinstance(open_slide(path), OmeTiffSlide)


def test_ome_size_levels_and_microns(ome):
    s = OmeTiffSlide(ome[0])
    assert s.level_count == 2
    assert s.level_dimensions == ((800, 600), (400, 300))          # (width, height), like OpenSlide
    assert s.level_downsamples == pytest.approx((1.0, 2.0))
    assert float(s.properties[openslide.PROPERTY_NAME_MPP_X]) == pytest.approx(MPP)


@pytest.mark.parametrize("level", [0, 1])
def test_ome_read_region_gives_the_right_pixels(ome, level):
    path, levels = ome
    s = OmeTiffSlide(path)
    d = int(s.level_downsamples[level])
    x0, y0, w, h = 300, 100, 120, 90                               # location in LEVEL-0 pixels, size in level pixels
    got = np.array(s.read_region((x0, y0), level, (w, h)))
    want = levels[level][y0 // d: y0 // d + h, x0 // d: x0 // d + w]
    assert got.shape == (h, w, 3)
    assert (got == want).all()


def test_ome_outside_the_image_is_white(ome):
    path, levels = ome
    s = OmeTiffSlide(path)
    got = np.array(s.read_region((750, 560), 0, (100, 100)))        # sticks out past the right and bottom edges
    assert (got[:40, :50] == levels[0][560:600, 750:800]).all(), "the part inside the image is the image"
    assert (got[40:, :] == 255).all() and (got[:, 50:] == 255).all(), "the part outside is white, like empty glass"


def test_ome_threads_get_the_right_pixels(ome):
    """scripts/13 reads one slide from several threads at once: no tile may get another tile's pixels."""
    path, levels = ome
    s = OmeTiffSlide(path)
    rng = np.random.default_rng(1)
    corners = [(int(x), int(y)) for x, y in zip(rng.integers(0, 700, 200), rng.integers(0, 500, 200))]
    with ThreadPoolExecutor(8) as pool:
        tiles = read_batch(pool, lambda c: np.array(s.read_region(c, 0, (100, 100))), corners)
    for (x, y), t in zip(corners, tiles):
        assert (t == levels[0][y: y + 100, x: x + 100]).all()


# ---------------------------------------------------------------- download size check (scripts/13)

_spec = importlib.util.spec_from_file_location(
    "external_features", Path(__file__).parents[1] / "scripts" / "13_external_features.py")
ext = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ext)

FILE = bytes(range(256)) * 4000                 # 1,024,000 bytes: the "slide"


@pytest.fixture
def server():
    """A web server on this computer. state["cut"] = how many of the next downloads end early."""
    state = {"cut": 0, "requests": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            state["requests"] += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(FILE)))    # always announces the full size
            self.end_headers()
            if state["cut"] > 0:
                state["cut"] -= 1
                self.wfile.write(FILE[:300_000])                  # ...then hangs up early
                self.close_connection = True
            else:
                self.wfile.write(FILE)

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/slides/c050a_grundium.svs?download=1", state
    httpd.shutdown()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(ext.time, "sleep", lambda s: None)      # skip the 10 s pause between retries


def test_full_download_is_accepted(server, tmp_path):
    url, state = server
    path, downloaded = ext.fetch(url, tmp_path)
    assert downloaded and path.name == "c050a_grundium.svs"       # the ?download=1 is not part of the name
    assert path.read_bytes() == FILE and state["requests"] == 1


def test_cut_download_is_retried(server, tmp_path):
    url, state = server
    state["cut"] = 2                                              # the first 2 downloads end early
    path, _ = ext.fetch(url, tmp_path)
    assert path.read_bytes() == FILE, "the file kept must be the complete one"
    assert state["requests"] == 3


def test_always_cut_download_gives_up(server, tmp_path):
    url, state = server
    state["cut"] = 99
    with pytest.raises(RuntimeError, match="could not download"):
        ext.fetch(url, tmp_path)
    assert state["requests"] == ext.DOWNLOAD_TRIES


def test_slide_names():
    assert ext.slide_name(ext.file_name("https://zenodo.org/records/1/files/1_057.ome.tiff?download=1")) == "1_057"
    assert ext.slide_name(ext.file_name("https://ftp.ebi.ac.uk/x/c001a_grundium.svs")) == "c001a_grundium"
    assert ext.slide_name("slide.ome.tif") == "slide"


def test_failed_download_leaves_no_partial_file(server, tmp_path):
    url, state = server
    state["cut"] = 99
    with pytest.raises(RuntimeError):
        ext.fetch(url, tmp_path)
    assert list(tmp_path.iterdir()) == [], "a partial slide (GBs on a real run) must not stay on disk"


def test_bag_saved_whole_or_not_at_all(tmp_path, monkeypatch):
    out = tmp_path / "slide.pt"
    ext.save_bag({"features": ext.torch.zeros(3, 2)}, out)
    assert out.exists() and not (tmp_path / "slide.pt.tmp").exists()

    def stopped_midway(obj, f):                      # like Kaggle's time limit hitting during a save
        open(f, "wb").write(b"half a file")
        raise KeyboardInterrupt
    monkeypatch.setattr(ext.torch, "save", stopped_midway)
    out2 = tmp_path / "slide2.pt"
    with pytest.raises(KeyboardInterrupt):
        ext.save_bag({}, out2)
    assert not out2.exists(), "a half-written bag must not look done to the next run"


# ---------------------------------------------------------------- closing a slide (scripts/03 and 13)

sleep = time.sleep          # the real one: no_waiting (above) switches time.sleep off during the tests


class FakeSlide:
    """Its first tile fails at once while the others are still being read. close() notes who was reading."""

    def __init__(self):
        self.lock, self.reading, self.started, self.reading_at_close = threading.Lock(), 0, 0, None

    def tile(self, xy):
        with self.lock:
            self.reading += 1
            self.started += 1
        try:
            if xy[0] == 0:
                while self.started < 4:                  # wait until the other threads are busy too
                    sleep(0.001)
                raise OSError("damaged tile")
            sleep(0.05)
            return np.zeros((8, 8, 3), np.uint8)
        finally:
            with self.lock:
                self.reading -= 1

    def close(self):
        self.reading_at_close = self.reading


COORDS = np.array([(x, 0) for x in range(8)])
fake_encoder = lambda device, encoder: (lambda batch: batch.flatten(1)[:, :5], lambda tile: torch.from_numpy(tile).float())


def test_read_batch_keeps_the_order_and_reports_the_error():
    with ThreadPoolExecutor(4) as pool:
        assert read_batch(pool, lambda x: x * 2, range(50)) == [2 * x for x in range(50)]
        slide = FakeSlide()
        with pytest.raises(OSError, match="damaged tile"):
            read_batch(pool, slide.tile, COORDS)
        assert slide.reading == 0


def test_03_closes_a_damaged_slide_only_after_every_thread_is_done(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("features03", Path(__file__).parents[1] / "scripts" / "03_extract_features.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    slide = FakeSlide()
    np.save(tmp_path / "s1.npy", COORDS)
    monkeypatch.setattr(m.PATHS, "coords", tmp_path)
    monkeypatch.setattr(m, "build_extractor", fake_encoder)
    monkeypatch.setattr(m, "open_slide", lambda p: slide)
    monkeypatch.setattr(m, "read_tile", lambda s, xy, cfg: s.tile(xy))
    monkeypatch.setattr(sys, "argv", ["03", "--device", "cpu", "--workers", "4", "--out", str(tmp_path / "out")])
    with pytest.raises(OSError, match="damaged tile"):
        m.main()
    assert slide.reading_at_close == 0 and not list((tmp_path / "out").iterdir())


def test_13_closes_a_damaged_slide_safely_and_goes_on(tmp_path, monkeypatch, capsys):
    bad, good = FakeSlide(), FakeSlide()

    class Tiler:
        mpp0, level, read_px = 0.5, 0, 8

        def __init__(self, slide):
            self.slide, self.read = slide, slide.tile

        def coords(self):
            return COORDS if self.slide is bad else COORDS[1:]     # the good slide has no damaged tile

    monkeypatch.setattr(ext, "build_extractor", fake_encoder)
    monkeypatch.setattr(ext, "open_slide", lambda p: bad if p.name == "bad.svs" else good)
    monkeypatch.setattr(ext, "MicronTiler", Tiler)
    monkeypatch.setattr(sys, "argv", ["13", "--slides", "bad.svs", "good.svs", "--out", str(tmp_path), "--device", "cpu"])
    ext.main()
    assert bad.reading_at_close == 0 and good.reading_at_close == 0
    assert "bad: FAILED (OSError: damaged tile)" in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ["good.pt"]
