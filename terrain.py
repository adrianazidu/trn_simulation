"""
terrain.py -- makes the ground, or loads real ground from a file.

The ground is stored as a grid of numbers: each cell holds "height above sea
level, in metres". That is all a DEM (Digital Elevation Model) is.

Two ways to get one:
  1. make_synthetic()  -- invented terrain, unlimited, with a roughness dial
  2. load_geotiff()    -- real downloaded terrain (needs the `rasterio` package)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from config import TerrainConfig


# ----------------------------------------------------------------------------
# The Terrain object: a height grid plus the ability to ask "how high is it here?"
# ----------------------------------------------------------------------------
class Terrain:
    """A height grid with metres-based lookup.

    Coordinates: x runs left-to-right (column direction), y runs bottom-to-top
    in the array's row direction. Both are in METRES from the corner of the grid.
    """

    def __init__(self, heights: torch.Tensor, cell_size_m: float,
                 name: str = "terrain", appearance: Optional[torch.Tensor] = None):
        assert heights.ndim == 2, "height grid must be 2D"
        self.h = heights
        self.cell = float(cell_size_m)
        self.name = name
        self._stats = None

        # PHASE 7: what the ground LOOKS like, as distinct from its shape.
        #
        # A radar altimeter measures height. A camera measures appearance --
        # texture, tone, vegetation, field boundaries, snow. The two are
        # correlated (ridges catch the light, valleys hold trees) but they are
        # NOT the same signal, and that is the whole reason two sensors are
        # worth carrying.
        #
        # It matters for the adversary too. You can repaint ground without
        # moving it and move ground without repainting it, so the two channels
        # can be attacked separately and at separate cost. Without that, both
        # sensors would fail together and the fusion question would be empty.
        self.app = appearance if appearance is not None else None

    # --- basic facts about the grid ---
    @property
    def rows(self) -> int:
        return self.h.shape[0]

    @property
    def cols(self) -> int:
        return self.h.shape[1]

    @property
    def width_m(self) -> float:
        return (self.cols - 1) * self.cell

    @property
    def height_m(self) -> float:
        return (self.rows - 1) * self.cell

    @property
    def max_elev(self) -> float:
        return float(self.h.max())

    @property
    def min_elev(self) -> float:
        return float(self.h.min())

    def clone(self) -> "Terrain":
        """A separate copy. The hider uses this to sabotage the world while
        leaving the drone's stored map untouched."""
        return Terrain(self.h.clone(), self.cell, self.name + "_copy",
                       None if self.app is None else self.app.clone())

    def appearance_at(self, xy_m: torch.Tensor) -> torch.Tensor:
        """What the ground looks like at a position, 0..1."""
        if self.app is None:
            raise ValueError("this terrain has no appearance layer")
        gx = (xy_m[..., 0] / self.cell).clamp(0.0, self.cols - 1 - 1e-4)
        gy = (xy_m[..., 1] / self.cell).clamp(0.0, self.rows - 1 - 1e-4)
        x0, y0 = gx.floor().long(), gy.floor().long()
        x1, y1 = x0 + 1, y0 + 1
        tx, ty = gx - x0.to(gx.dtype), gy - y0.to(gy.dtype)
        return (self.app[y0, x0] * (1 - tx) * (1 - ty)
                + self.app[y0, x1] * tx * (1 - ty)
                + self.app[y1, x0] * (1 - tx) * ty
                + self.app[y1, x1] * tx * ty)

    # --- the important method ---
    def height_at(self, xy_m: torch.Tensor) -> torch.Tensor:
        """Ground height at any position, in metres.

        xy_m has shape (..., 2). Returns shape (...).

        Uses bilinear interpolation (a smooth blend of the four surrounding
        cells) rather than snapping to the nearest cell. This matters because
        it makes the terrain a smooth, differentiable surface -- which is what
        lets us later compute gradients through it for the attack side.
        """
        gx = xy_m[..., 0] / self.cell
        gy = xy_m[..., 1] / self.cell

        # keep samples inside the grid
        gx = gx.clamp(0.0, self.cols - 1 - 1e-4)
        gy = gy.clamp(0.0, self.rows - 1 - 1e-4)

        x0 = gx.floor().long()
        y0 = gy.floor().long()
        x1 = x0 + 1
        y1 = y0 + 1

        tx = gx - x0.to(gx.dtype)
        ty = gy - y0.to(gy.dtype)

        h00 = self.h[y0, x0]
        h10 = self.h[y0, x1]
        h01 = self.h[y1, x0]
        h11 = self.h[y1, x1]

        return (
            h00 * (1 - tx) * (1 - ty)
            + h10 * tx * (1 - ty)
            + h01 * (1 - tx) * ty
            + h11 * tx * ty
        )

    # --- a roughness readout, so we can label experiments honestly ---
    def roughness_stats(self) -> dict:
        """Simple descriptors of how 'navigable' this terrain is.

        std_m      : how much the height varies overall (metres)
        slope_mean : average steepness (metres of rise per metre travelled)

        Flat terrain gives small numbers here and is hard to navigate over.
        """
        if self._stats is not None:
            return self._stats
        dz_dy, dz_dx = torch.gradient(self.h, spacing=(self.cell, self.cell))
        slope = torch.sqrt(dz_dx**2 + dz_dy**2)
        self._stats = {
            "std_m": float(self.h.std()),
            "relief_m": self.max_elev - self.min_elev,
            "slope_mean": float(slope.mean()),
            "slope_p95": self.sampleSlope(slope),
        }
        return self._stats

    #fixes RuntimeError: quantile() input tensor is too large
    def sampleSlope(self,slope):
       
        # Flattiamo il tensore
        slope_flat = slope.flatten()

        # Estraiamo un campione casuale di 1 milione di pixel (o quanti preferisci, purché < 16 milioni)
        num_samples = min(1_000_000, slope_flat.numel())
        indices = torch.randint(0, slope_flat.numel(), (num_samples,), device=slope.device)
        sampled_slope = slope_flat[indices]

        # Calcola il quantile sul campione estratto
        slope_p95 = float(torch.quantile(sampled_slope, 0.95))

        return slope_p95



# ----------------------------------------------------------------------------
# Synthetic terrain
# ----------------------------------------------------------------------------
def _smooth_noise(size: int, freq: int, gen: torch.Generator,
                  device: str, dtype: torch.dtype) -> torch.Tensor:
    """One layer of smooth random bumps.

    Make a small random grid, then blow it up smoothly to full size. A small
    grid blown up = big gentle hills. A large grid blown up = fine detail.
    """
    base = torch.rand((1, 1, freq + 1, freq + 1), generator=gen,
                      device=device, dtype=dtype)
    up = F.interpolate(base, size=(size, size), mode="bicubic", align_corners=True)
    return up[0, 0]


def make_synthetic(cfg: TerrainConfig, device: str = "cpu",
                   dtype: torch.dtype = torch.float32,
                   seed_override: Optional[int] = None) -> Terrain:
    """Fractal terrain: stack several layers of bumps, each smaller and fainter.

    This is 'fBm' (fractional Brownian motion) -- the same recipe used for
    procedural landscapes in games. Real mountains genuinely do look like this
    statistically, which is why it is a fair stand-in for real data.

    cfg.roughness controls how quickly the fine detail fades out:
      low  -> fine detail dies fast -> smooth rolling ground (hard to navigate)
      high -> fine detail persists  -> jagged ground (easy to navigate)
    """
    seed = cfg.seed if seed_override is None else seed_override
    gen = torch.Generator(device=device).manual_seed(int(seed))

    persistence = 0.30 + 0.50 * float(cfg.roughness)  # maps roughness 0..1 -> 0.30..0.80

    acc = torch.zeros((cfg.size, cfg.size), device=device, dtype=dtype)
    amp, total, freq = 1.0, 0.0, 2

    for _ in range(cfg.octaves):
        acc = acc + amp * _smooth_noise(cfg.size, freq, gen, device, dtype)
        total += amp
        amp *= persistence
        freq *= 2

    acc = acc / total
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-9)  # normalise to 0..1
    heights = acc * float(cfg.relief_m)

    app = make_appearance(heights, cfg.cell_size_m, seed + 991, device, dtype,
                          cfg.size, cfg.octaves)
    return Terrain(heights, cfg.cell_size_m,
                   name=f"synthetic_r{cfg.roughness:.2f}_s{seed}", appearance=app)


def make_appearance(heights: torch.Tensor, cell: float, seed: int,
                    device: str, dtype: torch.dtype, size: int,
                    octaves: int = 6) -> torch.Tensor:
    """Build the appearance layer: partly the terrain, partly independent.

    Two ingredients, mixed:

      SHADED RELIEF  what a camera genuinely does see from shape -- slopes
                     facing the sun are bright, slopes facing away are dark.
                     This part is locked to the height field.

      GROUND COVER   texture that has nothing to do with elevation: fields,
                     scrub, rock, water, snow. This part is independent.

    The mix is what makes the two sensors complementary rather than redundant.
    If appearance were purely a function of height, a camera would be an
    expensive altimeter and there would be nothing to fuse.
    """
    dy, dx = torch.gradient(heights, spacing=(cell, cell))
    # relief shading from a light source in the northwest, the cartographic default
    shade = (-0.7 * dx + 0.7 * dy) / torch.sqrt(dx ** 2 + dy ** 2 + 1.0)
    shade = (shade - shade.min()) / (shade.max() - shade.min() + 1e-9)

    gen = torch.Generator(device=device).manual_seed(int(seed))
    cover = torch.zeros((size, size), device=device, dtype=dtype)
    amp, tot, freq = 1.0, 0.0, 3
    for _ in range(octaves):
        cover = cover + amp * _smooth_noise(size, freq, gen, device, dtype)
        tot += amp
        amp *= 0.55
        freq *= 2
    cover = cover / tot
    cover = (cover - cover.min()) / (cover.max() - cover.min() + 1e-9)

    a = 0.45 * shade + 0.55 * cover
    return (a - a.min()) / (a.max() - a.min() + 1e-9)


# ----------------------------------------------------------------------------
# Real terrain
# ----------------------------------------------------------------------------
def load_geotiff(path: str,
                 window: Optional[Tuple[int, int, int, int]] = None,
                 device: str = "cpu",
                 dtype: torch.dtype = torch.float32) -> Terrain:
    """Load a real DEM downloaded from OpenTopography, USGS, Copernicus, etc.

    A GeoTIFF (.tif) is an image where each pixel is a height in metres instead
    of a colour, plus a header saying where on Earth it sits.

    window = (row0, col0, n_rows, n_cols) crops a piece out. Use it -- full
    tiles are often huge.

    NOTE ON UNITS: this reads the cell size straight from the file. If your file
    is in degrees of latitude/longitude, the cell size will be a tiny number like
    0.00027 and distances will be wrong. Reproject the file to a metric system
    (UTM) first -- e.g. with gdalwarp, or rasterio's reproject -- so that one
    cell is a known number of METRES.
    """
    try:
        import rasterio
        from rasterio.windows import Window
    except ImportError as e:
        raise ImportError(
            "Reading real DEMs needs rasterio.  Install it with:\n"
            "    pip install rasterio\n"
            "Until then, use make_synthetic()."
        ) from e

    with rasterio.open(path) as src:
        if window is not None:
            r0, c0, nr, nc = window
            arr = src.read(1, window=Window(c0, r0, nc, nr))
        else:
            arr = src.read(1)

        nodata = src.nodata
        # cell size in the file's own units, taken from the geotransform
        cell = abs(src.transform.a)
        crs = src.crs

    arr = torch.as_tensor(arr.astype("float32"), device=device, dtype=dtype)

    # --- deal with holes ---
    # Real DEMs mark "no measurement here" with a sentinel like -32768.
    # Left alone these would wreck the matching, so replace them with the
    # median of the valid data.
    bad = torch.isnan(arr)
    if nodata is not None:
        bad = bad | (arr == float(nodata))
    bad = bad | (arr < -1000) | (arr > 9000)  # catch anything else absurd

    if bad.any():
        fill = float(arr[~bad].median()) if (~bad).any() else 0.0
        arr = torch.where(bad, torch.full_like(arr, fill), arr)
        print(f"  [load_geotiff] filled {int(bad.sum())} nodata cells with {fill:.1f} m")

    if cell < 1.0:
        print(f"  [load_geotiff] WARNING: cell size is {cell} -- that looks like "
              f"degrees, not metres. Reproject to UTM or distances will be wrong. "
              f"(file CRS: {crs})")

    app = make_appearance(arr, cell, 4242, str(arr.device), arr.dtype,
                          min(arr.shape))
    if app.shape != arr.shape:                       # non-square crop
        app = torch.nn.functional.interpolate(
            app[None, None], size=arr.shape, mode="bilinear",
            align_corners=False)[0, 0]
    return Terrain(arr, cell, name=f"dem:{path}", appearance=app)


# ----------------------------------------------------------------------------
# One entry point that respects the config
# ----------------------------------------------------------------------------
def build(cfg: TerrainConfig, device: str = "cpu",
          dtype: torch.dtype = torch.float32,
          seed_override: Optional[int] = None) -> Terrain:
    """Return real terrain if a path is configured, otherwise synthetic."""
    if cfg.dem_path:
        return load_geotiff(cfg.dem_path, cfg.dem_window, device, dtype)
    return make_synthetic(cfg, device, dtype, seed_override)
