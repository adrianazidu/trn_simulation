"""
sensors.py -- what the drone can measure.

Phase 1 has exactly one sensor: a radar altimeter.

An altimeter answers one question: "how far is the ground below me, right now?"
It does NOT tell you where you are. Turning a sequence of those readings into a
position is the navigator's job.

  ground clearance  =  drone altitude above sea level  -  ground height

so if the drone knows its own altitude (from a barometer), it can flip that
around and recover the ground height beneath it:

  ground height  =  drone altitude  -  measured clearance

That recovered height profile is what gets matched against the stored map.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from config import SensorConfig
from terrain import Terrain


class RadarAltimeter:
    """Measures distance from the drone straight down to the ground.

    Phase 1: noise is set to zero in the config, so this is a perfect sensor.
    We do that deliberately -- if matching does not work with a perfect sensor,
    nothing further will work either.
    """

    def __init__(self, cfg: SensorConfig, device: str = "cpu",
                 dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.gen = torch.Generator(device=device).manual_seed(int(cfg.seed))

    def measure(self, world: Terrain, xy_m: torch.Tensor,
                altitude_m: torch.Tensor | float) -> torch.Tensor:
        """Return ground clearance in metres at each position.

        world     : the ACTUAL terrain being flown over (later: the sabotaged one)
        xy_m      : positions, shape (..., 2)
        altitude_m: drone height above sea level (scalar or shape (...))
        """
        ground = world.height_at(xy_m)

        if not torch.is_tensor(altitude_m):
            altitude_m = torch.as_tensor(altitude_m, device=ground.device,
                                         dtype=ground.dtype)

        clearance = altitude_m - ground

        if self.cfg.altimeter_noise_m > 0:
            noise = torch.randn(clearance.shape, generator=self.gen,
                                device=self.device, dtype=self.dtype)
            clearance = clearance + noise * self.cfg.altimeter_noise_m

        return clearance


class Barometer:
    """Reports the drone's altitude above sea level -- with a constant offset.

    Barometric altitude is measured from air pressure, and air pressure depends
    on the weather. Set the wrong sea-level reference and every reading is off
    by the same amount, all flight. That offset is invisible to the drone.

    It matters here because the drone recovers ground height by subtracting the
    altimeter reading from its own altitude. A biased altitude means a ground
    profile that is the right SHAPE but at the wrong HEIGHT -- which will drag
    the match sideways unless the filter estimates the offset too.
    """

    def __init__(self, cfg: SensorConfig, device: str = "cpu",
                 dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 1000)
        if cfg.baro_bias_random:
            self.bias = float(torch.randn(1, generator=gen, device=device)) \
                * cfg.baro_bias_m
        else:
            self.bias = float(cfg.baro_bias_m)

    def believed_altitude(self, true_altitude_m: float) -> float:
        return true_altitude_m + self.bias


# ============================================================================
# PHASE 7 -- a second sensor, and weather that blocks only one of them
# ============================================================================

class ObscurantField:
    """Fog, smoke, haze, cloud -- and why it does not affect both sensors.

    THE PHYSICS, IN ONE SENTENCE
        What matters is the size of the suspended particles compared with the
        wavelength of the sensor. Fog droplets are a few microns across, which
        is comparable to visible light (under a micron) and so scatters it
        badly -- but tiny beside a radar altimeter's centimetre-scale waves,
        which pass through almost untouched.

    That single fact is the entire reason a cascade is worth building. The
    camera and the altimeter fail for unrelated reasons, so weather that
    blinds one leaves the other working.

    It is also, from the attacker's side, the reason obscurants alone are a
    weak weapon and have to be paired with something else -- which is exactly
    what stage D lets the hider try.

    Modelled as a transmittance field: 1.0 = perfectly clear, 0.0 = opaque.
    Not simulated scattering, deliberately. A transmittance parameter is
    something you can sweep to get a curve; a scattering simulation gives you
    one dot and a lot of runtime.
    """

    #                       visible   radar
    #   fog / cloud           heavy    almost none
    #   smoke                 heavy    slight
    #   dust                  heavy    slight
    BAND_LEAK = {"visible": 1.0, "radar": 0.04}

    def __init__(self, rows: int, cols: int, cell_m: float,
                 coverage: float = 0.0, depth: float = 0.9,
                 n_blobs: int = 5, seed: int = 0,
                 device: str = "cpu", dtype: torch.dtype = torch.float32):
        """coverage : roughly what fraction of the map is affected (0 = clear)
        depth    : how opaque at the thickest point, 0..1
        """
        self.cell = cell_m
        self.device, self.dtype = device, dtype
        self.coverage = float(coverage)
        self.depth = float(depth)

        if coverage <= 0.0:
            self.density = torch.zeros((rows, cols), device=device, dtype=dtype)
            return

        gen = torch.Generator(device=device).manual_seed(int(seed))
        ys = torch.arange(rows, device=device, dtype=dtype) * cell_m
        xs = torch.arange(cols, device=device, dtype=dtype) * cell_m
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")

        # blob radius chosen so that n_blobs of them cover about `coverage`
        area = (rows * cols) * cell_m ** 2
        r = math.sqrt(max(coverage, 1e-4) * area / (math.pi * max(n_blobs, 1)))

        d = torch.zeros((rows, cols), device=device, dtype=dtype)
        for _ in range(n_blobs):
            cx = float(torch.rand(1, generator=gen, device=device)) * cols * cell_m
            cy = float(torch.rand(1, generator=gen, device=device)) * rows * cell_m
            rr = r * (0.6 + 0.8 * float(torch.rand(1, generator=gen, device=device)))
            d2 = (gx - cx) ** 2 + (gy - cy) ** 2
            d = torch.maximum(d, torch.exp(-0.5 * d2 / (rr ** 2)))

        self.density = d.clamp(0, 1) * self.depth

    def transmittance(self, xy_m: torch.Tensor, band: str = "visible") -> float:
        """How much of the signal survives the trip, at this position."""
        if float(self.density.max()) <= 0:
            return 1.0
        gx = int((float(xy_m[0]) / self.cell)) % self.density.shape[1]
        gy = int((float(xy_m[1]) / self.cell)) % self.density.shape[0]
        d = float(self.density[gy, gx]) * self.BAND_LEAK.get(band, 1.0)
        return float(max(0.0, 1.0 - d))

    def describe(self) -> str:
        if self.coverage <= 0:
            return "clear"
        return (f"obscurant: ~{self.coverage*100:.0f}% coverage, "
                f"depth {self.depth:.2f} "
                f"(blocks the camera, barely touches the radar)")


class SceneCamera:
    """A downward camera that photographs the ground.

    It reports a PATCH of what the ground looks like beneath the drone. It does
    not report a position -- turning appearance into position is the
    navigator's job, exactly as with the altimeter.

    Keeping that seam clean matters for phase 7's real question. The sensor
    reports a measurement AND an honest statement of its own quality; the
    arbiter decides what to do with both. If the sensor decided its own
    trustworthiness there would be nothing to attack at the arbitration layer,
    and the interesting result would be unreachable by construction.

    Where a camera fails, and how differently from an altimeter:
        darkness         total failure          (altimeter: unaffected)
        fog and smoke    severe                 (altimeter: barely affected)
        flat terrain     fine, if textured      (altimeter: total failure)
        stale map        severe -- seasons, snow, new construction
    """

    def __init__(self, cfg, device: str = "cpu",
                 dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        self.device, self.dtype = device, dtype
        self.gen = torch.Generator(device=device).manual_seed(int(cfg.seed) + 77)
        self.half = int(cfg.camera_patch_cells) // 2

    def observe(self, world, xy_m: torch.Tensor,
                obscurant: Optional[ObscurantField] = None):
        """Photograph the ground. Returns (patch, measured_contrast, transmittance).

        Obscuration does two things: it washes out CONTRAST (the scene drifts
        toward a uniform grey) and it adds NOISE.

        MEASURED, AND IT IS NOT WHAT I ASSUMED. I built this expecting image
        contrast to be the cheap honest health signal -- fog washes the picture
        out, so low contrast means blinded. It does not work. At the same spot,
        clear air gave contrast 0.055 and thick fog gave 0.130. The fogged
        image looked MORE contrasty, because the noise fog adds raises variance
        faster than the lost signal lowers it.

        So raw image statistics are not merely a weak health signal, they are a
        MISLEADING one: a sensor can look healthy precisely because it is being
        swamped. Any arbiter that trusts contrast will upweight the blinded
        camera exactly when it should be discarding it.

        That is why the health monitor in stage C is built on MATCH QUALITY and
        cross-sensor agreement instead -- the question is not "does this image
        have structure" but "does this image have structure that lands
        somewhere specific on the map, and does that somewhere agree with what
        the other sensor thinks". Contrast is still returned, because watching
        an obvious-looking signal fail is worth having in the record.
        """
        cell = world.cell
        n = 2 * self.half + 1
        offs = (torch.arange(n, device=self.device, dtype=self.dtype)
                - self.half) * cell
        gy, gx = torch.meshgrid(offs, offs, indexing="ij")
        pts = torch.stack([gx + xy_m[0], gy + xy_m[1]], dim=-1)

        patch = world.appearance_at(pts)

        tau = 1.0 if obscurant is None else obscurant.transmittance(xy_m, "visible")

        if tau < 1.0:
            # contrast collapses toward the scene mean as the air thickens
            patch = patch.mean() + (patch - patch.mean()) * tau

        noise = self.cfg.camera_noise + (1.0 - tau) * self.cfg.camera_fog_noise
        if noise > 0:
            patch = patch + torch.randn(patch.shape, generator=self.gen,
                                        device=self.device,
                                        dtype=self.dtype) * noise

        contrast = float(patch.std())
        return patch, contrast, tau
