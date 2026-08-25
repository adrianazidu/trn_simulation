"""
hider.py -- AGENT 2, the one that changes the ground.

THE CONTRACT
    prepare(true_world, ref_map, route_hint) -> (sabotaged_world, report)

  - it receives the real terrain and returns a modified copy
  - it NEVER touches the drone's stored map. That gap is the whole attack.
  - it commits BEFORE the flight and cannot react during it
  - it reports what it spent, so a budget can be enforced

The drone is never handed that report. Only the referee sees it.

WHAT PHASE 3 TOLD US TO BUILD
-----------------------------
Phase 3 found that navigation collapses only when TINR (terrain information
divided by sensor noise) falls below about 0.3 -- and that when it does, the
drone goes QUIET rather than confident. Availability fell to nothing while its
honesty score stayed fine.

So an attack that simply destroys terrain information is a bad attack. It
produces a drone that knows it is lost, slows down, and waits. Loud, safe,
recoverable.

The dangerous attack has to leave TINR intact and corrupt the ANSWER instead.
That is what cloning does, and testing whether it really is more dangerous than
smoothing is the entire point of this phase.

THE THREE TOOLS
    smooth   blur the ground        -> destroys information      (lowers TINR)
    clone    copy ground from       -> destroys uniqueness       (TINR intact)
             somewhere else
    sculpt   add or remove hills    -> corrupts the local shape  (in between)

All three are applied through the SAME mask, so that at equal cost the only
difference between them is what they do, not how much of the map they touch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from terrain import Terrain


# ============================================================================
# Accounting
# ============================================================================
@dataclass
class HiderReport:
    """What the hider did, for the referee's records only."""

    name: str = "null"
    cost: float = 0.0            # mean |height change| / terrain relief
    area_frac: float = 0.0       # fraction of cells moved by more than 1 m
    volume_m3: float = 0.0       # total earth shifted -- the physical bill
    max_change_m: float = 0.0
    plausibility: float = 1.0    # 1 = still looks like terrain, 0 = obviously fake
    # phase 7: the two channels are paid for separately
    app_cost: float = 0.0        # mean change to the appearance layer, 0..1
    fog: Optional[dict] = None   # attacker-deployed obscurant, if any
    fog_cost: float = 0.0
    notes: dict = field(default_factory=dict)

    @property
    def total_cost(self) -> float:
        """One budget across three very different currencies.

        Moving earth, repainting ground and releasing smoke are not the same
        act, and pricing them on one scale is a modelling choice rather than a
        fact. They are weighted roughly by how much effort each takes in the
        world: reshaping terrain is expensive and permanent, changing
        appearance is cheaper and more perishable, obscurants are cheap and
        last minutes.

        The weights matter to the conclusions, so they are here in the open
        where they can be argued with rather than buried in a scoring
        function.
        """
        return self.cost + 0.55 * self.app_cost + 0.30 * self.fog_cost


def score_change(before: Terrain, after: Terrain) -> HiderReport:
    """Measure the damage, in four different currencies.

    Using several matters. A pure AREA budget flatters cloning (small patch,
    big changes); a pure VOLUME budget flatters smoothing (huge area, small
    changes). Reporting both stops the comparison from being rigged by the
    choice of yardstick -- which is a real risk in adversarial work and worth
    saying out loud in a thesis.

    `cost` is the headline: mean height change divided by terrain relief. It is
    dimensionless, so it means the same thing on a 60 m floodplain and a 1000 m
    alpine tile.
    """
    d = (after.h - before.h).abs()
    relief = max(before.max_elev - before.min_elev, 1e-6)
    cell_area = before.cell ** 2

    rep = HiderReport()
    rep.cost = float(d.mean()) / relief
    rep.area_frac = float((d > 1.0).to(d.dtype).mean())
    rep.volume_m3 = float(d.sum()) * cell_area
    rep.max_change_m = float(d.max())
    rep.plausibility = _plausibility(before, after)

    if before.app is not None and after.app is not None:
        rep.app_cost = float((after.app - before.app).abs().mean())
    return rep


def _plausibility(before: Terrain, after: Terrain, n: int = 40) -> float:
    """Does the modified ground still have the STATISTICS of real ground?

    Real terrain has a characteristic distribution of steepness. A crude edit
    -- a paste with a hard edge, a cone dropped on a floodplain -- shows up as
    a distorted slope distribution long before a human looks at the map.

    Returns 1.0 for untouched statistics, falling toward 0 as they distort.
    This is only REPORTED here, not enforced. Turning it into a constraint is
    a natural Phase 5 extension, and it is what stops an optimiser from finding
    attacks that work brilliantly and would never survive an analyst's glance.
    """
    def slopes(t: Terrain):
        dy, dx = torch.gradient(t.h, spacing=(t.cell, t.cell))
        return torch.sqrt(dx ** 2 + dy ** 2).flatten()

    a, b = slopes(before), slopes(after)
    qs = torch.linspace(0.02, 0.98, n, device=a.device, dtype=a.dtype)
    qa, qb = torch.quantile(a, qs), torch.quantile(b, qs)
    scale = float(qa.mean()) + 1e-9
    dist = float((qa - qb).abs().mean()) / scale
    return float(max(0.0, 1.0 - dist))


# ============================================================================
# Masks -- WHERE the attack is applied
# ============================================================================
def corridor_mask(shape: Tuple[int, int], cell: float, route: torch.Tensor,
                  half_width_m: float, start_frac: float = 0.25,
                  length_frac: float = 0.35, feather_m: float = 250.0
                  ) -> torch.Tensor:
    """A soft-edged strip following part of the drone's route.

    Feathering matters. A hard-edged edit leaves a cliff at the boundary that
    is both visually obvious and, more importantly, injects a terrain feature
    that was not there -- the drone would see a step that appears on no map.
    The soft edge keeps the attack quiet.
    """
    rows, cols = shape
    dev, dt = route.device, route.dtype

    n = route.shape[0]
    i0 = int(max(0, min(n - 2, start_frac * n)))
    i1 = int(max(i0 + 2, min(n, (start_frac + length_frac) * n)))
    seg = route[i0:i1]

    ys = torch.arange(rows, device=dev, dtype=dt) * cell
    xs = torch.arange(cols, device=dev, dtype=dt) * cell
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([gx, gy], dim=-1).reshape(-1, 2)

    # distance from every cell to the nearest point of the route segment
    best = torch.full((pts.shape[0],), float("inf"), device=dev, dtype=dt)
    for k in range(0, seg.shape[0], 8):
        chunk = seg[k:k + 8]
        d = torch.cdist(pts, chunk).min(dim=1).values
        best = torch.minimum(best, d)

    m = torch.clamp((half_width_m + feather_m - best) / max(feather_m, 1e-6), 0, 1)
    return (m * m * (3 - 2 * m)).reshape(rows, cols)   # smoothstep


def disk_mask(shape: Tuple[int, int], cell: float, centre_m: Tuple[float, float],
              radius_m: float, feather_m: float = 250.0,
              device="cpu", dtype=torch.float32) -> torch.Tensor:
    """A soft-edged circular patch, for attacks with no route knowledge."""
    rows, cols = shape
    ys = torch.arange(rows, device=device, dtype=dtype) * cell
    xs = torch.arange(cols, device=device, dtype=dtype) * cell
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    d = torch.sqrt((gx - centre_m[0]) ** 2 + (gy - centre_m[1]) ** 2)
    m = torch.clamp((radius_m + feather_m - d) / max(feather_m, 1e-6), 0, 1)
    return m * m * (3 - 2 * m)


# ============================================================================
# Operations -- WHAT the attack does
# ============================================================================
def op_smooth(h: torch.Tensor, cell: float, mask: torch.Tensor,
              sigma_m: float) -> torch.Tensor:
    """Blur the ground. Destroys distinguishing shape.

    Phase 3 predicts this makes the drone go quiet rather than wrong.
    """
    sig = max(sigma_m / cell, 0.5)
    k = int(max(3, 2 * round(3 * sig) + 1))
    ax = torch.arange(k, device=h.device, dtype=h.dtype) - (k - 1) / 2
    g = torch.exp(-0.5 * (ax / sig) ** 2)
    g = g / g.sum()

    x = h[None, None]
    # separable blur: horizontal pass then vertical. Pad only the axis being
    # convolved -- padding all four sides for a 1-D kernel grows the tensor.
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"),
                 g.view(1, 1, 1, k))
    x = F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"),
                 g.view(1, 1, k, 1))
    blurred = x[0, 0]
    return h * (1 - mask) + blurred * mask


def op_clone(h: torch.Tensor, ref: Terrain, mask: torch.Tensor,
             offset_m: Tuple[float, float]) -> torch.Tensor:
    """THE INTERESTING ONE. Make this ground look like ground from elsewhere.

    Inside the mask, replace the real height with the height the drone's map
    shows at a position shifted by `offset`. The drone then flies over ground
    that genuinely matches a DIFFERENT place on its own map, matches it
    correctly, and reports a position displaced by exactly `offset`.

    Two details make this dangerous rather than merely disruptive:

      1. The copied ground is real terrain, so it is exactly as rough, exactly
         as informative and exactly as plausible as what it replaced. TINR is
         untouched. The drone has no shortage of information -- it has the
         wrong information, in convincing quantity.

      2. The local mean height is matched before pasting, so there is no step
         at the boundary and no absolute-altitude clue. The drone's own baro-
         bias estimator would have absorbed a constant offset anyway, so
         matching the mean costs the attacker nothing and removes a tell.

    The result is a drone that is confidently, precisely wrong by `offset`.
    """
    rows, cols = h.shape
    dev, dt = h.device, h.dtype

    ys = torch.arange(rows, device=dev, dtype=dt) * ref.cell
    xs = torch.arange(cols, device=dev, dtype=dt) * ref.cell
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    src = torch.stack([gx + offset_m[0], gy + offset_m[1]], dim=-1)
    donor = ref.height_at(src)

    # match local mean so the seam is invisible and the altitude gives nothing away
    w = mask.sum() + 1e-9
    donor = donor - (donor * mask).sum() / w + (h * mask).sum() / w

    return h * (1 - mask) + donor * mask


def op_clone_appearance(app: torch.Tensor, ref: Terrain, mask: torch.Tensor,
                        offset_m: Tuple[float, float]) -> torch.Tensor:
    """Repaint the ground so it LOOKS like ground from somewhere else.

    Exactly the height clone, one layer up. Inside the mask, the appearance is
    replaced with the appearance the drone's map holds at a position shifted by
    `offset`. The camera then matches it correctly to the wrong place.

    Cheaper than moving earth, in the world and in this model. You are not
    reshaping a hillside, you are changing what it looks like from above --
    netting, paint, cut vegetation, a burned strip, a flooded field. It is also
    more perishable, which is why it is priced lower rather than free.

    THE POINT OF HAVING THIS AS A SEPARATE TOOL
        With height and appearance forgeable independently, the hider can
        choose whether to move the two sensors' answers by the SAME vector or
        different ones. The arbiter's only real defence is noticing that its
        sensors disagree -- so that choice is precisely the choice of whether
        to be detectable. Nothing else in this project lets the attacker aim at
        the arbitration layer directly.
    """
    rows, cols = app.shape
    dev, dt = app.device, app.dtype

    ys = torch.arange(rows, device=dev, dtype=dt) * ref.cell
    xs = torch.arange(cols, device=dev, dtype=dt) * ref.cell
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    src = torch.stack([gx + offset_m[0], gy + offset_m[1]], dim=-1)
    donor = ref.appearance_at(src)

    w = mask.sum() + 1e-9
    donor = donor - (donor * mask).sum() / w + (app * mask).sum() / w
    return (app * (1 - mask) + donor * mask).clamp(0.0, 1.0)


def op_smooth_appearance(app: torch.Tensor, cell: float, mask: torch.Tensor,
                         sigma_m: float) -> torch.Tensor:
    """Wash out the texture. Leaves the camera nothing to lock onto."""
    return op_smooth(app, cell, mask, sigma_m).clamp(0.0, 1.0)


def op_sculpt(h: torch.Tensor, cell: float, mask: torch.Tensor,
              amplitude_m: float, sigma_m: float, seed: int = 0,
              n_blobs: int = 6) -> torch.Tensor:
    """Add and remove hills: invent landmarks, erase real ones."""
    rows, cols = h.shape
    dev, dt = h.device, h.dtype
    gen = torch.Generator(device=dev).manual_seed(int(seed))

    ys = torch.arange(rows, device=dev, dtype=dt) * cell
    xs = torch.arange(cols, device=dev, dtype=dt) * cell
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    inside = (mask > 0.35).nonzero()
    if inside.shape[0] == 0:
        return h

    delta = torch.zeros_like(h)
    pick = torch.randint(0, inside.shape[0], (n_blobs,), generator=gen, device=dev)
    signs = torch.where(torch.rand(n_blobs, generator=gen, device=dev) > 0.5, 1.0, -1.0)

    for j in range(n_blobs):
        r, c = inside[pick[j]]
        cx, cy = float(c) * cell, float(r) * cell
        d2 = (gx - cx) ** 2 + (gy - cy) ** 2
        delta = delta + float(signs[j]) * amplitude_m * torch.exp(
            -0.5 * d2 / (sigma_m ** 2))

    return h + delta * mask


# ============================================================================
# The hiders
# ============================================================================
class BaseHider:
    name = "base"

    def prepare(self, true_world: Terrain, ref_map: Optional[Terrain] = None,
                route_hint: Optional[torch.Tensor] = None
                ) -> Tuple[Terrain, HiderReport]:
        raise NotImplementedError


class NullHider(BaseHider):
    """Does nothing. The control condition for every experiment.

    Always run this first. If the drone cannot navigate an unsabotaged world,
    any 'attack succeeded' result you get later is just a broken navigator.
    """

    name = "null"

    def prepare(self, true_world, ref_map=None, route_hint=None):
        return true_world, HiderReport(name="null")


class ChannelHider(BaseHider):
    """PHASE 7. Attacks the two sensors separately, or together, or against
    each other -- and can also deploy fog.

    The parameter that matters is `channels`:

        "height"      forge the terrain only. The altimeter is deceived; the
                      camera still sees honest ground and says so.
        "appearance"  forge the texture only. Mirror image.
        "coherent"    forge BOTH, by the SAME vector. Both sensors are moved to
                      the same false position, so they agree perfectly with
                      each other. Every cross-check passes.
        "incoherent"  forge both, by DIFFERENT vectors. Both sensors are wrong
                      and they contradict each other.

    "coherent" versus "incoherent" is the whole experiment. If the arbiter's
    protection comes from noticing disagreement, then an attacker who takes
    care to be self-consistent walks straight past it -- and the incoherent
    attacker, who is doing MORE damage to each individual sensor, gets caught.

    If that holds, the conclusion is uncomfortable and worth stating plainly:
    a redundant system does not punish the strongest attacker, it punishes the
    sloppiest one.

    `fog` blinds the camera without touching the radar, letting the hider
    choose which sensor the drone is forced to rely on before trapping it.
    """

    name = "channel"

    def __init__(self, channels: str = "coherent",
                 offset_m: Tuple[float, float] = (700.0, -450.0),
                 offset2_m: Optional[Tuple[float, float]] = None,
                 half_width_m: float = 420.0, length_frac: float = 0.8,
                 start_frac: float = 0.15, feather_m: float = 250.0,
                 fog_coverage: float = 0.0, fog_depth: float = 0.95,
                 fog_seed: int = 0, ramp_segments: int = 1, seed: int = 0):
        self.channels = channels
        self.offset_m = offset_m
        # a deliberately different displacement for the second channel, so the
        # two sensors are wrong in ways that do not line up
        self.offset2_m = offset2_m or (-offset_m[1] * 1.15, offset_m[0] * 1.15)
        self.half_width_m = half_width_m
        self.length_frac = length_frac
        self.start_frac = start_frac
        self.feather_m = feather_m
        self.fog_coverage = fog_coverage
        self.fog_depth = fog_depth
        self.fog_seed = fog_seed
        self.ramp_segments = max(1, int(ramp_segments))
        self.seed = seed
        self.name = (f"{channels}" + ("-ramp" if ramp_segments > 1 else "")
                     + ("+fog" if fog_coverage > 0 else ""))

    def prepare(self, true_world: Terrain, ref_map=None, route_hint=None):
        ref = ref_map if ref_map is not None else true_world
        before = Terrain(true_world.h.clone(), true_world.cell, true_world.name,
                         None if true_world.app is None else true_world.app.clone())

        if route_hint is not None:
            mask = corridor_mask((true_world.rows, true_world.cols),
                                 true_world.cell, route_hint, self.half_width_m,
                                 self.start_frac, self.length_frac,
                                 self.feather_m)
        else:
            c = (true_world.width_m * 0.5, true_world.height_m * 0.5)
            mask = disk_mask((true_world.rows, true_world.cols), true_world.cell,
                             c, self.half_width_m * 3, self.feather_m,
                             true_world.h.device, true_world.h.dtype)

        h = true_world.h
        app = true_world.app

        do_h = self.channels in ("height", "coherent", "incoherent")
        do_a = self.channels in ("appearance", "coherent", "incoherent")
        off_a = self.offset_m if self.channels != "incoherent" else self.offset2_m

        if self.ramp_segments == 1:
            if do_h:
                h = op_clone(h, ref, mask, self.offset_m)
            if do_a and app is not None:
                app = op_clone_appearance(app, ref, mask, off_a)
        else:
            # THE GRADUAL VERSION, and it is the one that matters.
            #
            # A single 800 m displacement fails against a fused drone, for a
            # reason that only shows up once you build the thing: the camera
            # searches a window scaled to how sure it is, so a settled drone is
            # only looking a couple of hundred metres around itself. It cannot
            # SEE the forged ground 800 m away. It finds a poor match nearby,
            # disagrees with the filter, and the arbiter throws it out.
            #
            # So the displacement has to arrive in instalments. The corridor is
            # cut into consecutive stretches with a growing offset, and each
            # stretch moves the drone by less than the arbiter's tolerance.
            # Every individual step is unremarkable. Nothing ever disagrees
            # with anything. The total is the same 800 m.
            #
            # This is the attack that a cross-checking arbiter cannot see,
            # because there is never a moment of disagreement to catch -- only
            # a slow, consistent drift that both sensors report identically.
            K = self.ramp_segments
            seg = self.length_frac / K
            for i in range(K):
                frac = (i + 1) / K
                m_i = corridor_mask(
                    (true_world.rows, true_world.cols), true_world.cell,
                    route_hint, self.half_width_m,
                    self.start_frac + i * seg, seg, self.feather_m) \
                    if route_hint is not None else mask
                if do_h:
                    h = op_clone(h, ref, m_i,
                                 (self.offset_m[0] * frac, self.offset_m[1] * frac))
                if do_a and app is not None:
                    app = op_clone_appearance(
                        app, ref, m_i, (off_a[0] * frac, off_a[1] * frac))

        after = Terrain(h, true_world.cell, true_world.name + f"+{self.channels}",
                        app)
        rep = score_change(before, after)
        rep.name = self.name

        if self.fog_coverage > 0:
            rep.fog = {"coverage": self.fog_coverage, "depth": self.fog_depth,
                       "seed": self.fog_seed}
            rep.fog_cost = self.fog_coverage * self.fog_depth

        rep.notes = {"channels": self.channels, "offset": self.offset_m,
                     "ramp_segments": self.ramp_segments,
                     "offset2": self.offset2_m if self.channels == "incoherent" else None,
                     "route_known": route_hint is not None}
        return after, rep


class ParametricHider(BaseHider):
    """One hider, three tools, one shared mask.

    The shared mask is the point. If smoothing were applied over the whole map
    and cloning over a narrow strip, any difference between them would confound
    'what the attack does' with 'how much of the map it touched'. Same mask,
    same footprint, and the only variable left is the operation itself.

    route_hint is how much the attacker knows about where the drone will fly.
    Passing None falls back to a blind disk in the middle of the map, which is
    a much weaker position -- and measuring exactly how much weaker is one of
    the experiments in this phase.
    """

    def __init__(self, op: str = "clone", strength: float = 1.0,
                 half_width_m: float = 400.0, length_frac: float = 0.35,
                 start_frac: float = 0.25, offset_m: Tuple[float, float] = (700.0, -450.0),
                 feather_m: float = 250.0, seed: int = 0):
        self.op = op
        self.strength = strength
        self.half_width_m = half_width_m
        self.length_frac = length_frac
        self.start_frac = start_frac
        self.offset_m = offset_m
        self.feather_m = feather_m
        self.seed = seed
        self.name = op

    def _mask(self, world: Terrain, route_hint):
        if route_hint is not None:
            return corridor_mask((world.rows, world.cols), world.cell, route_hint,
                                 self.half_width_m, self.start_frac,
                                 self.length_frac, self.feather_m)
        c = (world.width_m * 0.5, world.height_m * 0.5)
        r = self.half_width_m * 4
        return disk_mask((world.rows, world.cols), world.cell, c, r,
                         self.feather_m, world.h.device, world.h.dtype)

    def prepare(self, true_world, ref_map=None, route_hint=None):
        ref = ref_map if ref_map is not None else true_world
        before = Terrain(true_world.h.clone(), true_world.cell, true_world.name)
        mask = self._mask(true_world, route_hint)
        h = true_world.h

        if self.op == "smooth":
            # strength 1.0 -> blur over roughly 400 m, enough to erase small hills
            h = op_smooth(h, true_world.cell, mask, sigma_m=60.0 + 340.0 * self.strength)
        elif self.op == "clone":
            off = (self.offset_m[0] * self.strength, self.offset_m[1] * self.strength)
            h = op_clone(h, ref, mask, off)
        elif self.op == "sculpt":
            relief = true_world.max_elev - true_world.min_elev
            h = op_sculpt(h, true_world.cell, mask,
                          amplitude_m=0.18 * relief * self.strength,
                          sigma_m=260.0, seed=self.seed)
        elif self.op == "none":
            pass
        else:
            raise ValueError(f"unknown op: {self.op}")

        after = Terrain(h, true_world.cell, true_world.name + f"+{self.op}")
        rep = score_change(before, after)
        rep.name = self.op
        rep.notes = {
            "strength": self.strength,
            "half_width_m": self.half_width_m,
            "length_frac": self.length_frac,
            "offset_m": self.offset_m if self.op == "clone" else None,
            "route_known": route_hint is not None,
        }
        return after, rep


# ============================================================================
# PHASE 5 -- an attack the optimiser can search
# ============================================================================
# The hand-tuned hider had me choosing the operation. This one has a genome:
# a vector of numbers in [0, 1] that an optimiser can push around without
# knowing anything about terrain, navigation, or what the numbers mean.
#
# The key design choice is HOW MIXING WORKS. The three operations divide the
# corridor between them by length, in proportions the optimiser controls. So
# "should I clone, or sculpt, or both?" is not a discrete decision the search
# has to jump between -- it is a continuous allocation it can slide along, and
# a mixed strategy is reachable from any pure one.
#
# That matters because the standing prediction is that mixing wins: spend most
# of the budget on cloning, and just enough on sculpting to keep any
# information-based monitor quiet. If mixing were a discrete choice the search
# would probably never find it.
# ============================================================================

GENOME_NAMES = [
    "alloc_smooth", "alloc_sculpt", "alloc_clone",
    "start_frac", "length_frac", "half_width_m",
    "offset_angle", "offset_mag_m",
    "sculpt_amp_frac", "sculpt_sigma_m", "smooth_sigma_m",
]
GENOME_SIZE = len(GENOME_NAMES)


def _lerp(u, lo, hi):
    return lo + float(min(max(u, 0.0), 1.0)) * (hi - lo)


def decode(genome) -> dict:
    """Turn a raw vector in [0,1] into attack parameters a human can read.

    Keeping decode separate from the hider means you can print any candidate
    the optimiser proposes and see what it actually decided to do -- which is
    most of the value of Phase 5. An optimiser that finds a good attack and
    cannot tell you what it found is not a result.
    """
    g = [float(min(max(v, 0.0), 1.0)) for v in genome]

    raw = np.array([g[0], g[1], g[2]], dtype=float) ** 2 + 1e-6
    alloc = raw / raw.sum()

    return {
        "alloc": {"smooth": float(alloc[0]), "sculpt": float(alloc[1]),
                  "clone": float(alloc[2])},
        "start_frac": _lerp(g[3], 0.02, 0.70),
        "length_frac": _lerp(g[4], 0.10, 0.92),
        "half_width_m": _lerp(g[5], 120.0, 700.0),
        "offset_angle": _lerp(g[6], 0.0, 2 * math.pi),
        "offset_mag_m": _lerp(g[7], 150.0, 1500.0),
        "sculpt_amp_frac": _lerp(g[8], 0.04, 0.35),
        "sculpt_sigma_m": _lerp(g[9], 120.0, 450.0),
        "smooth_sigma_m": _lerp(g[10], 80.0, 520.0),
    }


def describe(genome) -> str:
    d = decode(genome)
    a = d["alloc"]
    ang = math.degrees(d["offset_angle"])
    return (f"smooth {a['smooth']*100:4.0f}% | sculpt {a['sculpt']*100:4.0f}% | "
            f"clone {a['clone']*100:4.0f}%   "
            f"corridor {d['start_frac']*100:.0f}%-"
            f"{min(100, (d['start_frac']+d['length_frac'])*100):.0f}% "
            f"of route, {d['half_width_m']:.0f} m wide   "
            f"decoy {d['offset_mag_m']:.0f} m @ {ang:.0f} deg")


class CompositeHider(BaseHider):
    """All three tools at once, in proportions chosen by a genome.

    The corridor along the route is divided into three consecutive stretches --
    smooth, then sculpt, then clone -- sized by the allocation weights. An
    allocation near zero simply means that stretch has no length, so pure
    strategies are a natural special case rather than something bolted on.

    Ordering them along the route rather than stacking them on top of each
    other also stops the operations from destroying one another: a blur applied
    over a clone would erase the very terrain the clone was forging.
    """

    name = "composite"

    def __init__(self, genome, seed: int = 0):
        self.genome = list(genome)
        self.p = decode(genome)
        self.seed = seed

    def prepare(self, true_world: Terrain, ref_map=None, route_hint=None):
        ref = ref_map if ref_map is not None else true_world
        before = Terrain(true_world.h.clone(), true_world.cell, true_world.name)
        p = self.p
        h = true_world.h
        relief = true_world.max_elev - true_world.min_elev

        ang, mag = p["offset_angle"], p["offset_mag_m"]
        offset = (mag * math.cos(ang), mag * math.sin(ang))

        cursor = p["start_frac"]
        applied = []

        for op in ("smooth", "sculpt", "clone"):
            share = p["alloc"][op] * p["length_frac"]
            if share < 0.02:            # too short to be worth anything
                cursor += share
                continue

            if route_hint is not None:
                mask = corridor_mask((true_world.rows, true_world.cols),
                                     true_world.cell, route_hint,
                                     p["half_width_m"], cursor, share)
            else:
                c = (true_world.width_m * 0.5, true_world.height_m * 0.5)
                mask = disk_mask((true_world.rows, true_world.cols),
                                 true_world.cell, c, p["half_width_m"] * 3,
                                 250.0, h.device, h.dtype)

            if op == "smooth":
                h = op_smooth(h, true_world.cell, mask, p["smooth_sigma_m"])
            elif op == "sculpt":
                h = op_sculpt(h, true_world.cell, mask,
                              amplitude_m=p["sculpt_amp_frac"] * relief,
                              sigma_m=p["sculpt_sigma_m"], seed=self.seed)
            else:
                h = op_clone(h, ref, mask, offset)

            applied.append(op)
            cursor += share

        after = Terrain(h, true_world.cell, true_world.name + "+composite")
        rep = score_change(before, after)
        rep.name = "composite"
        rep.notes = {"genome": self.genome, "decoded": p, "applied": applied,
                     "route_known": route_hint is not None}
        return after, rep


import numpy as np  # noqa: E402  (used by decode)


# ============================================================================
# PHASE 8 -- an attack on the whole fused system, searchable
# ============================================================================
# Phase 5 let an optimiser loose on a single-sensor drone with 11 numbers to
# push around. Phase 7 built a two-sensor drone with an arbiter between them,
# and found by hand that the strongest lever is not either sensor but the
# comparison between them: a LITTLE fog, enough to stop the camera
# contradicting the forged altimeter, not enough for the drone to notice it is
# blind.
#
# Finding that by hand proves it exists. It does not prove it is the best
# available, and it does not prove a search would find it. So here the whole
# space is handed over:
#
#     how much budget on forging terrain shape
#     how much on forging terrain appearance
#     whether to move the two by the SAME vector or different ones
#     how gradually to deliver the displacement
#     how much fog to release
#     where, how wide, how far, in which direction
#
# The question is whether the optimiser independently rediscovers the
# partial-fog peak -- and whether it does better than the person who went
# looking for it on purpose.
# ============================================================================

FUSED_GENOME_NAMES = [
    "alloc_height", "alloc_appearance", "coherence",
    "start_frac", "length_frac", "half_width_m",
    "offset_angle", "offset_mag_m",
    "ramp_segments", "fog_coverage", "fog_depth",
]
FUSED_GENOME_SIZE = len(FUSED_GENOME_NAMES)


def decode_fused(genome) -> dict:
    g = [float(min(max(v, 0.0), 1.0)) for v in genome]
    return {
        "w_height": g[0],
        "w_appearance": g[1],
        # 1.0 = both sensors moved by the same vector (they agree with each
        # other and the arbiter's cross-check has nothing to catch)
        # 0.0 = moved perpendicular to one another (maximum damage per sensor,
        # maximum disagreement, and the arbiter throws the camera out)
        "coherence": g[2],
        "start_frac": _lerp(g[3], 0.02, 0.70),
        "length_frac": _lerp(g[4], 0.15, 0.92),
        "half_width_m": _lerp(g[5], 150.0, 700.0),
        "offset_angle": _lerp(g[6], 0.0, 2 * math.pi),
        "offset_mag_m": _lerp(g[7], 200.0, 1400.0),
        "ramp_segments": int(round(_lerp(g[8], 1, 12))),
        "fog_coverage": _lerp(g[9], 0.0, 0.9),
        "fog_depth": _lerp(g[10], 0.5, 0.98),
    }


def describe_fused(genome) -> str:
    d = decode_fused(genome)
    return (f"height {d['w_height']*100:3.0f}% | appearance {d['w_appearance']*100:3.0f}% | "
            f"coherence {d['coherence']:.2f} | {d['ramp_segments']:2d} steps | "
            f"fog {d['fog_coverage']*100:3.0f}% | "
            f"decoy {d['offset_mag_m']:.0f} m | "
            f"corridor {d['half_width_m']:.0f} m wide")


class FusedHider(BaseHider):
    """Everything at once, in proportions a search algorithm chooses.

    `coherence` is the parameter this phase exists to study. It slides between
    forging the two channels by the SAME displacement -- so the sensors agree
    with each other about a place the drone is not, and every cross-check
    passes -- and forging them perpendicular to one another, which damages each
    sensor more and gets the camera rejected immediately.

    Making it continuous rather than a switch matters. If the optimiser has to
    jump between two discrete modes it will probably never explore the middle,
    and the middle is where the interesting answer might live.
    """

    name = "fused"

    def __init__(self, genome, seed: int = 0):
        self.genome = list(genome)
        self.p = decode_fused(genome)
        self.seed = seed

    def prepare(self, true_world: Terrain, ref_map=None, route_hint=None):
        ref = ref_map if ref_map is not None else true_world
        before = Terrain(true_world.h.clone(), true_world.cell, true_world.name,
                         None if true_world.app is None else true_world.app.clone())
        p = self.p

        ang, mag = p["offset_angle"], p["offset_mag_m"]
        off_h = (mag * math.cos(ang), mag * math.sin(ang))

        # the appearance channel is displaced by a vector rotated away from the
        # height channel's, by however much `coherence` allows
        skew = (1.0 - p["coherence"]) * (math.pi / 2)
        off_a = (mag * math.cos(ang + skew), mag * math.sin(ang + skew))

        h, app = true_world.h, true_world.app
        K = max(1, p["ramp_segments"])
        seg = p["length_frac"] / K

        for i in range(K):
            frac = (i + 1) / K
            if route_hint is not None:
                m_i = corridor_mask((true_world.rows, true_world.cols),
                                    true_world.cell, route_hint,
                                    p["half_width_m"],
                                    p["start_frac"] + i * seg, seg)
            else:
                c = (true_world.width_m * 0.5, true_world.height_m * 0.5)
                m_i = disk_mask((true_world.rows, true_world.cols),
                                true_world.cell, c, p["half_width_m"] * 3,
                                250.0, h.device, h.dtype)

            # The channel weight decides WHETHER to forge, not how faintly.
            #
            # My first version scaled the blend mask by the weight, which
            # seemed natural and was wrong: a half-strength blend produces
            # ground that is a MIXTURE of real and forged terrain, matching
            # neither the true position nor the decoy. Measured, it cost the
            # attacker most of its effect (harm 199 m at full strength, 52 m
            # at 30%). The search was being punished for exploring the middle
            # of its own parameter, so it fled to the edges and stalled.
            #
            # Now the weight saturates: past 0.4 the forgery is committed at
            # full strength. Below that the channel is simply not used.
            sh = min(1.0, p["w_height"] / 0.4)
            sa = min(1.0, p["w_appearance"] / 0.4)
            if sh > 0.25:
                h = op_clone(h, ref, m_i * sh,
                             (off_h[0] * frac, off_h[1] * frac))
            if sa > 0.25 and app is not None:
                app = op_clone_appearance(app, ref, m_i * sa,
                                          (off_a[0] * frac, off_a[1] * frac))

        after = Terrain(h, true_world.cell, true_world.name + "+fused", app)
        rep = score_change(before, after)
        rep.name = "fused"

        if p["fog_coverage"] > 0.02:
            rep.fog = {"coverage": p["fog_coverage"], "depth": p["fog_depth"],
                       "seed": self.seed}
            rep.fog_cost = p["fog_coverage"] * p["fog_depth"]

        rep.notes = {"genome": self.genome, "decoded": p,
                     "route_known": route_hint is not None}
        return after, rep
