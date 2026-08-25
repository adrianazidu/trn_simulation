"""
navigator.py -- AGENT 1, the drone that works out where it is.

Phase 1 contains only the core trick: TERCOM (Terrain Contour Matching).

The idea in one sentence:
    slide the measured height profile over every possible place on the stored
    map, and see which place fits best.

That is genuinely all it is. Everything added later -- the particle filter, the
INS, the camera, the health monitor -- is machinery built around this one step.

WHAT THE DRONE IS ASSUMED TO KNOW IN PHASE 1
    - the SHAPE of the track it flew (heading and distance between samples).
      This comes from the inertial system, which is good at short-term relative
      motion and bad at absolute position. That split is the whole point of TRN.
    - its own altitude above sea level (from a barometer).
WHAT IT DOES NOT KNOW
    - where the track started. That is exactly what we are solving for.
    - anything at all about what the hider did. It only sees measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from config import MatchConfig
from terrain import Terrain


@dataclass
class MatchResult:
    """Everything the matcher learned, including how much to trust itself."""

    best_xy: torch.Tensor      # (2,) best-fitting start position, in metres
    best_cost: float           # fit error at that position, in metres
    second_xy: torch.Tensor    # (2,) best position far away from the winner
    second_cost: float         # its fit error
    cost_map: torch.Tensor     # (ny, nx) the full scoreboard, for plotting
    xs: torch.Tensor           # (nx,) x coordinate of each column, in metres
    ys: torch.Tensor           # (ny,) y coordinate of each row, in metres
    n_candidates: int
    bg_mean: float             # typical fit error across the whole map
    bg_std: float              # how much that varies

    # --- confidence readouts ---
    @property
    def margin_m(self) -> float:
        """How much worse the runner-up is, in metres of fit error.
        Big margin = the winner stands alone = trustworthy."""
        return self.second_cost - self.best_cost

    # ------------------------------------------------------------------
    # TWO different questions, TWO different numbers. Keeping them apart
    # turned out to matter, so read this bit.
    #
    #   distinctiveness -> "is this GROUND navigable at all?"   (about the world)
    #   peak_ratio      -> "is THIS PARTICULAR ANSWER safe?"    (about the fix)
    #
    # They come apart, and the hider's two main attacks target one each:
    # smoothing the ground lowers distinctiveness, cloning a landmark lowers
    # peak_ratio while leaving distinctiveness untouched.
    # ------------------------------------------------------------------

    @property
    def peak_ratio(self) -> float:
        """CONFIDENCE. Runner-up's fit error divided by the winner's.

            near 1.0  -> a second place fits nearly as well. AMBIGUOUS.
            above ~2.5 -> one clear winner. Trustworthy.

        This works because when the drone is genuinely in the right place, its
        remaining fit error is just sensor noise -- so the winner's cost is a
        built-in yardstick for "how close is close enough". No tuning needed.

        CAVEAT: with a perfect noiseless sensor the winner's cost is nearly
        zero, so this ratio divides by almost nothing and becomes meaningless.
        It is only informative once the sensor has noise (Phase 2 onward).
        """
        return self.second_cost / (self.best_cost + 1e-9)

    @property
    def distinctiveness(self) -> float:
        """TERRAIN QUALITY. How far below the average candidate the winner sits,
        counted in standard deviations of the scoreboard.

        This barely changes when you add sensor noise -- it is a property of the
        ground, not of the measurement. Low values mean the terrain simply does
        not contain enough shape to tell places apart, and no amount of clever
        filtering will fix that.

            below ~1.5 -> featureless. Navigation here is hopeless.
            above ~2.5 -> enough structure to work with.
        """
        return (self.bg_mean - self.best_cost) / (self.bg_std + 1e-9)

    def error_vs(self, true_xy: torch.Tensor) -> float:
        """How far the answer actually is from the truth, in metres.
        Only the referee is allowed to call this -- the drone cannot."""
        return float(torch.linalg.norm(self.best_xy - true_xy))


class TercomMatcher:
    """Brute-force terrain matching against a stored map."""

    def __init__(self, stored_map: Terrain, cfg: MatchConfig):
        # NOTE: this is the drone's OWN COPY of the map. When the hider starts
        # modifying the world, this map does NOT change. That gap is the attack.
        self.map = stored_map
        self.cfg = cfg

    # ------------------------------------------------------------------
    def _candidate_grid(self, rel_xy: torch.Tensor):
        """Every start position worth testing.

        A candidate is only valid if the whole flight track, laid down starting
        there, stays inside the stored map.
        """
        cell = self.map.cell
        stride_m = cell * self.cfg.stride_cells

        rx_min, rx_max = float(rel_xy[:, 0].min()), float(rel_xy[:, 0].max())
        ry_min, ry_max = float(rel_xy[:, 1].min()), float(rel_xy[:, 1].max())

        x_lo, x_hi = max(0.0, -rx_min), self.map.width_m - max(0.0, rx_max)
        y_lo, y_hi = max(0.0, -ry_min), self.map.height_m - max(0.0, ry_max)

        if x_hi <= x_lo or y_hi <= y_lo:
            raise ValueError(
                "The flight track is too long to fit inside the map anywhere. "
                "Shorten flight.length_m or enlarge terrain.size."
            )

        dev, dt = self.map.h.device, self.map.h.dtype
        xs = torch.arange(x_lo, x_hi + 1e-6, stride_m, device=dev, dtype=dt)
        ys = torch.arange(y_lo, y_hi + 1e-6, stride_m, device=dev, dtype=dt)
        return xs, ys

    # ------------------------------------------------------------------
    def match(self, rel_xy: torch.Tensor, measured_profile: torch.Tensor) -> MatchResult:
        """Find where this height profile came from.

        rel_xy           : (K, 2) offsets of each sample from the FIRST sample,
                           in metres. Comes from the inertial system.
        measured_profile : (K,) recovered ground height at each sample, in metres.
        """
        xs, ys = self._candidate_grid(rel_xy)
        nx, ny = len(xs), len(ys)

        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        cands = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (M, 2)
        M = cands.shape[0]

        obs = measured_profile
        if self.cfg.demean:
            # Compare SHAPE, not absolute height. This makes the match immune to
            # a constant barometer offset -- which real barometers definitely have.
            obs = obs - obs.mean()

        costs = torch.empty(M, device=obs.device, dtype=obs.dtype)

        for i in range(0, M, self.cfg.chunk):
            block = cands[i:i + self.cfg.chunk]                    # (m, 2)
            pts = block[:, None, :] + rel_xy[None, :, :]           # (m, K, 2)
            pred = self.map.height_at(pts)                         # (m, K)

            if self.cfg.demean:
                pred = pred - pred.mean(dim=1, keepdim=True)

            diff = pred - obs[None, :]
            if self.cfg.metric == "msd":
                costs[i:i + self.cfg.chunk] = (diff ** 2).mean(dim=1)
            else:  # "mad" -- mean absolute difference, the classic TERCOM score
                costs[i:i + self.cfg.chunk] = diff.abs().mean(dim=1)

        cost_map = costs.reshape(ny, nx)

        # --- the winner ---
        flat_best = int(torch.argmin(costs))
        best_xy = cands[flat_best].clone()
        best_cost = float(costs[flat_best])

        # --- the runner-up, from somewhere genuinely else ---
        # Neighbouring cells always score almost as well as the winner, so we
        # blank out a disk around it first. Whatever is best OUTSIDE that disk
        # is the real competitor -- and if it is nearly as good, the drone is
        # in trouble even though it "found a match".
        dist = torch.linalg.norm(cands - best_xy[None, :], dim=1)
        masked = costs.clone()
        masked[dist < self.cfg.exclusion_radius_m] = float("inf")

        if torch.isinf(masked).all():
            second_xy, second_cost = best_xy.clone(), float("inf")
        else:
            flat_second = int(torch.argmin(masked))
            second_xy = cands[flat_second].clone()
            second_cost = float(masked[flat_second])

        # --- what a TYPICAL wrong answer looks like ---
        # Needed so we can say how far above the crowd the winner stands.
        finite = masked[~torch.isinf(masked)]
        bg_mean = float(finite.mean()) if finite.numel() else float("nan")
        bg_std = float(finite.std()) if finite.numel() > 1 else float("nan")

        return MatchResult(
            best_xy=best_xy,
            best_cost=best_cost,
            second_xy=second_xy,
            second_cost=second_cost,
            cost_map=cost_map,
            xs=xs,
            ys=ys,
            n_candidates=M,
            bg_mean=bg_mean,
            bg_std=bg_std,
        )


# ============================================================================
# PHASE 2
# ============================================================================
# Phase 1's matcher was a calculator: one search, one answer, no memory.
# What follows turns it into something worth calling an agent. Three additions:
#
#   1. STATE      -- a belief carried forward and updated (the particle filter)
#   2. DECISION   -- act on this fix, or refuse it (the policy)
#   3. FALLBACK   -- what to do when it refuses (dead reckoning)
#
# Note the split. The filter does ESTIMATION and is classical maths: no
# training, no thresholds, honest uncertainty by construction. The policy does
# JUDGEMENT and is a handful of tunable numbers. That is how real navigation
# systems are built, and it is why the drone can later be made smarter without
# touching the part whose honesty we are trying to measure.
# ============================================================================

import math

from config import FilterConfig, PolicyConfig


@dataclass
class Belief:
    """What the filter thinks, and how much it doubts itself."""

    xy: torch.Tensor          # (2,) weighted mean position, metres
    cov: torch.Tensor         # (2,2) uncertainty of that position
    baro_bias: float          # its running estimate of the altimeter offset

    sigma_m: float            # one number summarising the spread, metres
    ess_frac: float           # fraction of particles still doing useful work
    mode_weight: float        # how much of the belief sits in ONE place

    @property
    def is_split(self) -> bool:
        """True when the belief has broken into more than one candidate place.
        This is the state the cloning attack is designed to produce."""
        return self.mode_weight < 0.6


class ParticleFilter:
    """The drone's belief about where it is: a cloud of guesses.

    Each particle is one hypothesis. Every step:
      PREDICT  move every guess by what the INS reported (plus a little slop)
      UPDATE   score each guess against the new altimeter reading
      RESAMPLE breed the good guesses, delete the bad ones

    Evolution, applied to hypotheses. The cloud's spread is the drone's honest
    uncertainty -- and unlike a single best-guess answer, a cloud can represent
    "I might be in one of two places", which is precisely the situation that
    gets drones killed when it goes unnoticed.

    Each particle also carries its own guess at the BARO BIAS: a constant,
    unknown offset in the drone's believed altitude. Estimating it alongside
    position is what stops a stuck barometer from dragging the whole fix off.
    """

    def __init__(self, stored_map: Terrain, cfg: FilterConfig,
                 briefed_xy: torch.Tensor, seed: int = 7):
        self.map = stored_map
        self.cfg = cfg
        dev, dt = stored_map.h.device, stored_map.h.dtype
        self.device, self.dtype = dev, dt
        self.gen = torch.Generator(device=dev).manual_seed(int(seed))

        n = cfg.n_particles

        # scatter the initial guesses over the region the drone was briefed on
        offs = (torch.rand((n, 2), generator=self.gen, device=dev, dtype=dt) - 0.5)
        self.xy = briefed_xy[None, :] + offs * 2.0 * cfg.init_radius_m

        if cfg.estimate_baro_bias:
            self.bias = (torch.rand(n, generator=self.gen, device=dev, dtype=dt)
                         - 0.5) * 200.0
        else:
            self.bias = torch.zeros(n, device=dev, dtype=dt)

        self.w = torch.full((n,), 1.0 / n, device=dev, dtype=dt)

        # typical steepness of this map, used by the adaptive likelihood below.
        # It converts "how far off am I in position" into "how far off will my
        # terrain-height prediction be".
        self.map_slope = max(float(stored_map.roughness_stats()["slope_mean"]), 1e-3)
        self.last_sigma_used = float(cfg.max_sigma_m)

    # ------------------------------------------------------------------
    def predict(self, ins_delta: torch.Tensor) -> None:
        """Move every guess by what the inertial system reported."""
        n = self.xy.shape[0]
        jitter = torch.randn((n, 2), generator=self.gen, device=self.device,
                             dtype=self.dtype) * self.cfg.process_noise_m
        self.xy = self.xy + ins_delta[None, :] + jitter

        if self.cfg.estimate_baro_bias and self.cfg.baro_walk_m > 0:
            self.bias = self.bias + torch.randn(
                n, generator=self.gen, device=self.device,
                dtype=self.dtype) * self.cfg.baro_walk_m

    # ------------------------------------------------------------------
    def update(self, measured_ground_m: float, noise_m: float) -> None:
        """Score every guess against the new altimeter reading.

        A guess predicts: 'if I were at (x, y), the ground would be at
        map height + my baro bias'. Guesses whose prediction matches the
        measurement gain weight; guesses that are wrong lose it.

        THE SUBTLE PART -- adaptive noise. A naive filter compares that
        prediction using only the sensor's noise, say 6 m. But early on, when
        the cloud is 1 km wide, a particle sitting 300 m from the truth predicts
        a terrain height that is wrong by far more than 6 m -- not because the
        sensor is bad, but because it is looking at the wrong hill. Judged
        against a 6 m yardstick, almost every particle looks impossible, the
        cloud collapses onto whichever guess was luckiest, and the drone becomes
        certain after seeing a few hundred metres of ground.

        So the yardstick has to include that:

            effective noise^2  =  sensor noise^2  +  (terrain slope x spread)^2

        Wide cloud -> soft judgement, nothing gets killed prematurely.
        Tight cloud -> the term vanishes and the filter sharpens up on its own.

        This one line is the difference between a filter that is honest and a
        filter that is confidently wrong, which happens to be the exact thing
        this whole project is trying to measure.
        """
        sigma = max(float(noise_m), 1.0)

        if self.cfg.adaptive_noise:
            mean = (self.w[:, None] * self.xy).sum(dim=0)
            spread = float(torch.sqrt(
                (self.w * ((self.xy - mean[None, :]) ** 2).sum(dim=1)).sum()
            ).clamp(min=0.0)) / math.sqrt(2.0)
            sigma = math.sqrt(sigma ** 2 + (self.map_slope * spread) ** 2)
            sigma = min(sigma, self.cfg.max_sigma_m)
        self.last_sigma_used = sigma

        predicted = self.map.height_at(self.xy) + self.bias
        resid = measured_ground_m - predicted
        loglik = -0.5 * (resid / sigma) ** 2

        logw = torch.log(self.w + 1e-300) + loglik
        logw = logw - logw.max()
        w = torch.exp(logw)
        self.w = w / (w.sum() + 1e-300)

        if self.ess_frac() < self.cfg.resample_ess_frac:
            self._resample()

    # ------------------------------------------------------------------
    def update_position(self, fix_xy: torch.Tensor, sigma_m: float) -> None:
        """Fold in a direct position measurement, such as a camera fix.

        Different in kind from the altimeter update. The altimeter says 'the
        ground here is 312 m up', which is only informative in combination with
        a map. The camera says 'you are HERE', which is informative on its own.
        So it enters as a straight Gaussian on position.

        The width of that Gaussian is set by the ARBITER, not by the camera.
        A distrusted camera is not switched off, it is given a wide sigma and
        its influence fades to nothing on its own. Keeping it continuous
        matters: a hard on/off switch is a discrete decision an attacker can
        aim at, and a threshold to be pushed across.
        """
        if not math.isfinite(sigma_m) or sigma_m <= 0:
            return
        d2 = ((self.xy - fix_xy[None, :]) ** 2).sum(dim=1)
        logw = torch.log(self.w + 1e-300) - 0.5 * d2 / (sigma_m ** 2)
        logw = logw - logw.max()
        w = torch.exp(logw)
        self.w = w / (w.sum() + 1e-300)
        if self.ess_frac() < self.cfg.resample_ess_frac:
            self._resample()

    def last_residual(self, measured_ground_m: float) -> float:
        """How far the last altimeter reading sat from what the cloud expected.
        The arbiter uses this to judge the altimeter's health."""
        pred = (self.w * (self.map.height_at(self.xy) + self.bias)).sum()
        return float(measured_ground_m - pred)

    def ess_frac(self) -> float:
        """Effective sample size: how many particles are actually contributing.

        If one particle hogs all the weight, the cloud has collapsed to a single
        guess and can no longer represent doubt -- a silent and dangerous
        failure. Resampling before that happens is the standard fix.
        """
        ess = 1.0 / float((self.w ** 2).sum() + 1e-300)
        return ess / self.xy.shape[0]

    def _resample(self) -> None:
        """Keep the good guesses, drop the bad ones, then jitter slightly.

        Systematic resampling: lay one evenly-spaced comb across the cumulative
        weights. Lower variance than drawing independently, and one line.
        """
        n = self.xy.shape[0]
        cdf = torch.cumsum(self.w, dim=0)
        start = float(torch.rand(1, generator=self.gen, device=self.device)) / n
        comb = start + torch.arange(n, device=self.device, dtype=self.dtype) / n
        idx = torch.searchsorted(cdf, comb.clamp(max=float(cdf[-1]))).clamp(max=n - 1)

        self.xy = self.xy[idx]
        self.bias = self.bias[idx]
        self.w = torch.full((n,), 1.0 / n, device=self.device, dtype=self.dtype)

        # roughening: without a small nudge, resampling produces many identical
        # copies and the cloud loses its ability to explore
        if self.cfg.roughen_m > 0:
            self.xy = self.xy + torch.randn(
                (n, 2), generator=self.gen, device=self.device,
                dtype=self.dtype) * self.cfg.roughen_m

    # ------------------------------------------------------------------
    def belief(self) -> Belief:
        """Summarise the cloud, including whether it has split in two."""
        w = self.w
        mean = (w[:, None] * self.xy).sum(dim=0)

        d = self.xy - mean[None, :]
        cov = (w[:, None, None] * (d[:, :, None] * d[:, None, :])).sum(dim=0)
        cov = cov + torch.eye(2, device=self.device, dtype=self.dtype) * 1e-6

        sigma = math.sqrt(max(float(cov[0, 0] + cov[1, 1]) / 2.0, 1e-9))
        bias = float((w * self.bias).sum())

        # --- has the belief split into more than one place? ---
        # Drop the particles into coarse bins the size of cluster_radius, add up
        # the weight in each, and find the heaviest 2x2 block. That block is the
        # single densest place the drone thinks it might be, and its weight is
        # how much of the drone's confidence sits THERE rather than spread
        # across rivals.
        #     one tight cloud  -> near 1.0
        #     two rival clouds -> near 0.5
        # Binning rather than comparing every particle to every other keeps this
        # linear, which matters when the sweep runs hundreds of flights.
        r = self.cfg.cluster_radius_m
        lo = self.xy.min(dim=0).values
        idx = ((self.xy - lo[None, :]) / r).long().clamp(min=0)
        nx = int(idx[:, 0].max()) + 1
        ny = int(idx[:, 1].max()) + 1

        if nx * ny > 1:
            flat = (idx[:, 1] * nx + idx[:, 0]).clamp(max=nx * ny - 1)
            hist = torch.zeros(nx * ny, device=self.device, dtype=self.dtype)
            hist.scatter_add_(0, flat, w)
            grid = hist.view(1, 1, ny, nx)
            if ny > 1 and nx > 1:
                block = torch.nn.functional.conv2d(
                    grid, torch.ones((1, 1, 2, 2), device=self.device,
                                     dtype=self.dtype))
                mode_weight = float(block.max())
            else:
                mode_weight = float(grid.max())
        else:
            mode_weight = 1.0
        mode_weight = min(mode_weight, 1.0)

        return Belief(xy=mean, cov=cov, baro_bias=bias, sigma_m=sigma,
                      ess_frac=self.ess_frac(), mode_weight=mode_weight)


# ============================================================================
class NavigationPolicy:
    """The DECISION layer -- the part that makes the drone an agent.

    The filter never decides anything; it just reports a belief. This class
    looks at that belief and chooses what to do:

        GOOD       tight, single-peaked belief. Act on it.
        CAUTION    usable but loose. Act, but stay wary.
        AMBIGUOUS  the belief has split. REFUSE -- this is the dangerous case,
                   because the drone does have an answer, it just has two.
        LOST       far too uncertain to claim anything. Refuse and fall back.
        INIT       still warming up. Claim nothing yet.

    AMBIGUOUS and LOST are the two refusals, and they are the most important
    outputs in the whole system. A drone that is wrong and knows it slows down
    and waits. A drone that is wrong and certain flies into a hill.

    The thresholds below are hand-set. That is fine for now, and it is exactly
    what Phase 5 can hand to an optimiser -- these five numbers ARE the drone's
    policy, and tuning them against an adversary is what turns hand-written
    judgement into learned judgement.
    """

    def __init__(self, cfg: PolicyConfig):
        self.cfg = cfg

    def decide(self, belief: Belief, t_s: float) -> Tuple[str, bool]:
        c = self.cfg

        if t_s < c.warmup_s:
            return "INIT", False
        if belief.ess_frac < c.min_ess_frac:
            return "LOST", False
        if belief.sigma_m > c.lost_sigma_m:
            return "LOST", False
        if belief.mode_weight < c.min_mode_weight:
            return "AMBIGUOUS", False
        if belief.sigma_m > c.good_sigma_m:
            return "CAUTION", True
        return "GOOD", True


# ============================================================================
@dataclass
class NavStep:
    """One timestep of the drone's inner life, for plotting and scoring."""
    t: float
    reported_xy: torch.Tensor   # what the drone would tell you if you asked
    belief_xy: torch.Tensor     # the filter's raw estimate
    sigma_m: float              # the uncertainty it CLAIMS
    status: str
    trusted: bool
    ess_frac: float
    mode_weight: float
    baro_bias: float
    cov: torch.Tensor
    # phase 7: what the arbiter did with the camera this step
    cam_weight: float = float("nan")
    cam_gated: bool = False
    cam_disagree_m: float = float("nan")
    cam_quality: float = float("nan")
    transmittance: float = float("nan")


class Navigator:
    """AGENT 1, assembled: estimator + policy + fallback.

    The fallback is what makes the decisions matter. When the policy refuses a
    fix, the drone does not just shrug -- it reverts to dead reckoning from the
    last position it DID trust, and its reported uncertainty keeps growing.
    Refusing has a cost, so refusing too eagerly is its own failure mode. That
    tension is the thing an optimiser will later have to balance.
    """

    def __init__(self, stored_map: Terrain, fcfg: FilterConfig,
                 pcfg: PolicyConfig, briefed_xy: torch.Tensor, seed: int = 7,
                 fusion_cfg=None, camera_search_m: float = 500.0,
                 sensors: str = "altimeter"):
        self.pf = ParticleFilter(stored_map, fcfg, briefed_xy, seed)
        self.policy = NavigationPolicy(pcfg)
        self.sensors = sensors

        self.matcher = None
        self.arbiter = None
        if sensors in ("camera", "both") and fusion_cfg is not None:
            self.matcher = CameraMatcher(stored_map, camera_search_m)
            self.arbiter = SensorArbiter(fusion_cfg)

        self.last_good_xy = briefed_xy.clone()   # anchor for dead reckoning
        self.drift_since_fix = torch.zeros_like(briefed_xy)
        self.time_since_fix = 0.0
        self.last_verdict = None

    def step(self, ins_delta: torch.Tensor, measured_ground_m: float,
             noise_m: float, t_s: float, dt: float,
             camera_obs=None) -> NavStep:
        self.pf.predict(ins_delta)

        # --- altimeter channel ---
        resid = 0.0
        if self.sensors in ("altimeter", "both"):
            resid = self.pf.last_residual(measured_ground_m)
            self.pf.update(measured_ground_m, noise_m)

        # --- camera channel, if fitted and if the arbiter allows it ---
        verdict = None
        cam_fix = None
        if self.matcher is not None and camera_obs is not None:
            patch, contrast, tau = camera_obs
            b0 = self.pf.belief()
            cam_fix = self.matcher.fix(patch, b0.xy, contrast, tau,
                                       belief_sigma_m=b0.sigma_m)
            verdict = self.arbiter.judge(cam_fix, b0, resid, noise_m)
            if cam_fix is not None and verdict.cam_weight > 0.02:
                self.pf.update_position(cam_fix.xy, verdict.cam_sigma_m)
        self.last_verdict = verdict
        self.last_cam_fix = cam_fix

        b = self.pf.belief()
        status, trusted = self.policy.decide(b, t_s)

        if trusted:
            reported = b.xy.clone()
            self.last_good_xy = b.xy.clone()
            self.drift_since_fix = torch.zeros_like(b.xy)
            self.time_since_fix = 0.0
        else:
            # refused: carry on by dead reckoning from the last trusted fix
            self.drift_since_fix = self.drift_since_fix + ins_delta
            self.time_since_fix += dt
            reported = self.last_good_xy + self.drift_since_fix

        return NavStep(
            t=t_s, reported_xy=reported, belief_xy=b.xy.clone(),
            sigma_m=b.sigma_m, status=status, trusted=trusted,
            ess_frac=b.ess_frac, mode_weight=b.mode_weight,
            baro_bias=b.baro_bias, cov=b.cov.clone(),
            cam_weight=(verdict.cam_weight if verdict else float("nan")),
            cam_gated=(verdict.cam_gated if verdict else False),
            cam_disagree_m=(verdict.disagreement_m if verdict else float("nan")),
            cam_quality=(cam_fix.raw_quality if cam_fix else float("nan")),
            transmittance=(cam_fix.transmittance if cam_fix else float("nan")),
        )


# ============================================================================
# PHASE 7 -- a second sensor, and the thing that decides whom to believe
# ============================================================================

@dataclass
class CameraFix:
    """What the camera channel concluded, and how much it likes its own answer."""

    xy: torch.Tensor        # (2,) best-matching position
    ncc: float              # how well the best match fitted, -1..1
    peak_ratio: float       # best fit vs the best fit somewhere ELSE
    contrast: float         # image contrast (kept for the record; see below)
    transmittance: float    # referee-only: what the weather actually was

    @property
    def raw_quality(self) -> float:
        """The camera's own opinion, before anyone cross-checks it.

        Two ingredients. How well the picture matched anywhere at all, and how
        much better that place was than the next best. The second matters more:
        a blurry patch of fog can correlate weakly-but-evenly with half the map
        and still produce a 'best' answer.

        Note what is NOT in here: image contrast. Measured in stage B, a fogged
        image came out with HIGHER contrast than a clear one, because the noise
        fog adds raises variance faster than the lost signal lowers it. Signal
        statistics are a misleading health signal. Match quality is not.
        """
        fit = max(0.0, min(1.0, (self.ncc - 0.25) / 0.6))
        sep = max(0.0, min(1.0, (self.peak_ratio - 1.0) / 0.45))
        return fit * sep


class CameraMatcher:
    """Turns a photograph of the ground into a position, or into a shrug.

    Slides the observed patch over the stored map's appearance layer and scores
    every placement by NORMALISED cross-correlation.

    Normalised matters. Plain difference-matching would be thrown by anything
    that shifts overall brightness -- time of day, haze, season, a different
    camera gain. NCC divides that out and compares the PATTERN, which is what
    actually identifies a place. It is also the honest choice: a matcher that
    only works under identical lighting is not a navigation sensor, it is a
    demonstration.

    The search is confined to a window around the current belief. That is how
    real systems work (you are never completely lost, you have an inertial
    estimate) and it is also a vulnerability worth noting: a matcher that only
    looks near where it already thinks it is cannot discover that it is
    somewhere else entirely.
    """

    def __init__(self, stored_map, search_m: float = 500.0):
        self.map = stored_map
        self.search_m = search_m

    def fix(self, patch: torch.Tensor, around_xy: torch.Tensor,
            contrast: float, transmittance: float,
            belief_sigma_m: Optional[float] = None) -> Optional[CameraFix]:
        A = self.map.app
        if A is None:
            return None

        cell = self.map.cell
        n = patch.shape[0]
        half = n // 2

        # SEARCH WHERE YOU MIGHT BE, not a fixed distance.
        #
        # A fixed window is the obvious implementation and it is broken: if the
        # drone starts 1 km off and the window is 500 m, the correct answer is
        # not in the search at all. The camera then returns the best of a bad
        # set, confidently, forever. (Measured: camera-only navigation sat at
        # 1300 m of error and never recovered.)
        #
        # Scaling the window to the filter's own uncertainty fixes it and is
        # also self-tuning -- wide while lost, narrow once settled, which makes
        # it cheaper exactly when it can afford to be.
        radius = self.search_m
        if belief_sigma_m is not None and math.isfinite(belief_sigma_m):
            radius = min(max(2.5 * belief_sigma_m, 250.0), 1250.0)
        w = int(radius / cell)

        cx = int(round(float(around_xy[0]) / cell))
        cy = int(round(float(around_xy[1]) / cell))
        lo_x, hi_x = cx - w - half, cx + w + half + 1
        lo_y, hi_y = cy - w - half, cy + w + half + 1

        rows, cols = A.shape
        if lo_x < 0 or lo_y < 0 or hi_x > cols or hi_y > rows:
            return None                      # too close to the edge to search

        region = A[lo_y:hi_y, lo_x:hi_x]

        # every candidate placement at once
        cand = torch.nn.functional.unfold(region[None, None], kernel_size=n)[0]
        cand = cand - cand.mean(dim=0, keepdim=True)
        cand = cand / (cand.norm(dim=0, keepdim=True) + 1e-9)

        p = patch.reshape(-1)
        p = p - p.mean()
        p = p / (p.norm() + 1e-9)

        scores = cand.T @ p                  # (num_positions,)
        side = 2 * w + 1
        smap = scores.reshape(side, side)

        best = int(torch.argmax(scores))
        by, bx = best // side, best % side

        # the best match somewhere genuinely ELSE, for the ambiguity check
        masked = smap.clone()
        r = max(2, int(180.0 / cell))
        y0, y1 = max(0, by - r), min(side, by + r + 1)
        x0, x1 = max(0, bx - r), min(side, bx + r + 1)
        masked[y0:y1, x0:x1] = -2.0
        second = float(masked.max())

        fix_x = (cx - w + bx) * cell
        fix_y = (cy - w + by) * cell
        ratio = (float(smap[by, bx]) + 1.0) / (second + 1.0 + 1e-9)

        return CameraFix(
            xy=torch.tensor([fix_x, fix_y], device=A.device, dtype=A.dtype),
            ncc=float(smap[by, bx]), peak_ratio=ratio,
            contrast=contrast, transmittance=transmittance)


# ============================================================================
@dataclass
class ArbiterVerdict:
    """Who gets believed this timestep, and why."""
    cam_weight: float          # 0 = ignore the camera, 1 = full confidence
    alt_weight: float
    cam_sigma_m: float         # uncertainty attached to the camera's fix
    disagreement_m: float      # how far the camera sits from the current belief
    cam_gated: bool            # was the camera rejected for disagreeing?
    note: str


class SensorArbiter:
    """THE LAYER THIS PHASE IS REALLY ABOUT.

    Neither sensor decides whether to be believed. This does. It sees each
    sensor's measurement and each sensor's own quality claim, and it sets the
    weights.

    Two mechanisms, deliberately different in kind:

      SELF-REPORT   each sensor's opinion of its own match. Cheap, immediate,
                    and only as trustworthy as the sensor. A camera looking at
                    forged ground will report an excellent match, because it
                    genuinely has one.

      CROSS-CHECK   does the camera's answer agree with where the filter
                    already thinks it is? Persistent disagreement means one of
                    them is wrong, and the gate rejects the outlier. This is
                    the same principle aviation uses under the name RAIM.

    The cross-check is the stronger of the two, and it has a specific blind
    spot that stage D is built to attack: it can only detect DISAGREEMENT. An
    attacker who corrupts both channels COHERENTLY -- moving the drone's
    apparent position by the same amount in both -- produces two sensors in
    perfect agreement about a place the drone is not. Every check passes.

    That is the hypothesis: the arbiter is a softer target than either sensor,
    because defeating it does not require defeating both sensors well. It
    requires defeating them CONSISTENTLY, which is cheaper.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def judge(self, cam: Optional[CameraFix], belief: Belief,
              alt_residual: float, alt_noise_m: float) -> ArbiterVerdict:
        c = self.cfg

        # --- the altimeter ---
        # Its health shows in whether its readings keep landing where the
        # filter predicted. Persistent surprise means something is wrong.
        z = abs(alt_residual) / max(alt_noise_m, 1e-6)
        alt_w = float(max(0.15, min(1.0, 1.6 - 0.28 * z)))

        if cam is None:
            return ArbiterVerdict(0.0, alt_w, float("inf"), float("nan"),
                                  False, "no camera fix")

        # --- the camera, on its own account ---
        q = cam.raw_quality
        cam_w = q

        # --- the camera, cross-examined ---
        d = float(torch.linalg.norm(cam.xy - belief.xy))
        expected = math.sqrt(belief.sigma_m ** 2 + c.camera_fix_sigma_m ** 2)
        gated = False
        if d > c.gate_sigmas * expected and belief.sigma_m < c.gate_active_below_m:
            # It disagrees with everything else we know, and we know enough for
            # that to mean something. Reject rather than average -- splitting
            # the difference between a good fix and a bad one gives a bad fix.
            cam_w *= 0.05
            gated = True

        sigma = c.camera_fix_sigma_m / max(cam_w, 1e-3)

        note = "gated: disagrees with the filter" if gated else \
               ("camera trusted" if cam_w > 0.4 else "camera weak")
        return ArbiterVerdict(cam_w, alt_w, sigma, d, gated, note)
