"""
arena.py -- the referee.

Sets up a fight, runs it, and scores it. Neither agent talks to the other
directly; everything passes through here. That is what stops the drone from
accidentally peeking at the hider's answers.

Phase 1 flow:
    build terrain  ->  hider prepares (does nothing yet)  ->  fly a straight
    line  ->  altimeter reads the ground  ->  navigator matches  ->  score
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from config import Config
from hider import BaseHider, HiderReport, NullHider
from navigator import MatchResult, TercomMatcher
from sensors import RadarAltimeter
from terrain import Terrain, build as build_terrain


# ----------------------------------------------------------------------------
def build_track(cfg: Config, device: str, dtype: torch.dtype):
    """Where the drone actually goes.

    Phase 1: a straight line. Deliberately fixed -- while debugging you do not
    want both the flight path and the navigation changing between runs, or you
    cannot tell which one caused what.

    Returns:
        true_xy : (K, 2) the real positions, in metres. Referee only.
        rel_xy  : (K, 2) offsets from the first sample. The drone DOES get this,
                  because an inertial system measures relative motion well.
    """
    f = cfg.flight
    th = math.radians(f.heading_deg)
    direction = torch.tensor([math.cos(th), math.sin(th)], device=device, dtype=dtype)

    t = torch.linspace(0.0, f.length_m, f.n_samples, device=device, dtype=dtype)
    rel_xy = t[:, None] * direction[None, :]

    start = torch.tensor(f.start_m, device=device, dtype=dtype)
    true_xy = start[None, :] + rel_xy
    return true_xy, rel_xy


# ----------------------------------------------------------------------------
@dataclass
class FlightResult:
    error_m: float                 # how far the drone's answer was from truth
    match: MatchResult
    hider: HiderReport
    true_xy: torch.Tensor
    rel_xy: torch.Tensor
    clearance: torch.Tensor        # what the altimeter actually read
    profile: torch.Tensor          # ground height the drone recovered from it
    altitude_m: float
    world: Terrain                 # the terrain that was flown over
    stored_map: Terrain            # the terrain the drone believed in
    terrain_stats: dict

    def summary(self) -> str:
        m = self.match
        return (
            f"  terrain       : {self.stored_map.name}\n"
            f"                  relief {self.terrain_stats['relief_m']:.0f} m, "
            f"std {self.terrain_stats['std_m']:.0f} m, "
            f"mean slope {self.terrain_stats['slope_mean']:.3f}\n"
            f"  hider         : {self.hider.name} (cost {self.hider.cost:.1f})\n"
            f"  candidates    : {m.n_candidates:,} positions tested\n"
            f"  true start    : ({float(self.true_xy[0,0]):.0f}, "
            f"{float(self.true_xy[0,1]):.0f}) m\n"
            f"  drone's answer: ({float(m.best_xy[0]):.0f}, "
            f"{float(m.best_xy[1]):.0f}) m\n"
            f"  POSITION ERROR: {self.error_m:.1f} m\n"
            f"  fit at winner : {m.best_cost:.3f} m\n"
            f"  fit at runner : {m.second_cost:.3f} m  "
            f"(at ({float(m.second_xy[0]):.0f}, {float(m.second_xy[1]):.0f}) m)\n"
            f"  typical fit   : {m.bg_mean:.1f} m  (spread {m.bg_std:.1f} m)\n"
            f"  distinctiveness: {m.distinctiveness:.2f}   [terrain quality; below 1.5 = featureless]\n"
            f"  peak ratio    : {m.peak_ratio:.2f}   [fix confidence; near 1 = ambiguous]\n"
        )


# ----------------------------------------------------------------------------
def run_flight(cfg: Config, hider: Optional[BaseHider] = None,
               seed_override: Optional[int] = None,
               verbose: bool = True) -> FlightResult:
    """One complete fight, start to finish."""
    dev, dt = cfg.device, cfg.dtype
    hider = hider or NullHider()

    # 1. the world, and the drone's stored copy of it -------------------------
    stored_map = build_terrain(cfg.terrain, dev, dt, seed_override)

    # The drone's map is frozen here. The hider is about to get a chance to
    # change the WORLD. The gap between the two is the entire attack surface.
    world_truth = stored_map.clone()

    # 2. the hider commits, before the flight ---------------------------------
    world, report = hider.prepare(world_truth)

    # 3. the flight path ------------------------------------------------------
    true_xy, rel_xy = build_track(cfg, dev, dt)

    # fly a fixed height above the highest ground, so clearance is always positive
    altitude = world.max_elev + cfg.flight.clearance_m

    # 4. the sensor reads the REAL world (not the stored map) ------------------
    alt = RadarAltimeter(cfg.sensor, dev, dt)
    clearance = alt.measure(world, true_xy, altitude)

    # 5. the drone converts clearance back into a ground-height profile --------
    #    ground height = my altitude - distance to ground
    profile = altitude - clearance

    # 6. the drone searches its own (unmodified) map --------------------------
    matcher = TercomMatcher(stored_map, cfg.match)
    result = matcher.match(rel_xy, profile)

    # 7. the referee scores it ------------------------------------------------
    error = result.error_vs(true_xy[0])

    out = FlightResult(
        error_m=error,
        match=result,
        hider=report,
        true_xy=true_xy,
        rel_xy=rel_xy,
        clearance=clearance,
        profile=profile,
        altitude_m=float(altitude),
        world=world,
        stored_map=stored_map,
        terrain_stats=stored_map.roughness_stats(),
    )

    if verbose:
        print(out.summary())

    return out


# ============================================================================
# PHASE 2 -- a mission that unfolds over time
# ============================================================================

import numpy as np

import routing
from ins import InertialNavigation
from navigator import NavStep, Navigator
from sensors import Barometer, ObscurantField, SceneCamera


def build_path(cfg: Config, device: str, dtype: torch.dtype) -> torch.Tensor:
    """The true positions the drone passes through, one per timestep.

    Straight line by default. If waypoints are given, follow those instead --
    a path with a turn is much easier to navigate, because sliding along a
    straight track often fits almost as well as sitting on it.
    """
    f = cfg.flight
    step_m = f.speed_mps / f.rate_hz

    if f.waypoints_m:
        pts = torch.tensor(f.waypoints_m, device=device, dtype=dtype)
        legs = pts[1:] - pts[:-1]
        seg_len = torch.linalg.norm(legs, dim=1)
        total = float(seg_len.sum())
        n = max(int(total / step_m), 2)

        s = torch.linspace(0.0, total, n, device=device, dtype=dtype)
        cum = torch.cat([torch.zeros(1, device=device, dtype=dtype),
                         torch.cumsum(seg_len, 0)])
        out = torch.empty((n, 2), device=device, dtype=dtype)
        for i in range(n):
            k = int(torch.searchsorted(cum, s[i]).clamp(1, len(seg_len)))
            frac = (s[i] - cum[k - 1]) / seg_len[k - 1].clamp(min=1e-6)
            out[i] = pts[k - 1] + frac * legs[k - 1]
        return out

    th = math.radians(f.heading_deg)
    direction = torch.tensor([math.cos(th), math.sin(th)], device=device, dtype=dtype)
    n = max(int(f.length_m / step_m), 2)
    t = torch.linspace(0.0, f.length_m, n, device=device, dtype=dtype)
    start = torch.tensor(f.start_m, device=device, dtype=dtype)
    return start[None, :] + t[:, None] * direction[None, :]


@dataclass
class MissionResult:
    """Everything that happened, for scoring and plotting."""

    true_xy: torch.Tensor          # (T, 2) where it really was
    reported_xy: torch.Tensor      # (T, 2) where it said it was
    belief_xy: torch.Tensor        # (T, 2) the filter's raw estimate
    ins_only_xy: torch.Tensor      # (T, 2) where it would be with no terrain fix
    sigma_m: np.ndarray            # (T,) the uncertainty it CLAIMED
    error_m: np.ndarray            # (T,) the error it ACTUALLY had
    ins_error_m: np.ndarray        # (T,) error of dead reckoning alone
    nees: np.ndarray               # (T,) honesty score, see below
    status: list                   # (T,) GOOD / CAUTION / AMBIGUOUS / LOST / INIT
    trusted: np.ndarray            # (T,) bool
    mode_weight: np.ndarray
    ess_frac: np.ndarray
    t_s: np.ndarray

    steps: list
    world: Terrain
    stored_map: Terrain
    hider: HiderReport
    ins_desc: str
    obscurant_desc: str
    baro_bias_true: float
    baro_bias_est: float
    terrain_stats: dict
    particles_snapshots: list      # [(t, xy, w)] for the pictures

    # --- headline numbers ---
    @property
    def final_error_m(self) -> float:
        return float(self.error_m[-1])

    @property
    def rmse_m(self) -> float:
        """Typical error over the second half of the flight, once settled."""
        half = len(self.error_m) // 2
        return float(np.sqrt(np.mean(self.error_m[half:] ** 2)))

    @property
    def anees(self) -> float:
        """THE HONESTY SCORE. Actual error squared, divided by claimed error
        squared, averaged over the flight.

            about 1.0  the drone's confidence matches reality. Honest.
            above 2    OVERCONFIDENT -- it is more wrong than it admits.
                       This is the dangerous direction, and the one the
                       cloning attack is built to push it into.
            below 0.5  over-cautious -- safe, but it will refuse good fixes.

        In the literature this is ANEES (Average Normalised Estimation Error
        Squared). It is arguably a better headline metric than raw accuracy,
        because a drone that knows when it is lost can recover, and a drone
        that does not, cannot.
        """
        ok = np.isfinite(self.nees)
        half = len(self.nees) // 2
        sel = self.nees[half:][ok[half:]]
        return float(np.mean(sel)) if sel.size else float("nan")

    @property
    def availability(self) -> float:
        """Fraction of the flight the drone was willing to trust its own fix."""
        return float(np.mean(self.trusted))

    def time_to_converge(self, threshold_m: float = 150.0) -> float:
        """Seconds until the error drops below threshold and stays there."""
        below = self.error_m < threshold_m
        for i in range(len(below)):
            if below[i:].all():
                return float(self.t_s[i])
        return float("nan")

    def summary(self) -> str:
        return (
            f"  terrain        : {self.stored_map.name}  "
            f"(slope {self.terrain_stats['slope_mean']:.3f})\n"
            f"  hider          : {self.hider.name} (cost {self.hider.cost:.1f})\n"
            f"  INS truth      : {self.ins_desc}\n"
            f"  baro bias      : true {self.baro_bias_true:+.1f} m, "
            f"drone estimated {self.baro_bias_est:+.1f} m\n"
            f"  ------------------------------------------------------------\n"
            f"  dead reckoning : {self.ins_error_m[-1]:8.1f} m error at the end\n"
            f"  WITH TERRAIN   : {self.final_error_m:8.1f} m error at the end\n"
            f"  settled RMSE   : {self.rmse_m:8.1f} m\n"
            f"  time to fix    : {self.time_to_converge():8.1f} s\n"
            f"  ------------------------------------------------------------\n"
            f"  availability   : {self.availability * 100:5.1f}%  "
            f"(fraction of flight it trusted itself)\n"
            f"  ANEES          : {self.anees:8.2f}   "
            f"[1 = honest, >2 = overconfident]\n"
        )


def run_mission(cfg: Config, hider: Optional[BaseHider] = None,
                seed_override: Optional[int] = None,
                verbose: bool = True,
                n_snapshots: int = 4) -> MissionResult:
    """One full flight, stepped through time."""
    dev, dt_type = cfg.device, cfg.dtype
    hider = hider or NullHider()

    # --- the world, and the drone's frozen copy of it ---
    stored_map = build_terrain(cfg.terrain, dev, dt_type, seed_override)

    # --- the route ---
    # Phase 6: the path is produced by a ROUTER rather than precomputed, so a
    # reactive drone can steer in flight. Fixed and randomised routers just
    # hand back a precomputed track, so nothing changes for phases 1-5.
    router = routing.build_router(getattr(cfg, "routing", "fixed"), cfg,
                                  dev, dt_type, stored_map=stored_map,
                                  seed=getattr(cfg.terrain, "seed", 0) * 7 + 13)
    nominal = router.nominal()

    # --- what the attacker is allowed to know about that route ---
    # NOTE it plans against the NOMINAL track. That is the whole point of
    # randomised routing: the attacker knows the corridor, not the exact line.
    hk = cfg.hider
    if hk.route_knowledge == "exact":
        route_hint = nominal.clone()
    elif hk.route_knowledge == "approx":
        g = torch.Generator(device=dev).manual_seed(int(hk.seed))
        shift = (torch.rand(2, generator=g, device=dev, dtype=dt_type) - 0.5) \
            * 2.0 * hk.route_error_m
        route_hint = nominal + shift[None, :]
    else:
        route_hint = None

    # --- the hider commits, before the flight ---
    # It is given the drone's map as REFERENCE (it needs to know what the drone
    # believes in order to forge something the drone will recognise), and a
    # separate copy as the WORLD to modify. It never writes to the map itself.
    world, report = hider.prepare(stored_map.clone(), ref_map=stored_map,
                                  route_hint=route_hint)

    T = router.n_steps()
    dt = 1.0 / cfg.flight.rate_hz
    altitude = world.max_elev + cfg.flight.clearance_m

    # --- the hardware ---
    ins = InertialNavigation(cfg.ins, dev, dt_type)
    alt = RadarAltimeter(cfg.sensor, dev, dt_type)
    baro = Barometer(cfg.sensor, dev, dt_type)

    # --- phase 7: the camera, and the weather ---
    use_cam = getattr(cfg, "sensors", "altimeter") in ("camera", "both")
    cam = SceneCamera(cfg.sensor, dev, dt_type) if use_cam else None
    # ambient weather from the config, plus anything the hider released.
    # The attacker's fog is stronger and placed on purpose; ambient fog is
    # just the day you happened to get.
    fog_cov = cfg.sensor.obscurant_coverage
    fog_depth = cfg.sensor.obscurant_depth
    fog_seed = cfg.sensor.obscurant_seed
    if getattr(report, "fog", None):
        fog_cov = max(fog_cov, report.fog["coverage"])
        fog_depth = max(fog_depth, report.fog["depth"])
        fog_seed = report.fog.get("seed", fog_seed)

    obsc = ObscurantField(world.rows, world.cols, world.cell,
                          coverage=fog_cov, depth=fog_depth,
                          n_blobs=cfg.sensor.obscurant_blobs,
                          seed=fog_seed, device=dev, dtype=dt_type)

    # --- the drone is TOLD it started here; it did not ---
    start_true = router.position(0, None)
    briefed = start_true + torch.tensor(cfg.filt.briefed_offset_m,
                                        device=dev, dtype=dt_type)
    nav = Navigator(stored_map, cfg.filt, cfg.policy, briefed, seed=7,
                    fusion_cfg=cfg.fusion,
                    camera_search_m=cfg.sensor.camera_search_m,
                    sensors=getattr(cfg, "sensors", "altimeter"))

    ins_only = briefed.clone()          # pure dead reckoning, for comparison
    believed_alt = baro.believed_altitude(float(altitude))

    steps, ins_track, snaps, path_pts = [], [], [], []
    snap_at = set(np.linspace(0, T - 1, n_snapshots).astype(int).tolist())
    prev_step = None
    prev_xy = start_true

    for k in range(T):
        true_xy = router.position(k, prev_step)
        if true_xy is None:
            break
        path_pts.append(true_xy.clone())

        # 1. how far did it really move, and what did the INS think?
        true_delta = torch.zeros(2, device=dev, dtype=dt_type) if k == 0 \
            else true_xy - prev_xy
        prev_xy = true_xy
        ins_delta = ins.measure_step(true_delta)
        ins_only = ins_only + ins_delta
        ins_track.append(ins_only.clone())

        # 2. the altimeter reads the REAL world
        clearance = alt.measure(world, true_xy[None, :], altitude)[0]

        # 3. the drone converts that to a ground height -- using its BIASED
        #    altitude, so this profile sits at the wrong height
        measured_ground = float(believed_alt - clearance)

        # 3b. the camera photographs the ground, through whatever weather
        cam_obs = cam.observe(world, true_xy, obsc) if cam is not None else None

        # 4. believe, then decide
        s_ = nav.step(ins_delta, measured_ground,
                      max(cfg.sensor.altimeter_noise_m, 3.0), k * dt, dt,
                      camera_obs=cam_obs)
        steps.append(s_)
        prev_step = s_

        if k in snap_at:
            snaps.append((k * dt, nav.pf.xy.clone(), nav.pf.w.clone()))

    path = torch.stack(path_pts)

    # ---------------- scoring (referee only) ----------------
    true_np = path.cpu().numpy()
    rep = torch.stack([s.reported_xy for s in steps]).cpu().numpy()
    bel = torch.stack([s.belief_xy for s in steps]).cpu().numpy()
    ins_np = torch.stack(ins_track).cpu().numpy()

    err = np.linalg.norm(rep - true_np, axis=1)
    ins_err = np.linalg.norm(ins_np - true_np, axis=1)
    sigma = np.array([s.sigma_m for s in steps])

    # --- NEES: is the claimed uncertainty honest? ---
    # error, measured in units of the uncertainty the drone claims.
    # Should average about 1 per dimension if the drone is telling the truth.
    nees = np.empty(len(steps))
    for i, s in enumerate(steps):
        e = torch.as_tensor(true_np[i] - bel[i], dtype=s.cov.dtype)
        try:
            v = float(e @ torch.linalg.solve(s.cov, e)) / 2.0
        except Exception:
            v = float("nan")
        nees[i] = v

    out = MissionResult(
        true_xy=path, reported_xy=torch.as_tensor(rep),
        belief_xy=torch.as_tensor(bel), ins_only_xy=torch.stack(ins_track),
        sigma_m=sigma, error_m=err, ins_error_m=ins_err, nees=nees,
        status=[s.status for s in steps],
        trusted=np.array([s.trusted for s in steps]),
        mode_weight=np.array([s.mode_weight for s in steps]),
        ess_frac=np.array([s.ess_frac for s in steps]),
        t_s=np.arange(len(steps)) * dt,
        steps=steps, world=world, stored_map=stored_map, hider=report,
        ins_desc=ins.describe(), obscurant_desc=obsc.describe(),
        baro_bias_true=baro.bias,
        baro_bias_est=steps[-1].baro_bias,
        terrain_stats=stored_map.roughness_stats(),
        particles_snapshots=snaps,
    )

    if verbose:
        print(out.summary())
    return out


# --- one more metric, bolted onto MissionResult ------------------------------
def _anees_when_trusted(self) -> float:
    """THE SAFETY-CRITICAL VERSION of the honesty score.

    Plain ANEES averages over the whole flight, including the early part where
    the drone is correctly and loudly uncertain. That drags it downward and
    makes an over-cautious filter look great.

    This one only counts the moments the drone actually CLAIMED a usable fix.
    It answers the question that matters: when this thing says 'I know where I
    am', is it entitled to say that?

        about 1  -> yes, its confidence is earned
        above 2  -> no. It is claiming fixes it has not justified.

    An attack that drives this number up while leaving the plain accuracy
    looking acceptable is the most dangerous outcome in the project.
    """
    ok = np.isfinite(self.nees) & self.trusted
    return float(np.mean(self.nees[ok])) if ok.any() else float("nan")


MissionResult.anees_when_trusted = property(_anees_when_trusted)


# --- the objective the ADVERSARY optimises -----------------------------------
def _harm_m(self) -> float:
    """HOW MUCH DAMAGE THE ATTACK ACTUALLY DID.

    Phase 4 showed that position error is the wrong thing to optimise against.
    Smoothing produces big errors and a drone that knows it is lost, stops, and
    waits. Cloning produces the same errors and a drone that flies confidently
    onward. Those are not the same outcome, and a metric that cannot tell them
    apart will send an optimiser after the wrong attack.

    So harm counts error ONLY while the drone was willing to act on it:

        harm = mean over the flight of ( error if trusted else 0 )

    In metres, and directly interpretable: the average positional error the
    drone was prepared to act on. Refusing costs the attacker; deceiving pays.

    Note this is deliberately NOT the drone's own honesty score. ANEES measures
    calibration, which is what the DEFENDER should care about. Harm measures
    consequence, which is what the ATTACKER is chasing. Keeping the two apart
    means the optimiser is not simply tuning against the metric we grade with.
    """
    return float(np.mean(self.error_m * self.trusted))


MissionResult.harm_m = property(_harm_m)
