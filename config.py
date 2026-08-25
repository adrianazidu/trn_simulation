"""
config.py -- every knob in the project lives here and nowhere else.

If you want to change an experiment, you change numbers in this file.
You should almost never have to edit the other files to run a new test.
"""

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import torch


@dataclass
class TerrainConfig:
    """Describes the ground."""

    # --- synthetic terrain (used when dem_path is None) ---
    size: int = 512                 # grid is size x size cells
    cell_size_m: float = 30.0       # metres per cell (30 m matches Copernicus/SRTM)
    relief_m: float = 600.0         # vertical distance from lowest to highest point
    roughness: float = 0.55         # 0.0 = smooth rolling hills, 1.0 = jagged alpine
    octaves: int = 7                # how many levels of detail to stack
    seed: int = 0                   # change this to get a different world

    # --- real terrain (a downloaded GeoTIFF) --- 
    #DEM = digital elevation model
    #download file from opentopography.org — draw a box, choose Copernicus GLO-30. Get two tiles, about 20 km × 20 km: one rugged  and one flat 
    #then convert to UTM or distances will be wrong. (file CRS: EPSG:4326)
    #or download directly from https://tinitaly.pi.ingv.it/Download_Area1_0.html
    dem_path: Optional[str] = "data/w49540_s10.tif" 
    dem_window: Optional[Tuple[int, int, int, int]] = None
    # dem_window = (row0, col0, height, width): crop a square out of a big file.


@dataclass
class FlightConfig:
    """Describes where and how the drone flies."""

    start_m: Tuple[float, float] = (2000.0, 2000.0)  # true starting point
    heading_deg: float = 35.0        # 0 = due east (+x), angles turn counter-clockwise
    length_m: float = 13000.0        # total distance flown
    clearance_m: float = 500.0       # flies this far above the HIGHEST terrain

    # --- phase 2: time now exists ---
    speed_mps: float = 80.0          # ground speed
    rate_hz: float = 1.0             # altimeter readings per second
    # ^ CAREFUL WITH THIS ONE. speed/rate must stay LARGER than the terrain
    #   cell size, or consecutive readings are looking at almost the same
    #   piece of ground. The filter would then treat one measurement as many
    #   independent ones and become confident on no new evidence. At 80 m/s
    #   and 1 Hz the samples are 80 m apart, comfortably clear of 30 m cells.

    # --- optional dog-leg path ---
    # A straight line is the WORST case for terrain navigation: sliding along
    # your own track often fits almost as well, so along-track position stays
    # fuzzy. One turn fixes that. Set waypoints to try it.
    waypoints_m: Optional[Sequence[Tuple[float, float]]] = None

    # --- phase 1 only ---
    n_samples: int = 64              # used by the one-shot phase 1 flight


@dataclass
class SensorConfig:
    """Describes the altimeter and the barometer."""

    altimeter_noise_m: float = 6.0   # random error on each ground-clearance reading
    baro_bias_m: float = 25.0        # CONSTANT altitude offset, unknown to the drone
    baro_bias_random: bool = True    # resample the bias each flight
    seed: int = 1

    # --- phase 7: the camera ---
    camera_patch_cells: int = 21     # 21 x 21 cells = ~630 m square at 30 m
    camera_noise: float = 0.035      # appearance units (the layer runs 0..1)
    camera_fog_noise: float = 0.10   # extra noise when the air is thick
    camera_search_m: float = 500.0   # how far around its belief it looks

    # --- phase 7: the weather ---
    obscurant_coverage: float = 0.0  # 0 = clear skies
    obscurant_depth: float = 0.92
    obscurant_blobs: int = 5
    obscurant_seed: int = 9


@dataclass
class INSConfig:
    """Describes the inertial system -- the thing that drifts.

    An INS measures how far you just moved. Errors are tiny per step but they
    ACCUMULATE, and they are not random: a heading that reads 1 degree off
    reads 1 degree off for the whole flight, so the error grows steadily in one
    direction rather than wandering. That is exactly why terrain matching
    exists -- to periodically snap the drone back to truth.
    """

    heading_bias_deg: float = 1.0    # constant heading error (std when sampled)
    scale_error_pct: float = 1.0     # constant distance-measuring error, percent
    step_noise_m: float = 0.35       # small random error added to each step
    random_biases: bool = True       # resample biases each flight
    seed: int = 2


@dataclass
class FilterConfig:
    """Describes the particle filter -- the drone's belief."""

    n_particles: int = 6000
    init_radius_m: float = 1500.0    # how uncertain the drone is at takeoff
    briefed_offset_m: Tuple[float, float] = (900.0, -600.0)
    # ^ the drone is TOLD it started here; the truth is elsewhere. This is the
    #   error the terrain matching has to find and remove.

    process_noise_m: float = 4.0     # uncertainty added per step (unmodelled motion)
    adaptive_noise: bool = True      # see ParticleFilter.update -- important
    max_sigma_m: float = 150.0       # ceiling on the softened likelihood
    baro_walk_m: float = 0.15        # how fast the estimated baro bias may drift
    estimate_baro_bias: bool = True  # give each particle its own altitude offset

    resample_ess_frac: float = 0.5   # resample when effective particles drop below this
    roughen_m: float = 3.0           # jitter after resampling, stops particle collapse
    cluster_radius_m: float = 250.0  # used to detect a split (ambiguous) belief


@dataclass
class PolicyConfig:
    """Describes the DECISION layer -- the part that makes this an agent.

    The filter says "here is my belief". The policy decides what to DO about
    it: act on it, treat it with caution, or refuse it and fall back to dead
    reckoning. These thresholds are hand-set now; Phase 5 can optimise them.
    """

    good_sigma_m: float = 120.0      # below this spread, the fix is actionable
    lost_sigma_m: float = 600.0      # above this spread, declare LOST
    min_mode_weight: float = 0.60    # below this, the belief has split -> AMBIGUOUS
    min_ess_frac: float = 0.10       # below this, the filter has degenerated
    warmup_s: float = 20.0           # claim nothing for the first few seconds


@dataclass
class HiderConfig:
    """How much the attacker knows before committing.

    Terrain cloning needs to be placed where the drone will actually fly. How
    realistic that is depends entirely on the scenario -- a published corridor
    or a predictable approach makes it easy; a free-roaming search makes it
    nearly impossible. So route knowledge is a PARAMETER, not an assumption,
    and how fast the attack decays as it degrades is one of the results.

        "exact"  : the attacker knows the route            (worst case for the drone)
        "approx" : knows it to within route_error_m        (realistic)
        "none"   : no idea; must guess a region            (best case for the drone)
    """

    route_knowledge: str = "exact"
    route_error_m: float = 500.0
    seed: int = 5


@dataclass
class FusionConfig:
    """Phase 7: how the two sensors are combined, and how sceptical to be.

    camera_fix_sigma_m   how precise a good camera fix is
    gate_sigmas          how far the camera may disagree before it is rejected
    gate_active_below_m  the gate only applies once the filter is confident
                         enough for disagreement to mean anything. Early on,
                         when the belief is a kilometre wide, the camera is
                         SUPPOSED to disagree -- that is it doing its job.
    """

    camera_fix_sigma_m: float = 45.0
    gate_sigmas: float = 3.0
    gate_active_below_m: float = 400.0


@dataclass
class MatchConfig:
    """Describes the phase 1 one-shot map search."""

    metric: str = "mad"              # "mad" = mean absolute difference, "msd" = squared
    demean: bool = True              # ignore constant height offset, match SHAPE only
    stride_cells: int = 1
    exclusion_radius_m: float = 600.0
    chunk: int = 8192


@dataclass
class Config:
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    flight: FlightConfig = field(default_factory=FlightConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    ins: INSConfig = field(default_factory=INSConfig)
    filt: FilterConfig = field(default_factory=FilterConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    match: MatchConfig = field(default_factory=MatchConfig)
    hider: HiderConfig = field(default_factory=HiderConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)

    # which sensors the drone actually carries: "altimeter", "camera", "both"
    sensors: str = "altimeter"

    # PHASE 6: how the drone chooses its track.
    #   "fixed"         a straight line, the same every flight (phases 1-5)
    #   "randomised"    a different track each flight, from a family the
    #                   attacker knows about but cannot resolve
    #   "reactive"      slows down when unsure and diverts toward ground its
    #                   map says is distinctive
    #   "reactive_slow" slows down but does not divert
    routing: str = "fixed"

    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    out_dir: str = "results"


def default() -> Config:
    return Config()


def phase1() -> Config:
    """Phase 1 settings: perfect sensor, short one-shot flight."""
    c = Config()
    c.sensor.altimeter_noise_m = 0.0
    c.sensor.baro_bias_m = 0.0
    c.flight.length_m = 8000.0
    c.flight.n_samples = 64
    return c
