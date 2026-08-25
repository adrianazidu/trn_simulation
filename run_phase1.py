"""
run_phase1.py -- run this file.

    python run_phase1.py

PHASE 1 GOAL: prove the core idea works in the cleanest possible case.
Perfect sensor, no drift, no hider, straight line. If the drone cannot land
exactly on the truth here, nothing built on top of it will work either.

The test at the bottom is the point of the whole phase. It should PASS.
"""

from __future__ import annotations

import os

import torch

import config
from arena import run_flight
from hider import NullHider
from viewer import plot_flight, plot_roughness_comparison


def main():
    cfg = config.phase1()
    os.makedirs(cfg.out_dir, exist_ok=True)

    torch.set_grad_enabled(False)  # no learning yet; saves memory and time

    print("=" * 72)
    print("PHASE 1  --  does terrain matching work at all?")
    print("=" * 72)
    print(f"  map        : {cfg.terrain.size} x {cfg.terrain.size} cells "
          f"@ {cfg.terrain.cell_size_m:.0f} m "
          f"= {cfg.terrain.size * cfg.terrain.cell_size_m / 1000:.1f} km across")
    print(f"  flight     : {cfg.flight.length_m/1000:.1f} km, "
          f"{cfg.flight.n_samples} altimeter readings "
          f"(one every {cfg.flight.length_m/(cfg.flight.n_samples-1):.0f} m)")
    print(f"  altimeter  : noise = {cfg.sensor.altimeter_noise_m:.1f} m "
          f"(zero on purpose in phase 1)")
    print(f"  hider      : none")
    print()

    # --- the main run --------------------------------------------------------
    res = run_flight(cfg, hider=NullHider())

    png = plot_flight(res, os.path.join(cfg.out_dir, "phase1.png"),
                      title="Phase 1: perfect sensor, no adversary")
    print(f"  figure -> {png}\n")

    # --- the check that matters ---------------------------------------------
    # The search only tests positions on the map's cell grid, so the best
    # achievable answer is within about one cell of the truth.
    tolerance = cfg.terrain.cell_size_m * 1.5
    passed = res.error_m <= tolerance

    print("-" * 72)
    print(f"  SELF-CHECK: error {res.error_m:.1f} m vs tolerance {tolerance:.1f} m "
          f"(1.5 map cells)")
    print(f"  RESULT: {'PASS -- the matcher finds the truth.' if passed else 'FAIL'}")
    print("-" * 72)
    print()

    # --- preview of the project's central claim ------------------------------
    # IMPORTANT: with a perfect sensor, EVERY terrain matches perfectly, so a
    # roughness comparison would show nothing. The terrain only starts to matter
    # once the sensor is imperfect -- because then the question becomes whether
    # the terrain's shape is distinctive enough to survive the noise.
    #
    # So this preview switches the noise on. It is a taste of Phase 2 and 3.
    noise_m = 12.0
    print("Now the same flight over three terrains, smooth to rugged,")
    print(f"with a realistic altimeter (noise {noise_m:.0f} m).")
    print("This is where terrain shape starts to matter:\n")
    print(f"  {'terrain':<26} {'relief':>8} {'slope':>7} "
          f"{'error':>9} {'distinct':>9} {'ratio':>7}")
    print("  " + "-" * 70)

    runs, labels = [], []
    for rough, name in [(0.05, "very smooth"), (0.35, "rolling"), (0.75, "rugged")]:
        c = config.phase1()
        c.terrain.roughness = rough
        c.sensor.altimeter_noise_m = noise_m
        r = run_flight(c, hider=NullHider(), verbose=False)
        runs.append(r)
        labels.append(f"roughness {rough:.2f} ({name})")
        print(f"  roughness {rough:4.2f} ({name:11s}) "
              f"{r.terrain_stats['relief_m']:7.0f}m "
              f"{r.terrain_stats['slope_mean']:7.3f} "
              f"{r.error_m:8.1f}m {r.match.distinctiveness:9.2f} "
              f"{r.match.peak_ratio:7.2f}")

    print("\n  Read the last two columns.")
    print("  'distinct' says whether the GROUND has enough shape to navigate by.")
    print("  'ratio'    says whether THIS answer is safe to act on.")
    print("  On the smooth terrain both collapse toward 1 and the drone fails --")
    print("  and, crucially, it can tell that it is failing. That self-knowledge")
    print("  is what the whole project is ultimately about protecting.")

    png2 = plot_roughness_comparison(
        runs, labels, os.path.join(cfg.out_dir, "phase1_roughness.png"))
    print(f"\n  figure -> {png2}")

    print("\nDone. Open the two PNG files in the results/ folder.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
