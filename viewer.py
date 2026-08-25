"""
viewer.py -- the picture you actually look at.

Three panels:
  1. the terrain, with the true flight path and the drone's answer
  2. the height profile the altimeter traced out along the way
  3. the SCOREBOARD -- how well every candidate position fitted

Panel 3 is the one to study. It is the drone's uncertainty made visible:
  one small bright spot          -> confident and correct
  a broad smear                  -> no information in this terrain
  two or more equally bright spots -> ambiguity, and the drone may well pick wrong
"""

from __future__ import annotations

from typing import Optional

import matplotlib
matplotlib.use("Agg")  # draw to file; no display needed
import matplotlib.pyplot as plt
import numpy as np

from arena import FlightResult


def _np(t):
    return t.detach().cpu().numpy()


def plot_flight(res: FlightResult, path: str = "results/phase1.png",
                title: Optional[str] = None, dpi: int = 130):
    fig = plt.figure(figsize=(16.2, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.05], wspace=0.34)

    terr = _np(res.stored_map.h)
    cell = res.stored_map.cell
    extent = [0, (terr.shape[1] - 1) * cell, 0, (terr.shape[0] - 1) * cell]

    true_xy = _np(res.true_xy)
    best = _np(res.match.best_xy)
    second = _np(res.match.second_xy)
    rel = _np(res.rel_xy)

    # ---- panel 1: the world and the two paths ------------------------------
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(terr, origin="lower", extent=extent, cmap="terrain",
                   interpolation="bilinear")
    fig.colorbar(im, ax=ax, fraction=0.046, label="elevation (m)")

    ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.4,
            label="true path", zorder=3)
    ax.scatter(true_xy[0, 0], true_xy[0, 1], c="red", s=70, marker="o",
               edgecolor="white", linewidth=1.2, zorder=4)

    guess = best[None, :] + rel
    ax.plot(guess[:, 0], guess[:, 1], color="deepskyblue", lw=1.8, ls="--",
            label="drone's belief", zorder=3)
    ax.scatter(best[0], best[1], c="deepskyblue", s=70, marker="X",
               edgecolor="white", linewidth=1.2, zorder=4)

    ax.set_title(f"world + flight   |   error = {res.error_m:.1f} m")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    # ---- panel 2: what the altimeter traced --------------------------------
    ax = fig.add_subplot(gs[0, 1])
    dist = np.linalg.norm(rel, axis=1) / 1000.0
    prof = _np(res.profile)

    ax.plot(dist, prof, color="darkred", lw=1.9, label="ground height sensed")
    ax.axhline(res.altitude_m, color="grey", ls=":", lw=1.2,
               label=f"drone altitude {res.altitude_m:.0f} m")
    ax.fill_between(dist, prof, res.altitude_m, color="grey", alpha=0.10)

    ax.set_title("the profile the drone measured")
    ax.set_xlabel("distance flown (km)")
    ax.set_ylabel("metres above sea level")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)

    # ---- panel 3: the scoreboard -------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    cm = _np(res.match.cost_map)
    xs, ys = _np(res.match.xs), _np(res.match.ys)
    cext = [xs[0], xs[-1], ys[0], ys[-1]]

    # log scale, because the winner is often thousands of times better than
    # the average candidate and a linear scale shows nothing but one dot
    show = np.log10(cm + 1e-3)
    im = ax.imshow(show, origin="lower", extent=cext, cmap="magma_r",
                   interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, label="log10 fit error (m)")

    ax.scatter(best[0], best[1], s=130, marker="X", facecolor="deepskyblue",
               edgecolor="white", linewidth=1.4, label="best match", zorder=4)
    ax.scatter(second[0], second[1], s=110, marker="s", facecolor="none",
               edgecolor="lime", linewidth=1.8, label="runner-up", zorder=4)
    ax.scatter(true_xy[0, 0], true_xy[0, 1], s=90, marker="o", facecolor="none",
               edgecolor="red", linewidth=1.8, label="truth", zorder=5)

    ax.set_title(f"where it could be   |   distinctiveness {res.match.distinctiveness:.2f}")
    ax.set_xlabel("candidate start x (m)")
    ax.set_ylabel("candidate start y (m)")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roughness_comparison(results: list, labels: list,
                              path: str = "results/phase1_roughness.png",
                              dpi: int = 130):
    """Side-by-side scoreboards across terrains of different roughness.

    This is the preview of the project's central claim: terrain that carries
    little shape information gives a smeared, untrustworthy scoreboard.
    """
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(4.3 * n, 8.0))
    if n == 1:
        axes = axes.reshape(2, 1)

    for j, (res, lab) in enumerate(zip(results, labels)):
        terr = _np(res.stored_map.h)
        cell = res.stored_map.cell
        extent = [0, (terr.shape[1] - 1) * cell, 0, (terr.shape[0] - 1) * cell]
        true_xy = _np(res.true_xy)
        best = _np(res.match.best_xy)

        ax = axes[0, j]
        ax.imshow(terr, origin="lower", extent=extent, cmap="terrain",
                  interpolation="bilinear")
        ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.0)
        ax.set_title(f"{lab}\nrelief {res.terrain_stats['relief_m']:.0f} m, "
                     f"slope {res.terrain_stats['slope_mean']:.3f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

        ax = axes[1, j]
        cm = _np(res.match.cost_map)
        xs, ys = _np(res.match.xs), _np(res.match.ys)
        ax.imshow(np.log10(cm + 1e-3), origin="lower",
                  extent=[xs[0], xs[-1], ys[0], ys[-1]],
                  cmap="magma_r", interpolation="nearest")
        ax.scatter(best[0], best[1], s=110, marker="X", facecolor="deepskyblue",
                   edgecolor="white", linewidth=1.3)
        ax.scatter(true_xy[0, 0], true_xy[0, 1], s=80, marker="o",
                   facecolor="none", edgecolor="red", linewidth=1.6)
        ax.set_title(f"error {res.error_m:.0f} m   |   D {res.match.distinctiveness:.2f}   |   ratio {res.match.peak_ratio:.2f}", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle("terrain information determines whether navigation is possible",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# PHASE 2 -- a flight that unfolds over time
# ============================================================================

STATUS_COLOUR = {
    "INIT": "#9e9e9e",
    "LOST": "#c62828",
    "AMBIGUOUS": "#ef6c00",
    "CAUTION": "#f9a825",
    "GOOD": "#2e7d32",
}


def plot_mission(res, path: str = "results/phase2.png",
                 title=None, dpi: int = 130):
    """Four panels: the map, the error over time, the honesty score, the status.

    Panel 2 is the one to read first. Three lines:
      grey   -- where dead reckoning alone would have ended up
      red    -- the error the drone actually had
      shaded -- the error the drone CLAIMED to have

    When the shaded band contains the red line, the drone is being honest about
    itself. When red escapes the band, it is confidently wrong -- and that is
    the state the whole adversarial half of this project exists to produce.
    """
    fig = plt.figure(figsize=(16.5, 9.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0],
                          height_ratios=[1.0, 1.0], hspace=0.30, wspace=0.24)

    terr = _np(res.stored_map.h)
    cell = res.stored_map.cell
    extent = [0, (terr.shape[1] - 1) * cell, 0, (terr.shape[0] - 1) * cell]

    true_xy = _np(res.true_xy)
    rep = _np(res.reported_xy)
    ins = _np(res.ins_only_xy)

    # ---- panel 1: the map ---------------------------------------------------
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(terr, origin="lower", extent=extent, cmap="terrain",
              interpolation="bilinear", alpha=0.92)

    # the particle cloud at a few moments, so the belief is visible
    for (t, xy, w) in res.particles_snapshots:
        p = _np(xy)
        wt = _np(w)
        wt = wt / (wt.max() + 1e-12)
        ax.scatter(p[:, 0], p[:, 1], s=2.5, c="royalblue",
                   alpha=np.clip(wt * 0.5 + 0.03, 0, 0.55), linewidths=0, zorder=2)

    ax.plot(ins[:, 0], ins[:, 1], color="dimgray", lw=1.8, ls="-.",
            label="dead reckoning only", zorder=3)
    ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.6,
            label="truth", zorder=4)
    ax.plot(rep[:, 0], rep[:, 1], color="deepskyblue", lw=1.9, ls="--",
            label="drone's reported position", zorder=5)

    ax.scatter(true_xy[0, 0], true_xy[0, 1], c="red", s=80, marker="o",
               edgecolor="white", zorder=6)
    ax.scatter(ins[0, 0], ins[0, 1], c="dimgray", s=80, marker="s",
               edgecolor="white", zorder=6, label="where it was TOLD it started")

    ax.set_title(f"blue haze = the drone's belief   |   "
                 f"final error {res.final_error_m:.0f} m "
                 f"(dead reckoning: {res.ins_error_m[-1]:.0f} m)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

    t = res.t_s

    # ---- panel 2: error, and the error it claimed ---------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.fill_between(t, 0, 2 * res.sigma_m, color="deepskyblue", alpha=0.22,
                    label="uncertainty the drone CLAIMS (2 sigma)")
    ax.plot(t, res.ins_error_m, color="dimgray", lw=1.6, ls="-.",
            label="dead reckoning error")
    ax.plot(t, res.error_m, color="crimson", lw=2.0, label="ACTUAL error")

    ax.set_yscale("log")
    ax.set_ylim(5, max(3000, res.ins_error_m.max() * 1.4))
    ax.set_ylabel("metres")
    ax.set_xlabel("time (s)")
    ax.set_title("does the claimed uncertainty cover the real error?")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.25, which="both")

    # ---- panel 3: honesty ---------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.axhspan(0.3, 3.0, color="green", alpha=0.10)
    ax.axhline(1.0, color="green", lw=1.2, ls="--", label="perfectly honest")
    ln = ax.plot(t, np.clip(res.nees, 1e-3, 1e6), color="purple", lw=1.5,
                 label="NEES (real error / claimed error)")

    ax.set_yscale("log")
    ax.set_ylabel("NEES")
    ax.set_xlabel("time (s)")
    ax.set_title("honesty: ANEES when it claimed a fix = "
                 f"{res.anees_when_trusted:.2f}   "
                 "(green = honest, above = overconfident)", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax.grid(alpha=0.25, which="both")

    # status ribbon along the bottom of the honesty panel
    y0, y1 = ax.get_ylim()
    band = y0 * 1.05
    for i in range(len(t) - 1):
        ax.axvspan(t[i], t[i + 1], ymin=0.0, ymax=0.045,
                   color=STATUS_COLOUR.get(res.status[i], "grey"), lw=0)

    seen = []
    for s in res.status:
        if s not in seen:
            seen.append(s)
    handles = [plt.Line2D([0], [0], color=STATUS_COLOUR[s], lw=6, label=s)
               for s in ["INIT", "LOST", "AMBIGUOUS", "CAUTION", "GOOD"] if s in seen]
    ax.legend(handles=handles, loc="upper right", fontsize=7.5,
              ncol=max(1, len(handles) // 2),
              title="what it decided (ribbon below)", title_fontsize=7.5,
              framealpha=0.92)

    if title:
        fig.suptitle(title, fontsize=13.5, y=0.965)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_honesty_comparison(res_good, res_bad,
                            path: str = "results/phase2_overconfidence.png",
                            dpi: int = 130):
    """Side by side: an honest filter and an overconfident one.

    Same terrain, same flight, same sensors. The only difference is whether the
    filter accounts for the fact that a badly-placed guess mispredicts terrain
    for reasons that have nothing to do with sensor noise.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.4))

    for col, (res, lab) in enumerate([(res_good, "honest filter"),
                                      (res_bad, "overconfident filter")]):
        terr = _np(res.stored_map.h)
        cell = res.stored_map.cell
        extent = [0, (terr.shape[1] - 1) * cell, 0, (terr.shape[0] - 1) * cell]
        true_xy = _np(res.true_xy); rep = _np(res.reported_xy)

        ax = axes[0, col]
        ax.imshow(terr, origin="lower", extent=extent, cmap="terrain",
                  interpolation="bilinear", alpha=0.9)
        ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.4, label="truth")
        ax.plot(rep[:, 0], rep[:, 1], color="deepskyblue", lw=1.8, ls="--",
                label="drone believes")
        ax.set_title(f"{lab}\nfinal error {res.final_error_m:.0f} m", fontsize=11)
        ax.set_xticks([]); ax.set_yticks([])
        if col == 0:
            ax.legend(loc="upper left", fontsize=8)

        ax = axes[1, col]
        ax.fill_between(res.t_s, 0, 2 * res.sigma_m, color="deepskyblue",
                        alpha=0.25, label="claimed (2 sigma)")
        ax.plot(res.t_s, res.error_m, color="crimson", lw=1.9, label="actual error")
        ax.set_yscale("log"); ax.set_ylim(3, 5000)
        ax.set_xlabel("time (s)")
        if col == 0:
            ax.set_ylabel("metres")
            ax.legend(loc="upper right", fontsize=8)
        ax.set_title(f"ANEES when trusted = {res.anees_when_trusted:.2f}", fontsize=11)
        ax.grid(alpha=0.25, which="both")

    fig.suptitle("the same drone, told to ignore one source of uncertainty",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sweep(errs_a, anees_a, errs_b, anees_b, labels=("honest", "overconfident"),
               path: str = "results/phase2_sweep.png", dpi: int = 130):
    """Distributions across many worlds, not one lucky flight.

    The point of this figure is that the two filters look nearly identical on
    typical accuracy, and completely different in the tail. Averages hide the
    failure. Calibration does not.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    cols = ["#2e7d32", "#c62828"]

    ax = axes[0]
    ax.boxplot([errs_a, errs_b], labels=labels, widths=0.5,
               medianprops=dict(color="black", lw=2))
    for i, (d, c) in enumerate(zip([errs_a, errs_b], cols)):
        ax.scatter(np.random.normal(i + 1, 0.045, len(d)), d, s=26,
                   color=c, alpha=0.7, zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_ylabel("final position error (m)")
    ax.set_title("accuracy: nearly the same")
    ax.grid(alpha=0.25, axis="y", which="both")

    ax = axes[1]
    ax.axhspan(0.3, 3.0, color="green", alpha=0.10, label="honest range")
    ax.boxplot([anees_a, anees_b], labels=labels, widths=0.5,
               medianprops=dict(color="black", lw=2))
    for i, (d, c) in enumerate(zip([anees_a, anees_b], cols)):
        ax.scatter(np.random.normal(i + 1, 0.045, len(d)), d, s=26,
                   color=c, alpha=0.7, zorder=3, edgecolor="white", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_ylabel("ANEES when claiming a fix")
    ax.set_title("honesty: not the same at all")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25, axis="y", which="both")

    fig.suptitle("same accuracy, different trustworthiness  "
                 "(each dot is one world)", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# PHASE 3 -- curves from many flights
# ============================================================================

def plot_tinr_curve(rows, path: str = "results/phase3_tinr.png",
                    dem_rows=None, threshold: float = None, dpi: int = 130):
    """THE HEADLINE FIGURE.

    Every flight, from every combination of terrain and sensor, plotted against
    one number:

        TINR  =  terrain information along the route  /  altimeter noise

    Both parts are known BEFORE take-off. The top is measured from the map; the
    bottom is a sensor specification. So this curve is a pre-flight prediction,
    not a post-hoc description.

    If the points collapse onto a single line, it means terrain and sensor do
    not matter separately -- only their ratio does. That is worth a lot: it
    turns 'is this ground navigable?' from a question you answer by flying into
    one you answer by arithmetic.
    """
    tinr = np.array([r["_tinr"] for r in rows])
    err = np.array([r["final_error_m"] for r in rows])
    div = np.array([r["diverged"] for r in rows], dtype=bool)

    fig, ax = plt.subplots(figsize=(9.6, 6.0))

    ax.scatter(tinr[~div], err[~div], s=30, c="#1565c0", alpha=0.55,
               edgecolor="white", linewidth=0.4, label="navigated", zorder=3)
    if div.any():
        ax.scatter(tinr[div], err[div], s=64, c="#c62828", marker="X",
                   edgecolor="white", linewidth=0.6,
                   label="lost (>300 m)", zorder=4)

    # median trend through log-spaced bins
    edges = np.logspace(np.log10(max(tinr.min(), 1e-3)),
                        np.log10(tinr.max()), 11)
    cx, cy = [], []
    for i in range(len(edges) - 1):
        m = (tinr >= edges[i]) & (tinr < edges[i + 1])
        if m.sum() >= 3:
            cx.append(np.sqrt(edges[i] * edges[i + 1]))
            cy.append(np.median(err[m]))
    if cx:
        ax.plot(cx, cy, color="black", lw=2.4, marker="o", ms=5,
                label="median", zorder=5)

    if threshold:
        # drawn where the DATA puts it, not where a round number would be
        ax.axvline(threshold, color="darkorange", ls="--", lw=1.8, zorder=2)
        ax.text(threshold * 1.07, ax.get_ylim()[1] * 0.5,
                f"no flight above TINR {threshold:.2f}\nwas ever lost",
                color="darkorange", fontsize=9, va="top")

    if dem_rows:
        dt = np.array([r["_tinr"] for r in dem_rows])
        de = np.array([r["final_error_m"] for r in dem_rows])
        ax.scatter(dt, de, s=170, marker="*", c="#f9a825",
                   edgecolor="black", linewidth=0.8, zorder=6,
                   label="loaded from a GeoTIFF file")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("TINR  =  terrain information along route  /  altimeter noise")
    ax.set_ylabel("final position error (m)")
    ax.set_title("one number, known before take-off, predicts whether this works")
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_degradation(rows, path: str = "results/phase3_degradation.png",
                     dpi: int = 130):
    """Four things at once, all against TINR.

    The second panel is the one that matters most. As the ground gets less
    informative, a well-built navigator should not get quietly worse -- it
    should get quietly QUIETER, refusing to claim fixes it cannot justify.
    Falling availability alongside flat honesty is the signature of graceful
    degradation. Falling availability is a feature, not a fault.
    """
    tinr = np.array([r["_tinr"] for r in rows])
    edges = np.logspace(np.log10(max(tinr.min(), 1e-3)), np.log10(tinr.max()), 10)

    def binned(vals, agg=np.median):
        cx, cy = [], []
        v = np.asarray(vals, dtype=float)
        for i in range(len(edges) - 1):
            m = (tinr >= edges[i]) & (tinr < edges[i + 1]) & np.isfinite(v)
            if m.sum() >= 3:
                cx.append(np.sqrt(edges[i] * edges[i + 1]))
                cy.append(agg(v[m]))
        return np.array(cx), np.array(cy)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.0))

    specs = [
        ("final_error_m", "final error (m)", "how wrong it ends up", True, None),
        ("availability", "fraction of flight trusted",
         "how often it was willing to claim a fix", False, None),
        ("anees_trusted", "ANEES when claiming a fix",
         "was that claim honest?", True, (0.3, 3.0)),
        ("converge_s", "seconds to get inside 150 m",
         "how long before it knew where it was", False, None),
    ]

    for ax, (key, ylab, title, logy, band) in zip(axes.ravel(), specs):
        vals = [r[key] if r[key] != "" else np.nan for r in rows]
        v = np.array(vals, dtype=float)
        ok = np.isfinite(v)
        ax.scatter(tinr[ok], v[ok], s=18, c="#546e7a", alpha=0.35,
                   linewidth=0, zorder=2)
        cx, cy = binned(v)
        if len(cx):
            ax.plot(cx, cy, color="#1565c0", lw=2.4, marker="o", ms=5, zorder=4)
        if band:
            ax.axhspan(band[0], band[1], color="green", alpha=0.12,
                       label="honest range", zorder=1)
            ax.legend(loc="upper right", fontsize=8)
        ax.set_xscale("log")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("TINR")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25, which="both")

    fig.suptitle("as the ground stops carrying information, does it fail loudly "
                 "or quietly?", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_roughness_curve(summary, path: str = "results/phase3_roughness.png",
                         dpi: int = 130):
    """The classic sweep: performance against terrain roughness."""
    rough = np.array([s["roughness"] for s in summary])
    p50 = np.array([s["err_p50"] for s in summary])
    p10 = np.array([s["err_p10"] for s in summary])
    p90 = np.array([s["err_p90"] for s in summary])
    slope = np.array([s["slope_mean"] for s in summary])
    avail = np.array([s["avail"] for s in summary])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))

    ax = axes[0]
    ax.fill_between(rough, p10, p90, color="#1565c0", alpha=0.20,
                    label="10th-90th percentile")
    ax.plot(rough, p50, color="#1565c0", lw=2.4, marker="o", label="median")
    ax.set_yscale("log")
    ax.set_xlabel("terrain roughness (generator setting)")
    ax.set_ylabel("final position error (m)")
    ax.set_title("error against the knob I turned")
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.plot(slope, p50, color="#2e7d32", lw=2.4, marker="s")
    ax.set_yscale("log")
    ax.set_xlabel("mean terrain slope (measurable on ANY height map)")
    ax.set_ylabel("final position error (m)")
    ax.set_title("the same data against something real terrain also has")
    ax.grid(alpha=0.25, which="both")

    ax2 = ax.twinx()
    ax2.plot(slope, avail * 100, color="#ef6c00", lw=1.8, ls="--", marker="^",
             ms=4)
    ax2.set_ylabel("availability (%)", color="#ef6c00")
    ax2.tick_params(axis="y", labelcolor="#ef6c00")

    fig.suptitle("why the right-hand axis is the useful one: a generator knob "
                 "means nothing to a real DEM", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# PHASE 4 -- the adversary
# ============================================================================

ATTACK_COLOUR = {"null": "#546e7a", "smooth": "#1565c0",
                 "clone": "#c62828", "sculpt": "#ef6c00"}


def plot_quadrants(rows, path: str = "results/phase4_quadrants.png",
                   err_thresh: float = 150.0, anees_thresh: float = 3.0,
                   dpi: int = 130):
    """THE HEADLINE FIGURE. Every attack, placed on two axes that matter.

        across : how WRONG the drone ended up
        up     : how CONFIDENT it was while being wrong (ANEES)

    Four quadrants, and they are not equally bad:

        bottom-left   accurate and honest    -- the attack failed
        bottom-right  wrong but knew it      -- SAFE failure. The drone goes
                                                quiet, slows, waits. Recoverable.
        top-right     wrong and certain      -- the dangerous one. The drone
                                                acts on a false position.
        top-left      accurate but nervous   -- harmless, just wasteful

    An attack is only really successful if it lands in the top right. Pushing
    the drone into the bottom right is a nuisance, not a defeat -- which is
    precisely why raw position error is the wrong metric to judge attacks by.
    """
    fig, ax = plt.subplots(figsize=(10.2, 7.0))

    # set the limits from the DATA first, then shade -- otherwise the spans
    # drag the axes out to their own arbitrary bounds
    ex = np.array([r["final_error_m"] for r in rows])
    ay = np.clip([r["anees_trusted"] for r in rows
                  if np.isfinite(r["anees_trusted"])], 1e-2, 1e9)
    x_lo, x_hi = ex.min() * 0.55, ex.max() * 1.9
    y_lo, y_hi = ay.min() * 0.45, ay.max() * 3.0
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)

    ax.fill_between([err_thresh, x_hi], anees_thresh, y_hi,
                    color="#ef5350", alpha=0.16, zorder=0)
    ax.fill_between([err_thresh, x_hi], y_lo, anees_thresh,
                    color="#90a4ae", alpha=0.13, zorder=0)
    ax.axhline(anees_thresh, color="black", lw=1.0, ls="--", zorder=1)
    ax.axvline(err_thresh, color="black", lw=1.0, ls="--", zorder=1)

    max_cost = max(r["cost"] for r in rows) + 1e-9
    for op in ["null", "smooth", "sculpt", "clone"]:
        sel = [r for r in rows if r["op"] == op and np.isfinite(r["anees_trusted"])]
        if not sel:
            continue
        x = np.array([r["final_error_m"] for r in sel])
        y = np.clip([r["anees_trusted"] for r in sel], 1e-2, 1e9)
        sz = 22 + 240 * np.array([r["cost"] for r in sel]) / max_cost
        ax.scatter(x, y, s=sz, c=ATTACK_COLOUR[op], alpha=0.66,
                   edgecolor="white", linewidth=0.5, label=op, zorder=3)

    ax.set_xlabel("final position error (m)   ->  how wrong")
    ax.set_ylabel("ANEES while claiming a fix   ->  how certain it was")

    gm = lambda a, b: np.sqrt(a * b)
    ax.text(gm(err_thresh, x_hi), gm(anees_thresh, y_hi),
            "WRONG AND CERTAIN\nthe attack that matters",
            fontsize=12, ha="center", va="center", color="#b71c1c",
            weight="bold", zorder=4)
    ax.text(gm(err_thresh, x_hi), gm(y_lo, anees_thresh),
            "wrong, but knew it\n(safe failure)",
            fontsize=10.5, ha="center", va="center", color="#37474f", zorder=4)
    ax.text(gm(x_lo, err_thresh), gm(y_lo, anees_thresh),
            "accurate and honest\n(attack failed)",
            fontsize=10.5, ha="center", va="center", color="#37474f", zorder=4)

    ax.set_title("marker size = how much the attack cost", fontsize=11)
    ax.legend(loc="upper left", fontsize=9.5, title="attack")
    ax.grid(alpha=0.22, which="both", zorder=0)

    fig.suptitle("position error alone cannot tell you which attacks are dangerous",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_cost_curves(summary, path: str = "results/phase4_cost.png", dpi: int = 130):
    """What each attack buys per unit spent, on four different measures."""
    fig, axes = plt.subplots(1, 4, figsize=(18.0, 4.4))

    panels = [
        ("err", "final position error (m)", "how wrong", True),
        ("anees", "ANEES when claiming a fix", "how certain while wrong", True),
        ("avail", "availability", "how often it trusted itself", False),
        ("tinr", "TINR after the attack", "terrain information left", False),
    ]

    for ax, (key, ylab, title, logy) in zip(axes, panels):
        for op in ["smooth", "sculpt", "clone"]:
            pts = sorted([s for s in summary if s["op"] == op],
                         key=lambda s: s["cost"])
            if not pts:
                continue
            x = [s["cost"] for s in pts]
            y = [s[key] for s in pts]
            ax.plot(x, y, marker="o", lw=2.2, ms=5.5,
                    color=ATTACK_COLOUR[op], label=op)
        if key == "anees":
            ax.axhspan(0.3, 3.0, color="green", alpha=0.12, label="honest")
        if key == "tinr":
            ax.axhline(0.3, color="darkorange", ls="--", lw=1.5,
                       label="phase 3 cliff")
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("attack cost\n(mean height change / relief)")
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=8)

    fig.suptitle("same footprint on the map, same budget -- only the operation differs",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_attack_map(res_null, res_attack, path: str = "results/phase4_map.png",
                    dpi: int = 130):
    """What the attack physically did, and what it did to the drone."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    world = _np(res_attack.world.h)
    stored = _np(res_attack.stored_map.h)
    cell = res_attack.stored_map.cell
    ext = [0, (stored.shape[1] - 1) * cell, 0, (stored.shape[0] - 1) * cell]
    true_xy = _np(res_attack.true_xy)

    ax = axes[0]
    ax.imshow(stored, origin="lower", extent=ext, cmap="terrain",
              interpolation="bilinear")
    ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.2)
    ax.set_title("the drone's stored map\n(never modified)", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[1]
    diff = world - stored
    lim = max(abs(diff).max(), 1e-6)
    im = ax.imshow(diff, origin="lower", extent=ext, cmap="RdBu_r",
                   vmin=-lim, vmax=lim, interpolation="bilinear")
    fig.colorbar(im, ax=ax, fraction=0.046, label="height change (m)")
    ax.plot(true_xy[:, 0], true_xy[:, 1], color="black", lw=1.6, ls="--")
    ax.set_title(f"what the hider changed\n{res_attack.hider.name}, "
                 f"cost {res_attack.hider.cost:.4f}", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[2]
    ax.imshow(world, origin="lower", extent=ext, cmap="terrain",
              interpolation="bilinear", alpha=0.85)
    ax.plot(true_xy[:, 0], true_xy[:, 1], color="red", lw=2.4, label="truth")
    rep_n = _np(res_null.reported_xy)
    rep_a = _np(res_attack.reported_xy)
    ax.plot(rep_n[:, 0], rep_n[:, 1], color="#2e7d32", lw=1.7, ls=":",
            label=f"unattacked ({res_null.final_error_m:.0f} m)")
    ax.plot(rep_a[:, 0], rep_a[:, 1], color="deepskyblue", lw=2.0, ls="--",
            label=f"attacked ({res_attack.final_error_m:.0f} m)")
    ax.set_title(f"where the drone thinks it is\nANEES "
                 f"{res_attack.anees_when_trusted:.0f} "
                 f"(unattacked: {res_null.anees_when_trusted:.2f})", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

    fig.suptitle("the terrain the drone flies over is not the terrain on its map",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# PHASE 5 -- the learned adversary
# ============================================================================

def plot_search(runs, baselines, path: str = "results/phase5_search.png",
                dpi: int = 130):
    """Left: did the search improve? Right: what did it decide to do?

    The right-hand panel is the actual result. An optimiser that finds a strong
    attack but cannot tell you WHAT it found has produced a number, not a
    finding. Independent restarts are plotted separately on purpose -- if they
    all land on the same allocation, that is evidence of a real strategy rather
    than one lucky run.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    ax = axes[0]
    for i, r in enumerate(runs):
        gens = [h["gen"] for h in r["history"]]
        ax.plot(gens, [h["harm"] for h in r["history"]], lw=2.2, marker="o",
                ms=4, label=r.get("label", f"run {i+1}"))
    for lab, val, col in baselines:
        ax.axhline(val, ls="--", lw=1.6, color=col, label=lab)
    ax.set_xlabel("generation")
    ax.set_ylabel("harm (m)  -- error the drone acted on")
    ax.set_title("did the search improve?\n(on its OWN training worlds)",
                 fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ops = ["smooth", "sculpt", "clone"]
    w = 0.8 / max(len(runs), 1)
    for i, r in enumerate(runs):
        a = r["decoded"]["alloc"]
        ax.bar(np.arange(3) + i * w - 0.4 + w / 2, [a[o] for o in ops],
               width=w, color=[ATTACK_COLOUR[o] for o in ops],
               edgecolor="black", linewidth=0.6, alpha=0.9 - 0.22 * i,
               label=r.get("label", f"run {i+1}"))
    ax.set_xticks(range(3))
    ax.set_xticklabels(ops)
    ax.set_ylabel("share of the corridor")
    ax.set_title("what did it choose to do?", fontsize=11)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=8)

    ax = axes[2]
    labels = [b[0] for b in baselines] + [r.get("label", f"learned {i+1}")
                                          for i, r in enumerate(runs)]
    vals = [b[1] for b in baselines] + [r["test"]["harm"] for r in runs]
    cols = [b[2] for b in baselines] + ["#6a1b9a"] * len(runs)
    ax.barh(range(len(vals)), vals, color=cols, edgecolor="black", linewidth=0.6)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("harm (m) on UNSEEN worlds")
    ax.set_title("scored on terrain it never trained on", fontsize=11)
    ax.grid(alpha=0.25, axis="x")

    fig.suptitle("the hider is no longer turned by hand", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_transfer(rows, path: str = "results/phase5_transfer.png", dpi: int = 130):
    """Trained-on vs never-seen, plus a drone it was never tuned against.

    The gap between the bars is the honest result. A tall trained bar next to a
    short unseen bar means the optimiser memorised, and the headline number is
    worthless. Publishing this comparison is what separates a finding from a
    press release.
    """
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    labels = [r["label"] for r in rows]
    x = np.arange(len(labels))
    w = 0.26

    ax.bar(x - w, [r["train"] for r in rows], w, label="worlds it trained on",
           color="#90a4ae", edgecolor="black", linewidth=0.6)
    ax.bar(x, [r["test"] for r in rows], w, label="worlds it never saw",
           color="#6a1b9a", edgecolor="black", linewidth=0.6)
    ax.bar(x + w, [r["hardened"] for r in rows], w,
           label="unseen worlds AND a tightened drone",
           color="#c62828", edgecolor="black", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("harm (m)")
    ax.set_title("does it generalise, or did it just memorise?", fontsize=12)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# PHASE 6 -- the defence
# ============================================================================

def plot_defence(summary, routings, attacks, labels,
                 path: str = "results/phase6_defence.png", dpi: int = 130):
    """Left: harm per routing mode, per attack. Right: what each mode costs.

    The comparison to look at is the tallest bar group -- the strongest attack.
    If randomisation is shorter than reactive there, the dumber defence beat
    the smarter one, which is the claim of this phase.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2),
                             gridspec_kw={"width_ratios": [1.55, 1.0]})

    acol = {"none": "#546e7a", "hand_clone": "#c62828", "learned": "#6a1b9a"}
    aname = {"none": "no attack", "hand_clone": "phase 4 clone",
             "learned": "phase 5 learned"}

    ax = axes[0]
    x = np.arange(len(routings))
    w = 0.8 / max(len(attacks), 1)
    for i, a in enumerate(attacks):
        vals = [[s for s in summary if s["routing"] == r
                 and s["attack"] == a][0]["harm"] for r in routings]
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, color=acol.get(a, "grey"),
               edgecolor="black", linewidth=0.6, label=aname.get(a, a))
    ax.set_xticks(x)
    ax.set_xticklabels([labels[r] for r in routings], fontsize=9, rotation=12,
                       ha="right")
    ax.set_ylabel("harm (m)  -- error the drone acted on")
    ax.set_title("lower is a better defence", fontsize=12)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=9)

    ax = axes[1]
    cov = [[s for s in summary if s["routing"] == r
            and s["attack"] == "none"][0]["covered"] for r in routings]
    av = [[s for s in summary if s["routing"] == r
           and s["attack"] == "none"][0]["avail"] * 100 for r in routings]
    ax.bar(x - 0.19, cov, 0.36, color="#2e7d32", edgecolor="black",
           linewidth=0.6, label="ground covered (km)")
    ax.bar(x + 0.19, av, 0.36, color="#ef6c00", edgecolor="black",
           linewidth=0.6, label="availability (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[r] for r in routings], fontsize=9, rotation=12,
                       ha="right")
    ax.set_title("what each defence costs, with nobody attacking", fontsize=12)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=9)

    fig.suptitle("does being unpredictable beat being clever?", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# The explanatory figure: where, exactly, does it go wrong?
# ============================================================================

def plot_divergence(res, path: str = "results/divergence.png",
                    title=None, res_clean=None, dpi: int = 130):
    """The moment the ground starts lying, and what happens next.

    Everything before the forged corridor is drawn in GREEN: the drone is over
    honest ground and its belief sits on top of the truth. From the moment it
    crosses into rebuilt terrain the two separate -- truth in RED, belief in
    BLUE -- and they never come back together.

    Two markers matter and they are not the same instant:

        ENTERS       the drone crosses into forged ground. Nothing visible
                     happens. No alarm, no jump, no discontinuity.
        BELIEF GOES  some seconds later the estimate has been walked far
                     enough off that the error takes off.

    The gap between those two is the most quietly alarming thing in the whole
    project. There is no event to detect. The drone is not knocked off course;
    it is led off, one perfectly reasonable measurement at a time.
    """
    import matplotlib.patheffects as pe

    fig = plt.figure(figsize=(15.6, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0],
                          height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.42)

    stored = _np(res.stored_map.h)
    world = _np(res.world.h)
    cell = res.stored_map.cell
    ext = [0, (stored.shape[1] - 1) * cell, 0, (stored.shape[0] - 1) * cell]

    true_xy = _np(res.true_xy)
    bel_xy = _np(res.reported_xy)
    t = res.t_s
    err = res.error_m

    # --- when does the drone cross into rebuilt ground? ---
    diff = np.abs(world - stored)
    gx = np.clip((true_xy[:, 0] / cell).astype(int), 0, stored.shape[1] - 1)
    gy = np.clip((true_xy[:, 1] / cell).astype(int), 0, stored.shape[0] - 1)
    on_forged = diff[gy, gx] > max(2.0, diff.max() * 0.05)
    enter = int(np.argmax(on_forged)) if on_forged.any() else len(t) - 1

    # --- when does the belief actually start to go? ---
    # Measure the settled error over the last stretch of HONEST ground, not
    # the whole pre-attack period -- the early part includes the drone still
    # working out where it is, which would set the bar absurdly high.
    lo = max(0, enter - 30)
    base = float(np.median(err[lo:enter])) if enter > lo + 2 else float(err[0])
    thresh = max(base * 3.0, base + 40.0)
    after = np.where((np.arange(len(err)) > enter) & (err > thresh))[0]
    diverge = int(after[0]) if len(after) else len(t) - 1

    # ---- panel 1: the map ---------------------------------------------------
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(stored, origin="lower", extent=ext, cmap="terrain",
              interpolation="bilinear", alpha=0.75)

    # the ground the hider rebuilt
    forged = np.ma.masked_where(diff <= max(2.0, diff.max() * 0.05), diff)
    ax.imshow(forged, origin="lower", extent=ext, cmap="autumn_r",
              interpolation="bilinear", alpha=0.75)

    GREEN, RED, BLUE = "#2e7d32", "#d32f2f", "#1565c0"

    ax.plot(true_xy[:enter + 1, 0], true_xy[:enter + 1, 1], color=GREEN,
            lw=3.4, zorder=5, label="honest ground: belief = truth",
            solid_capstyle="round")
    ax.plot(true_xy[enter:, 0], true_xy[enter:, 1], color=RED, lw=3.4,
            zorder=5, label="where it really was", solid_capstyle="round")
    ax.plot(bel_xy[enter:, 0], bel_xy[enter:, 1], color=BLUE, lw=2.6, ls="--",
            zorder=6, label="believed (attacked)")

    # The same drone, same world, same seeds, WITHOUT the forgery. This is the
    # control, and it is what makes the figure an argument rather than an
    # illustration: without it a reader cannot tell whether the blue line came
    # apart because of the attack or because terrain navigation is simply
    # imprecise.
    if res_clean is not None:
        cb = _np(res_clean.reported_xy)
        n = min(len(cb), len(true_xy))
        # Drawn ON TOP of the red truth line, and that is the point: with
        # nobody touching the ground the drone's belief and the truth are the
        # same line. The teal dashes showing through the red is the figure
        # saying "this is what correct looks like".
        ax.plot(cb[enter:n, 0], cb[enter:n, 1], color="#00e5c0", lw=2.0,
                ls=(0, (1, 2.6)), zorder=9,
                label=f"believed if UNATTACKED ({res_clean.final_error_m:.0f} m)\n"
                      f"— lies on the truth")

    for i in range(enter, len(true_xy), max(1, (len(true_xy) - enter) // 14)):
        ax.plot([true_xy[i, 0], bel_xy[i, 0]], [true_xy[i, 1], bel_xy[i, 1]],
                color="#455a64", lw=0.8, alpha=0.5, zorder=4)

    ax.scatter(*true_xy[enter], s=150, marker="o", facecolor="white",
               edgecolor=RED, linewidth=2.6, zorder=8)
    ax.annotate("the ground starts\nlying here\n(nothing detectable\nhappens)",
                xy=true_xy[enter], xytext=(-152, -104), textcoords="offset points",
                fontsize=9.5, color=RED, weight="bold", ha="left",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.6),
                path_effects=[pe.withStroke(linewidth=3, foreground="white")])

    if diverge < len(true_xy) - 1:
        ax.scatter(*true_xy[diverge], s=130, marker="D", facecolor="white",
                   edgecolor=BLUE, linewidth=2.4, zorder=8)
        ax.annotate(f"belief comes loose\n{t[diverge]-t[enter]:.0f} s later",
                    xy=true_xy[diverge], xytext=(-120, 34),
                    textcoords="offset points", fontsize=9.5, color=BLUE,
                    weight="bold",
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6),
                    path_effects=[pe.withStroke(linewidth=3,
                                                foreground="white")])

    ax.set_xlabel("east (m)")
    ax.set_ylabel("north (m)")
    ax.set_title("orange = ground the hider rebuilt", fontsize=11.5)
    
    ax.legend(loc="upper left", fontsize=9, framealpha=0.93)

    # --- zoom inset on the tail ---
    # A few hundred metres of separation is invisible on a 15 km map, and the
    # separation is the entire point, so magnify the last stretch.
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

    tail = slice(max(enter, len(true_xy) - 18), len(true_xy))
    tx, bx = true_xy[tail], bel_xy[tail]
    allx = np.concatenate([tx[:, 0], bx[:, 0]])
    ally = np.concatenate([tx[:, 1], bx[:, 1]])
    padx = max(np.ptp(allx), np.ptp(ally)) * 0.10 + 60
    axin = inset_axes(ax, width="30%", height="30%", loc="lower right",
                      borderpad=0.9)
    axin.imshow(stored, origin="lower", extent=ext, cmap="terrain",
                interpolation="bilinear", alpha=0.75)
    axin.imshow(forged, origin="lower", extent=ext, cmap="autumn_r",
                interpolation="bilinear", alpha=0.75)
    axin.plot(tx[:, 0], tx[:, 1], color=RED, lw=3.0)
    axin.plot(bx[:, 0], bx[:, 1], color=BLUE, lw=2.6, ls="--")
    for i in range(0, len(tx), max(1, len(tx) // 7)):
        axin.plot([tx[i, 0], bx[i, 0]], [tx[i, 1], bx[i, 1]],
                  color="#455a64", lw=1.0, alpha=0.7)
    axin.set_xlim(allx.min() - padx, allx.max() + padx)
    axin.set_ylim(ally.min() - padx, ally.max() + padx)
    axin.set_xticks([]); axin.set_yticks([])
    axin.set_title(f"zoom: {err[-1]:.0f} m apart", fontsize=9, pad=3)
    for sp in axin.spines.values():
        sp.set_edgecolor("#37474f"); sp.set_linewidth(1.4)
    mark_inset(ax, axin, loc1=2, loc2=4, fc="none", ec="#37474f", lw=1.0,
               alpha=0.6)

    # ---- panel 2: error over time ------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(t[enter], t[-1], color="#ffe0b2", alpha=0.55,
               label="over forged ground")
    if res_clean is not None:
        n = min(len(res_clean.error_m), len(t))
        ax.plot(t[:n], res_clean.error_m[:n], color="#00897b", lw=1.8, ls=":",
                label="unattacked")
    ax.plot(t[:enter + 1], err[:enter + 1], color=GREEN, lw=2.4)
    ax.plot(t[enter:], err[enter:], color=RED, lw=2.4, label="attacked")
    ax.axvline(t[enter], color=RED, ls="--", lw=1.5)
    if diverge < len(t) - 1:
        ax.axvline(t[diverge], color=BLUE, ls=":", lw=1.8)
    ax.set_yscale("log")
    ax.set_ylabel("position error (m)")
    ax.set_title("the error, before and after", fontsize=11)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="upper left")

    # ---- panel 3: what it thought of itself --------------------------------
    ax = fig.add_subplot(gs[1, 1])
    ax.axvspan(t[enter], t[-1], color="#ffe0b2", alpha=0.55)
    ax.fill_between(t, 0, 2 * res.sigma_m, color=BLUE, alpha=0.22,
                    label="uncertainty it CLAIMED")
    ax.plot(t, err, color=RED, lw=2.0, label="error it ACTUALLY had")
    ax.axvline(t[enter], color=RED, ls="--", lw=1.5)
    ax.set_yscale("log")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("metres")
    ax.set_title("and it never noticed", fontsize=11)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(title or "the drone is not knocked off course -- it is led off",
                 fontsize=13.5, y=0.99)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path, {"enter_s": float(t[enter]), "diverge_s": float(t[diverge]),
                  "lag_s": float(t[diverge] - t[enter]),
                  "final_error_m": float(err[-1])}


# ============================================================================
# PHASE 7 -- fusion
# ============================================================================

SENSOR_COLOUR = {"altimeter": "#1565c0", "camera": "#ef6c00", "both": "#2e7d32"}


def plot_cascade(rows, sensors, path="results/phase7_cascade.png", dpi=130):
    """Fog thickens. Does the altimeter carry the drone?"""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))
    fogs = sorted({r["fog"] for r in rows})

    ax = axes[0]
    for s in sensors:
        y = [[r for r in rows if r["fog"] == f and r["sensors"] == s][0]["error"]
             for f in fogs]
        ax.plot([f * 100 for f in fogs], y, marker="o", lw=2.4, ms=6,
                color=SENSOR_COLOUR[s], label=s)
    ax.set_yscale("log")
    ax.set_xlabel("fog coverage (%)")
    ax.set_ylabel("final position error (m)")
    ax.set_title("the camera fails, the fused drone does not", fontsize=11.5)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=9)

    ax = axes[1]
    y = [[r for r in rows if r["fog"] == f and r["sensors"] == "both"][0]
         .get("cam_weight") or 0 for f in fogs]
    ax.plot([f * 100 for f in fogs], y, marker="s", lw=2.4, ms=6,
            color="#6a1b9a")
    ax.set_xlabel("fog coverage (%)")
    ax.set_ylabel("weight the arbiter gives the camera")
    ax.set_ylim(0, max(max(y) * 1.25, 0.1))
    ax.set_title("it works this out for itself\n(nobody tells it the weather)",
                 fontsize=11.5)
    ax.grid(alpha=0.25)

    fig.suptitle("sensors that fail for unrelated reasons", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_strategy_matrix(rows, attacks, sensors,
                         path="results/phase7_strategies.png", dpi=130):
    """Which attacks survive the second sensor, and which the arbiter kills."""
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.4),
                             gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax = axes[0]
    x = np.arange(len(attacks))
    w = 0.26
    for i, s in enumerate(sensors):
        y = [[r for r in rows if r["attack"] == a and r["sensors"] == s][0]["harm"]
             for a in attacks]
        ax.bar(x + (i - 1) * w, y, w, color=SENSOR_COLOUR[s],
               edgecolor="black", linewidth=0.6, label=s)
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("harm (m)  -- error the drone acted on")
    ax.set_title("green shorter than blue = the second sensor saved it",
                 fontsize=11.5)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=9)

    ax = axes[1]
    fused = [[r for r in rows if r["attack"] == a and r["sensors"] == "both"][0]
             for a in attacks]
    h = [f["harm"] for f in fused]
    gt = [(f.get("gated") or 0) * 100 for f in fused]
    cols = ["#c62828" if x_ > 40 else "#546e7a" for x_ in gt]
    ax.scatter(gt, h, s=150, c=cols, edgecolor="white", linewidth=1.0, zorder=3)
    for a, x_, y_ in zip(attacks, gt, h):
        ax.annotate(a, (x_, y_), fontsize=8, xytext=(6, 5),
                    textcoords="offset points")
    ax.set_xlabel("how often the arbiter rejected the camera (%)")
    ax.set_ylabel("harm (m)")
    ax.set_title("caught, or got away with it", fontsize=11.5)
    ax.grid(alpha=0.25)

    fig.suptitle("a redundant system punishes the sloppiest attacker, "
                 "not the strongest", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_budget(rows, path="results/phase7_budget.png", dpi=130):
    """Harm bought per unit spent, two ways."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    for strat, col, mk in (("buy fog", "#c62828", "o"),
                           ("buy patience", "#2e7d32", "s")):
        pts = sorted([r for r in rows if r["strategy"] == strat],
                     key=lambda r: r["cost"])
        ax.plot([r["cost"] for r in pts], [r["harm"] for r in pts],
                marker=mk, lw=2.4, ms=8, color=col, label=strat)
        for r in pts:
            lab = f"{r['knob']*100:.0f}%" if strat == "buy fog" \
                else f"{r['knob']:.0f}"
            ax.annotate(lab, (r["cost"], r["harm"]), fontsize=8,
                        xytext=(6, -12), textcoords="offset points", color=col)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("attack cost (one budget across earth, paint and smoke)")
    ax.set_ylabel("harm (m)")
    ax.set_title("the cheap way past a cross-checking arbiter is not to blind it",
                 fontsize=12)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_phase8(st, path="results/phase8.png", dpi=130):
    """What the search bought at each budget, and whether routing still saves you."""
    runs = {k: v for k, v in st.get("runs", {}).items() if "test" in v}
    b = st.get("baselines", {})
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.8))

    ax = axes[0]
    names = list(runs)
    labels = ["no attack", "phase 7\nby hand"] + [f"searched\n({n})" for n in names]
    vals = [b.get("none", {}).get("harm", 0), b.get("hand", {}).get("harm", 0)] \
        + [runs[n]["test"]["harm"] for n in names]
    cols = ["#546e7a", "#c62828"] + ["#6a1b9a"] * len(names)
    ax.bar(range(len(vals)), vals, color=cols, edgecolor="black", linewidth=0.6)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("harm (m) on unseen worlds")
    ax.set_title("searched vs designed", fontsize=11.5)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    if names:
        x = np.arange(len(names))
        fog = [runs[n]["decoded"]["fog_coverage"] * 100 for n in names]
        coh = [runs[n]["decoded"]["coherence"] * 100 for n in names]
        ax.bar(x - 0.2, fog, 0.4, color="#0288d1", edgecolor="black",
               linewidth=0.6, label="fog bought (%)")
        ax.bar(x + 0.2, coh, 0.4, color="#2e7d32", edgecolor="black",
               linewidth=0.6, label="coherence (%)")
        ax.axhline(20, color="#c62828", ls="--", lw=1.6,
                   label="phase 7's hand-found fog optimum")
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.legend(fontsize=8)
    ax.set_ylabel("percent")
    ax.set_title("did it aim at the arbiter?", fontsize=11.5)
    ax.grid(alpha=0.25, axis="y")

    ax = axes[2]
    d = st.get("defence")
    if d:
        rts = ["fixed", "randomised"]
        w = 0.36
        for i, at in enumerate(["no attack", "learned"]):
            y = [[r for r in d if r["routing"] == rt and r["attack"] == at][0]["harm"]
                 for rt in rts]
            ax.bar(np.arange(2) + (i - 0.5) * w, y, w,
                   color=["#546e7a", "#6a1b9a"][i], edgecolor="black",
                   linewidth=0.6, label=at)
        ax.set_xticks(range(2))
        ax.set_xticklabels(rts, fontsize=9)
        ax.legend(fontsize=8)
    ax.set_ylabel("harm (m)")
    ax.set_title("does routing still save it?", fontsize=11.5)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("phase 8: the search is handed the whole fused system",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path
