#!/usr/bin/env python3
"""Plot the pure_pursuit.py test paths, and how the controller would drive them.

Runs on your PC (no ROS needed); only matplotlib is required.

    python robot/plot_paths.py                         # all test paths + simulation
    python robot/plot_paths.py sharp_right             # just one path
    python robot/plot_paths.py sharp_right --lookahead 0.2
    python robot/plot_paths.py --no-sim                # paths only
    python robot/plot_paths.py --save paths.png        # save instead of showing

Compare with a real run: drive on the robot with
    python3 pure_pursuit.py --test sharp_right --log run.csv
copy run.csv to the PC, then
    python robot/plot_paths.py sharp_right --log run.csv
Runs made with --path-frame map are plotted with the SLAM correction applied
(where the robot was on the map), otherwise the raw odometry is shown.

Coordinates are in the robot's start frame: x = forward, y = left, metres.
The simulation is an ideal robot (no wheel slip, no delay), so the real robot
will deviate more, especially in turns.
"""

import argparse
import csv
import math
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pure_pursuit import TEST_PATHS, PurePursuitCore, make_test_path  # noqa: E402


def simulate(core, start=(0.0, 0.0, 0.0), dt=0.05, t_max=60.0):
    """Drive an ideal differential-drive robot with the controller.
    Returns (trajectory [(x, y)], duration [s], max distance to path [m], reached goal)."""
    x, y, yaw = start
    traj, max_cte, t = [(x, y)], 0.0, 0.0
    while t < t_max:
        v, w, info = core.compute(x, y, yaw)
        if info["done"]:
            return traj, t, max_cte, True
        max_cte = max(max_cte, info["cte"])
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += w * dt
        traj.append((x, y))
        t += dt
    return traj, t, max_cte, False


def _compose(a, b):
    """Pose a followed by pose b (2D: x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2])


def _inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


def load_log(filename):
    """Read a pure_pursuit.py --log file and move it into the start frame.

    Runs with --path-frame map log the SLAM correction (corr_x/y/yaw = odom <- map).
    Then the robot pose is first moved onto the map (map <- odom <- robot), so the
    plot shows where SLAM thinks the robot really was - not raw, drifting odometry.

    Returns (trajectory [(x, y)], stats dict)."""
    with open(filename) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return [], {}
    has_corr = "corr_x" in rows[0] and any(
        float(r["corr_x"]) or float(r["corr_y"]) or float(r["corr_yaw"]) for r in rows)
    poses = []
    for r in rows:
        pose = (float(r["x"]), float(r["y"]), float(r["yaw"]))
        if has_corr:
            odom_from_map = (float(r["corr_x"]), float(r["corr_y"]), float(r["corr_yaw"]))
            pose = _compose(_inverse(odom_from_map), pose)  # pose on the map
        poses.append(pose)
    start_inv = _inverse(poses[0])
    traj = [_compose(start_inv, p)[:2] for p in poses]
    cte = [float(r["cte"]) for r in rows]
    yaw_turn = math.degrees(poses[-1][2] - poses[0][2])
    stats = {
        "frame": "map (SLAM-corrected)" if has_corr else "odom",
        "duration": float(rows[-1]["t"]) - float(rows[0]["t"]),
        "mean_cte": sum(cte) / len(cte),
        "max_cte": max(cte),
        "turned_deg": (yaw_turn + 180.0) % 360.0 - 180.0,
    }
    return traj, stats


def main():
    p = argparse.ArgumentParser(description="Plot pure_pursuit.py test paths.")
    p.add_argument("paths", nargs="*",
                   help=f"which paths to plot (default: all of {', '.join(TEST_PATHS)})")
    p.add_argument("--no-sim", action="store_true", help="don't simulate the controller")
    p.add_argument("--log", help="CSV log from a real run to overlay (needs one path)")
    p.add_argument("--save", help="save the figure to this file instead of showing it")
    # Same controller settings as pure_pursuit.py, so you can try them here first.
    p.add_argument("--v-max", type=float, default=0.3)
    p.add_argument("--w-max", type=float, default=1.0)
    p.add_argument("--lookahead", type=float, default=0.4)
    p.add_argument("--r-min", type=float, default=0.5)
    args = p.parse_args()

    names = args.paths or TEST_PATHS
    unknown = [n for n in names if n not in TEST_PATHS]
    if unknown:
        p.error(f"unknown path {unknown}; choose from {', '.join(TEST_PATHS)}")
    if args.log and len(names) != 1:
        p.error("--log needs exactly one path name, e.g.: sharp_right --log run.csv")

    cols = min(len(names), 2)
    rows = math.ceil(len(names) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), squeeze=False)

    for ax, name in zip(axes.flat, names):
        core = PurePursuitCore(v_max=args.v_max, w_max=args.w_max,
                               lookahead=args.lookahead, r_min=args.r_min)
        core.set_path(make_test_path(name))  # resampled to 5 cm, as on the robot
        px, py = zip(*core.path)

        ax.plot(px, py, ".", ms=3, color="tab:blue", label="path (5 cm points)")
        ax.plot(px[-1], py[-1], "*", ms=14, color="tab:red", label="goal")
        ax.annotate("", xy=(0.25, 0), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
        ax.plot(0, 0, "o", color="black", label="start (arrow = heading)")
        title = name

        if not args.no_sim:
            traj, t, max_cte, ok = simulate(core)
            ax.plot(*zip(*traj), "-", color="tab:orange", lw=2, label="simulated robot")
            title += (f"\nsim: {t:.1f} s, max dist to path {max_cte * 100:.0f} cm"
                      + ("" if ok else ", GOAL NOT REACHED"))

        if args.log:
            log, st = load_log(args.log)
            if log:
                ax.plot(*zip(*log), "-", color="tab:green", lw=2,
                        label=f"real robot, {st['frame']}")
                ax.plot(*log[-1], "s", color="tab:green", ms=7)
                title += (f"\nreal: {st['duration']:.1f} s, dist to path mean "
                          f"{st['mean_cte'] * 100:.0f} cm / max {st['max_cte'] * 100:.0f} cm, "
                          f"turned {st['turned_deg']:.0f} deg")
                print(f"{args.log}: pose source {st['frame']}, {st['duration']:.1f} s, "
                      f"distance to path mean {st['mean_cte'] * 100:.1f} cm, "
                      f"max {st['max_cte'] * 100:.1f} cm, total turn {st['turned_deg']:.1f} deg")

        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x forward [m]")
        ax.set_ylabel("y left [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.4)
        ax.legend(fontsize=8, loc="best")

    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")

    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=120)
        print(f"Saved {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
