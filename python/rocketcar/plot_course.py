"""Draws the map of the full course from the layout that Unity exports (scripts/draw_course.sh).

    python -m rocketcar.plot_course configs/course_layout.json artifacts/course_plan/map
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle
from scipy.spatial import ConvexHull

from .style import BLUE, INK, INK_2, ORANGE, save

GREY = {"Wall": "#8b94a0", "Pillar": "#3d444d", "Ramp": "#b4bcc6"}
# For each obstacle, by its name in LevelCourse.Stages: its title, what to do there, where the label goes (m from its goal), and the way there from the one before.
STAGES = [
    ("Zigzag", "Zigzag", "weave through three\nrows of pillars", (4.4, 4.6), [(-34.5, -32), (-34.5, -27), (-32, -21.5), (-32, -18.5), (-29.5, -13), (-29.5, -10)]),
    ("Loop", "Ramp and loop", "all the way round,\n15 m up", (6.2, 1.0), [(-35, -5), (-35, 1)]),
    ("Wall", "Wall", "jump 3.5 m", (4.0, 6.5), [(-26, 38), (-12, 41), (0, 38)]),
    ("Ceiling", "Ceiling", "roll over, stick to it,\ntouch the mark,\n12 m up", (2.6, 0.5), []),
    ("Hole", "Hole", "fly through,\n3.8 × 2.6 m", (3.6, -4.5), [(0, -34), (12, -40), (26, -38), (32, -32)]),
    ("Slot", "Slot", "on its side,\n1.7 m wide", (3.2, 6.6), []),
    ("Parked", "Car park", "land in the one free bay", (-15.0, 16.0), []),
]


def footprint(corners) -> np.ndarray:
    points = np.array(corners)[:, [0, 2]]
    return points[ConvexHull(points).vertices]


def draw(layout: Path, out: Path) -> None:
    course = json.loads(layout.read_text())
    half_x, half_z = course["HalfSize"]
    fig, ax = plt.subplots(figsize=(10, 10.2))
    ax.add_patch(Rectangle((-half_x, -half_z), 2 * half_x, 2 * half_z, fc="#f3f4f6", ec="#c9ced5", lw=1.5, zorder=0))
    for block in course["Blocks"]:
        shape = footprint(block["Corners"])
        if block["Surface"] == "Ceiling":
            ax.add_patch(Polygon(shape, fc=BLUE, alpha=0.10, lw=0, zorder=1))
            ax.add_patch(Polygon(shape, fill=False, ec=BLUE, lw=1.4, ls=(0, (5, 4)), zorder=1))
        elif block["Surface"] != "Platform":
            ax.add_patch(Polygon(shape, fc=GREY[block["Surface"]], ec="white", lw=0.4, zorder=2))
    for vehicle in course["Vehicles"]:
        for box in vehicle["Boxes"][:1]:
            ax.add_patch(Polygon(footprint(box), fc="#c4cad2", ec="white", lw=0.8, zorder=2))

    starts = np.array(course["Starts"])[:, [0, 2]]
    low, high = starts.min(axis=0), starts.max(axis=0)
    ax.add_patch(Rectangle(low, *(high - low), fc=BLUE, alpha=0.25, lw=0, zorder=2))
    ax.text((low[0] + high[0]) / 2, low[1] + 1.0, "START, all cars together", ha="center", color=INK, fontsize=9.5, zorder=9)

    points = {}                 # of all goals that belong to an obstacle
    for goal in course["Goals"]:
        points.setdefault(goal["Obstacle"], []).append(goal["Point"])
    if [name for name in points if name != "Ramp"] != [stage[0] for stage in STAGES]:
        raise ValueError(f"the course has {', '.join(points)}, but {', '.join(stage[0] for stage in STAGES)} are described here")
    rows, position = [], np.array([(low[0] + high[0]) / 2, high[1] - 1.5])
    for number, (obstacle, name, what, offset, way) in enumerate(STAGES, 1):
        mine = points[obstacle]
        point = mine[len(mine) // 2] if obstacle == "Loop" else mine[-1]        # the top of the loop, and what comes last everywhere else
        goal = np.array([point[0], point[2]])
        # A gate that spans the lane may be crossed anywhere, so its number stands where the drawn way crosses it.
        path = np.array([position, *way, goal])
        ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=2.2, alpha=0.85, zorder=5, solid_joinstyle="round")
        a, b = path[-2], path[-1]
        ax.annotate("", a + 0.6 * (b - a), a + 0.45 * (b - a), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2), zorder=6)
        last = number == len(STAGES)
        ax.plot(*goal, "o", ms=19, color=ORANGE if last else BLUE, mec="white", mew=2, zorder=8)
        ax.text(*goal, str(number), color="white", weight="bold", ha="center", va="center", fontsize=10.5, zorder=9)
        box = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.88)
        ax.text(goal[0] + offset[0], goal[1] + offset[1], f"{name}", color=INK, weight="bold", fontsize=10, va="bottom", zorder=9, bbox=box)
        ax.text(goal[0] + offset[0], goal[1] + offset[1] - 0.5, what, color=INK_2, fontsize=8.8, va="top", zorder=9, bbox=box, linespacing=1.25)
        rows.append({"stage": number, "name": name, "x": goal[0], "z": goal[1], "height": point[1]})
        position = goal
    ax.set(xlim=(-half_x - 1, half_x + 1), ylim=(-half_z - 1, half_z + 1), aspect="equal", xlabel="x (m)", ylabel="z (m)")
    ax.grid(False)
    fig.text(0.012, 0.988, "The full course from above", va="top", weight="bold", fontsize=13, color=INK)
    fig.text(0.012, 0.01, f"Drawn from the level's own code. {2 * half_x:g} × {2 * half_z:g} m, {course['TimeLimit']:g} seconds. The blue line only shows the order of the goals; the cars find their own way.\n"
             "Dashed: ceiling, 12 m up. Light grey: parked cars. The last goal is the same bay for every car.", color=INK_2, fontsize=8.8, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.045, 1, 0.97))
    save(fig, out, pd.DataFrame(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("layout", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    draw(args.layout, args.out)


if __name__ == "__main__":
    main()
