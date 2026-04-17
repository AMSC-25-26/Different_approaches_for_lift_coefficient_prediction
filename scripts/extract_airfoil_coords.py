#!/usr/bin/env python3
"""
Extract airfoil surface coordinates from a Gmsh .geo file and write them
in the Construct2D input format.

Input file convention (matches src/mesh/airfoil_2d.geo):
    Point(1..151)   = upper surface, LE (1) -> TE (151)
    Point(152..301) = lower surface, TE+1 -> last point near LE (301)
    Point(302..306) = farfield circle (SKIP)

Construct2D expects a single ordered loop starting and ending at the TE,
going counter-clockwise (upper first, then lower). We therefore reorder
the points into: TE -> LE along upper (reversed), LE -> TE along lower.
The last/first point may be duplicated to close the loop; Construct2D
handles a repeated trailing edge via its npointst/nwrap options.

Usage:
    python3 scripts/extract_airfoil_coords.py \
        --geo src/mesh/airfoil_2d.geo \
        --output src/mesh/airfoil_coords.dat
"""

import argparse
import re
import sys


def parse_geo(path):
    # Only the first 3 entries of a Point(...) are numeric x,y,z. The 4th
    # entry is the local mesh size, which can be a variable name (e.g.
    # `lc_airfoil`). We parse only x and y.
    pat = re.compile(r"^Point\((\d+)\)\s*=\s*\{\s*([^}]+)\s*\}")
    points = {}
    with open(path, "r") as fh:
        for line in fh:
            m = pat.match(line.strip())
            if not m:
                continue
            idx = int(m.group(1))
            raw = [x.strip() for x in m.group(2).split(",")]
            if len(raw) < 2:
                continue
            try:
                x = float(raw[0])
                y = float(raw[1])
            except ValueError:
                continue
            points[idx] = (x, y)
    return points


def extract_surface(points, upper_range=(1, 151), lower_range=(152, 301)):
    upper = []
    for i in range(upper_range[0], upper_range[1] + 1):
        if i in points:
            upper.append(points[i])
    lower = []
    for i in range(lower_range[0], lower_range[1] + 1):
        if i in points:
            lower.append(points[i])
    if not upper or not lower:
        raise RuntimeError(
            "Upper/lower surface points not found in .geo "
            f"(upper={len(upper)}, lower={len(lower)})"
        )
    return upper, lower


def build_construct2d_loop(upper, lower):
    # Construct2D convention: coordinate file starts at TE, runs upper
    # surface back to LE, then lower surface forward back to TE. The TE and
    # LE are each shared between upper/lower in the source .geo, so we
    # avoid duplicating them at the seam. The loop closes by writing the
    # TE point at both ends.
    # upper is LE -> TE; reversed it is TE -> LE.
    # lower is first-point-after-TE -> near-LE; reversed it is near-LE ->
    # near-TE. We concatenate and then append TE to close the loop.
    te = upper[-1]
    loop = list(reversed(upper)) + list(reversed(lower)) + [te]
    return loop


def write_construct2d(coords, out_path, airfoil_name="airfoil"):
    # Construct2D: first line is airfoil label, subsequent lines are
    # "<x> <y>" pairs — NO leading count.
    with open(out_path, "w") as fh:
        fh.write(f"{airfoil_name}\n")
        for x, y in coords:
            fh.write(f"  {x: .10f}  {y: .10f}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--geo", required=True, help="Input .geo file")
    ap.add_argument("--output", required=True, help="Output coordinates file")
    ap.add_argument("--upper-range", default="1,151",
                    help="Range of Point ids for upper surface (default: 1,151)")
    ap.add_argument("--lower-range", default="152,301",
                    help="Range of Point ids for lower surface (default: 152,301)")
    ap.add_argument("--name", default="airfoil",
                    help="Airfoil label to put on line 1 (default: 'airfoil')")
    args = ap.parse_args()

    ur = tuple(int(x) for x in args.upper_range.split(","))
    lr = tuple(int(x) for x in args.lower_range.split(","))

    pts = parse_geo(args.geo)
    print(f"Parsed {len(pts)} Point(..) entries from {args.geo}")

    upper, lower = extract_surface(pts, ur, lr)
    print(f"Upper surface: {len(upper)} points, "
          f"LE={upper[0]}, TE={upper[-1]}")
    print(f"Lower surface: {len(lower)} points, "
          f"first={lower[0]}, last={lower[-1]}")

    loop = build_construct2d_loop(upper, lower)
    write_construct2d(loop, args.output, airfoil_name=args.name)
    print(f"Wrote {len(loop)} coordinates to {args.output}")

    if abs(loop[0][0] - loop[-1][0]) > 1e-9 or abs(loop[0][1] - loop[-1][1]) > 1e-9:
        print("WARNING: first and last points differ (Construct2D wants a closed loop)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
