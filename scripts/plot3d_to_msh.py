#!/usr/bin/env python3
"""
Convert a Construct2D 2D Plot3D (.p3d) O-grid mesh to Gmsh MSH 2.2 format.

Input file layout (produced by Construct2D write_srf_grid for 2D):
    line 1 : imax jmax
    then   : imax*jmax x-values, in order
             ((x(i,j), i=imax..1,-1), j=1,jmax)
    then   : imax*jmax y-values, same order

Construct2D writes the grid with i reversed to guarantee positive cell
volumes, so we keep the on-disk ordering as the "new" i-direction.

O-grid closure: the first and last columns (new i=0 and i=imax-1) are
the same seam on the airfoil (ONE_TO_ONE wrap in the .nmf file). We
collapse them into a single column so the mesh is topologically closed.

Boundary IDs follow the existing airfoil_2d.msh convention:
    phys tag 1  = "airfoil"  (viscous wall, j=0)
    phys tag 2  = "farfield" (outer boundary, j=jmax-1)
    phys tag 100 = "fluid"   (2D domain)

Usage:
    python3 scripts/plot3d_to_msh.py \\
        --p3d src/mesh/airfoil_ogrid.p3d \\
        --output src/mesh/airfoil_ogrid.msh
"""

import argparse
import sys


def read_plot3d_2d(path):
    with open(path, "r") as fh:
        tokens = fh.read().split()
    it = iter(tokens)
    imax = int(next(it))
    jmax = int(next(it))
    n = imax * jmax
    xs = [float(next(it)) for _ in range(n)]
    ys = [float(next(it)) for _ in range(n)]
    # Reshape into X[j][i], Y[j][i] with 0-based indices.
    # File order is: outer j=1..jmax, inner i=imax..1 (reversed).
    # We keep the on-disk inner index as our new "i".
    X = [xs[j * imax:(j + 1) * imax] for j in range(jmax)]
    Y = [ys[j * imax:(j + 1) * imax] for j in range(jmax)]
    return imax, jmax, X, Y


def check_seam_closure(imax, jmax, X, Y, tol=1e-9):
    # The O-grid seam: new i=0 and new i=imax-1 should coincide for all j.
    max_dx = 0.0
    for j in range(jmax):
        dx = abs(X[j][0] - X[j][imax - 1])
        dy = abs(Y[j][0] - Y[j][imax - 1])
        d = (dx * dx + dy * dy) ** 0.5
        if d > max_dx:
            max_dx = d
    if max_dx > tol:
        print(f"WARNING: seam mismatch up to {max_dx:.3e} "
              f"(tol {tol:.1e}); collapsing anyway")
    else:
        print(f"Seam closure OK (max mismatch {max_dx:.3e}).")


def write_msh(out_path, imax, jmax, X, Y,
              wall_tag=1, far_tag=2, fluid_tag=100):
    # After seam collapse we have (imax-1) unique columns times jmax rows.
    ni = imax - 1
    nj = jmax

    def node_id(i, j):
        # 1-based Gmsh ids, wrap i modulo ni.
        return j * ni + (i % ni) + 1

    n_nodes = ni * nj
    n_quads = ni * (nj - 1)
    n_wall_lines = ni
    n_far_lines = ni
    n_elems = n_quads + n_wall_lines + n_far_lines

    with open(out_path, "w") as fh:
        fh.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
        fh.write("$PhysicalNames\n3\n")
        fh.write(f'1 {wall_tag} "airfoil"\n')
        fh.write(f'1 {far_tag} "farfield"\n')
        fh.write(f'2 {fluid_tag} "fluid"\n')
        fh.write("$EndPhysicalNames\n")

        fh.write("$Nodes\n")
        fh.write(f"{n_nodes}\n")
        for j in range(nj):
            for i in range(ni):
                nid = node_id(i, j)
                fh.write(f"{nid} {X[j][i]:.17g} {Y[j][i]:.17g} 0\n")
        fh.write("$EndNodes\n")

        fh.write("$Elements\n")
        fh.write(f"{n_elems}\n")
        eid = 0

        # Quad elements (volume): gmsh type 3, tags [phys, elementary].
        for j in range(nj - 1):
            for i in range(ni):
                eid += 1
                n1 = node_id(i,     j)
                n2 = node_id(i + 1, j)
                n3 = node_id(i + 1, j + 1)
                n4 = node_id(i,     j + 1)
                fh.write(
                    f"{eid} 3 2 {fluid_tag} 1 "
                    f"{n1} {n2} {n3} {n4}\n"
                )

        # Wall lines at j=0 (type 1, tag=wall_tag).
        for i in range(ni):
            eid += 1
            n1 = node_id(i,     0)
            n2 = node_id(i + 1, 0)
            fh.write(f"{eid} 1 2 {wall_tag} 2 {n1} {n2}\n")

        # Farfield lines at j=nj-1 (type 1, tag=far_tag).
        for i in range(ni):
            eid += 1
            n1 = node_id(i,     nj - 1)
            n2 = node_id(i + 1, nj - 1)
            fh.write(f"{eid} 1 2 {far_tag} 3 {n1} {n2}\n")

        fh.write("$EndElements\n")

    return n_nodes, n_quads, n_wall_lines + n_far_lines


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p3d", required=True,
                    help="Construct2D .p3d input (2D single block)")
    ap.add_argument("--output", required=True,
                    help="Output MSH 2.2 file")
    ap.add_argument("--seam-tol", type=float, default=1e-9,
                    help="Seam closure tolerance (default: 1e-9)")
    args = ap.parse_args()

    imax, jmax, X, Y = read_plot3d_2d(args.p3d)
    print(f"Read {args.p3d}: imax={imax} jmax={jmax}")

    check_seam_closure(imax, jmax, X, Y, tol=args.seam_tol)

    n_nodes, n_quads, n_lines = write_msh(args.output, imax, jmax, X, Y)
    print(f"Wrote {args.output}: {n_nodes} nodes, "
          f"{n_quads} quads, {n_lines} boundary lines")
    return 0


if __name__ == "__main__":
    sys.exit(main())
