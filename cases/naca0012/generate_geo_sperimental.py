"""
NACA 0012 — O-mesh strutturata, 5 boundary farfield separati.

Tag fisici (devono matchare il config del solver):
    1 = inlet         (quadrante sinistro,  theta [135°, 225°])
    2 = outlet        (quadrante destro,    theta [-45°,  45°])
    3 = airfoil       (estradosso + intradosso)
    4 = farfield_top  (quadrante alto,      theta [45°, 135°])
    5 = farfield_bot  (quadrante basso,     theta [225°, 315°])
    6 = fluid

Topologia: 2 blocchi transfiniti (upper/lower), radiali TE e LE.
Farfield: cerchio R_FAR con 6 Circle archi (cuts a 0/45/135/180/225/315).
I tagli a 0° e 180° servono per i radiali; quelli a 45/135/225/315
separano i quadranti BC.

Output: geometry_omesh.geo
"""

import math
from pathlib import Path

# =============================================================
# PARAMETRI
# =============================================================
NACA        = "0012"
CHORD       = 1.0
LE_X, LE_Y  = 0.0, 0.0

N_TAN       = 120          # nodi tangenziali per metà profilo
BUMP_TAN    = 0.08         # clustering LE/TE

N_NORMAL    = 100          # nodi radiali
PROGRESSION = 1.13         # crescita geometrica radiale

R_FAR       = 20.0
CENTER_X    = 0.5 * CHORD
CENTER_Y    = 0.0

RE_REF      = 1.0e6
Y_PLUS      = 1.0

TAG_INLET   = 1
TAG_OUTLET  = 2
TAG_AIRFOIL = 3
TAG_FFTOP   = 4
TAG_FFBOT   = 5
TAG_FLUID   = 6

OUTPUT = Path(__file__).parent / "geometry_omesh.geo"

# =============================================================
# HELPER
# =============================================================

def naca4_thickness(x, t=0.12):
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1036
    return 5.0 * t * (a0*math.sqrt(x) + a1*x + a2*x*x + a3*x**3 + a4*x**4)

def first_cell_target(re, yp=1.0):
    cf = 0.026 / re**(1.0/7.0)
    return yp / (re * math.sqrt(cf / 2.0))

def actual_first_cell(L, n_cells, r):
    if abs(r - 1.0) < 1e-12:
        return L / n_cells
    return L * (r - 1.0) / (r**n_cells - 1.0)

def split_outer_nodes(n_tan):
    """N_Q (archi 45°) e N_H (arco 90°) tali che
    N_Q + N_H + N_Q - 2 = n_tan + 1 (match airfoil)."""
    target = n_tan + 3   # 2*N_Q + N_H
    n_q = round(target * 0.25)
    n_h = target - 2 * n_q
    return n_q, n_h

# =============================================================
# MAIN
# =============================================================

def main():
    thickness = int(NACA[2:]) / 100.0
    N = N_TAN

    xs_u = [0.5 * (1.0 + math.cos(math.pi * i / N)) for i in range(N + 1)]
    ys_u = [naca4_thickness(x, thickness) for x in xs_u]
    upper = [(LE_X + x*CHORD, LE_Y + y*CHORD) for x, y in zip(xs_u, ys_u)]

    xs_l = list(reversed(xs_u))
    ys_l = [-naca4_thickness(x, thickness) for x in xs_l]
    lower = [(LE_X + x*CHORD, LE_Y + y*CHORD) for x, y in zip(xs_l, ys_l)]

    s2 = math.sqrt(2.0)
    pt_te_out = (CENTER_X + R_FAR,       CENTER_Y)
    pt_45     = (CENTER_X + R_FAR/s2,    CENTER_Y + R_FAR/s2)
    pt_135    = (CENTER_X - R_FAR/s2,    CENTER_Y + R_FAR/s2)
    pt_le_out = (CENTER_X - R_FAR,       CENTER_Y)
    pt_225    = (CENTER_X - R_FAR/s2,    CENTER_Y - R_FAR/s2)
    pt_315    = (CENTER_X + R_FAR/s2,    CENTER_Y - R_FAR/s2)
    pt_center = (CENTER_X,               CENTER_Y)

    P_TE     = 1
    P_LE     = N + 1
    P_TE_OUT = 2*N + 1
    P_45     = 2*N + 2
    P_135    = 2*N + 3
    P_LE_OUT = 2*N + 4
    P_225    = 2*N + 5
    P_315    = 2*N + 6
    P_CENTER = 2*N + 7

    N_Q, N_H = split_outer_nodes(N)

    y_target  = first_cell_target(RE_REF, Y_PLUS)
    L_radial  = (CENTER_X + R_FAR) - CHORD
    actual_y1 = actual_first_cell(L_radial, N_NORMAL - 1, PROGRESSION)
    yp_eff    = actual_y1 / y_target

    with open(OUTPUT, "w") as f:
        f.write(f"// NACA {NACA} O-mesh — 5 boundary farfield separati\n")
        f.write(f"// inlet={TAG_INLET}  outlet={TAG_OUTLET}  airfoil={TAG_AIRFOIL}"
                f"  top={TAG_FFTOP}  bot={TAG_FFBOT}  fluid={TAG_FLUID}\n")
        f.write(f"// y+ stimato ~{yp_eff:.2f}  |  {2*N*(N_NORMAL-1)} celle quad\n\n")

        # --- Estradosso (1..N+1) ---
        f.write("// Estradosso TE->LE\n")
        for i, (x, y) in enumerate(upper, start=1):
            f.write(f"Point({i}) = {{{x:.10f}, {y:.10f}, 0, 1.0}};\n")

        # --- Intradosso interni (N+2..2N) ---
        f.write("\n// Intradosso LE->TE (interni)\n")
        for k, (x, y) in enumerate(lower[1:N], start=1):
            f.write(f"Point({N+1+k}) = {{{x:.10f}, {y:.10f}, 0, 1.0}};\n")

        # --- Outer + centro ---
        f.write("\n// Outer circle points + centro\n")
        f.write(f"Point({P_TE_OUT}) = {{{pt_te_out[0]:.10f}, {pt_te_out[1]:.10f}, 0, 1.0}};  // 0\n")
        f.write(f"Point({P_45})     = {{{pt_45[0]:.10f},    {pt_45[1]:.10f},    0, 1.0}};  // 45\n")
        f.write(f"Point({P_135})    = {{{pt_135[0]:.10f},   {pt_135[1]:.10f},   0, 1.0}};  // 135\n")
        f.write(f"Point({P_LE_OUT}) = {{{pt_le_out[0]:.10f},{pt_le_out[1]:.10f},0, 1.0}};  // 180\n")
        f.write(f"Point({P_225})    = {{{pt_225[0]:.10f},   {pt_225[1]:.10f},   0, 1.0}};  // 225\n")
        f.write(f"Point({P_315})    = {{{pt_315[0]:.10f},   {pt_315[1]:.10f},   0, 1.0}};  // 315\n")
        f.write(f"Point({P_CENTER}) = {{{pt_center[0]:.10f},{pt_center[1]:.10f},0, 1.0}};  // center\n")

        # --- Curve profilo ---
        ids_u = list(range(1, N + 2))
        f.write(f"\nSpline(1) = {{{', '.join(map(str, ids_u))}}};  // estradosso\n")
        ids_l = [P_LE] + list(range(N+2, 2*N+1)) + [P_TE]
        f.write(f"Spline(2) = {{{', '.join(map(str, ids_l))}}};  // intradosso\n")

        # --- Archi outer ---
        f.write(f"\nCircle(3) = {{{P_TE_OUT},{P_CENTER},{P_45}}};    //   0->45  outlet-sup\n")
        f.write(f"Circle(4) = {{{P_45},{P_CENTER},{P_135}}};        //  45->135 top\n")
        f.write(f"Circle(5) = {{{P_135},{P_CENTER},{P_LE_OUT}}};   // 135->180 inlet-sup\n")
        f.write(f"Circle(6) = {{{P_LE_OUT},{P_CENTER},{P_225}}};   // 180->225 inlet-inf\n")
        f.write(f"Circle(7) = {{{P_225},{P_CENTER},{P_315}}};       // 225->315 bot\n")
        f.write(f"Circle(8) = {{{P_315},{P_CENTER},{P_TE_OUT}}};   // 315->360 outlet-inf\n")

        # --- Radiali ---
        f.write(f"\nLine(9)  = {{{P_TE}, {P_TE_OUT}}};  // TE-radial\n")
        f.write(f"Line(10) = {{{P_LE}, {P_LE_OUT}}};  // LE-radial\n")

        # --- Loops e superfici ---
        f.write("\nCurve Loop(1) = {9, 3, 4, 5, -10, -1};  // upper CCW\n")
        f.write("Plane Surface(1) = {1};\n")
        f.write("Curve Loop(2) = {-2, 10, 6, 7, 8, -9};  // lower CCW\n")
        f.write("Plane Surface(2) = {2};\n")

        # --- Transfinite ---
        f.write(f"\nTransfinite Curve {{1, 2}} = {N+1} Using Bump {BUMP_TAN};\n")
        f.write(f"Transfinite Curve {{3, 5, 6, 8}} = {N_Q};   // 45° archi\n")
        f.write(f"Transfinite Curve {{4, 7}} = {N_H};          // 90° archi top/bot\n")
        f.write(f"Transfinite Curve {{9, 10}} = {N_NORMAL} Using Progression {PROGRESSION};\n")
        f.write(f"Transfinite Surface {{1}} = {{{P_TE}, {P_TE_OUT}, {P_LE_OUT}, {P_LE}}};\n")
        f.write(f"Transfinite Surface {{2}} = {{{P_TE}, {P_LE}, {P_LE_OUT}, {P_TE_OUT}}};\n")
        f.write("Recombine Surface {1, 2};\n")

        # --- Physical groups ---
        f.write(f"\nPhysical Curve(\"inlet\",        {TAG_INLET}) = {{5, 6}};\n")
        f.write(f"Physical Curve(\"outlet\",       {TAG_OUTLET}) = {{3, 8}};\n")
        f.write(f"Physical Curve(\"airfoil\",      {TAG_AIRFOIL}) = {{1, 2}};\n")
        f.write(f"Physical Curve(\"farfield_top\", {TAG_FFTOP}) = {{4}};\n")
        f.write(f"Physical Curve(\"farfield_bot\", {TAG_FFBOT}) = {{7}};\n")
        f.write(f"Physical Surface(\"fluid\",      {TAG_FLUID}) = {{1, 2}};\n")

        f.write("\nMesh.MshFileVersion = 2.2;\n")
        f.write("Mesh.RecombinationAlgorithm = 1;\n")
        f.write("Mesh.ElementOrder = 1;\n")

    print(f"Generato: {OUTPUT}")
    print(f"  airfoil={TAG_AIRFOIL}  inlet={TAG_INLET}  outlet={TAG_OUTLET}  top={TAG_FFTOP}  bot={TAG_FFBOT}  fluid={TAG_FLUID}")
    print(f"  Outer: Circle arcs, {N_Q}/{N_H}/{N_Q} nodi su 45°/90°/45°")
    print(f"  {2*N*(N_NORMAL-1)} celle quad  |  y+ stimato ~{yp_eff:.2f}")

if __name__ == "__main__":
    main()