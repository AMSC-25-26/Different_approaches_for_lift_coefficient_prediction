"""
Generate Gmsh .geo for NACA0012 with structured BL — Re=6e6 non-dimensional.

Non-dimensional parameters: rho=1, mu=1.667e-7, U=1, chord=1.
Domain: same as naca0012v3.msh (x=[-10,30], y=[-20,20]) → small A → GMRES OK.
Wall resolution: y+ = 1 at Re=6e6.

Physical tags (same as existing configs):
  1 = inlet, 2 = outlet, 3 = airfoil, 4 = farfield_top, 5 = farfield_bot

Output: geometry_bl_re6e6.geo
Run:    gmsh geometry_bl_re6e6.geo -2 -o naca0012_bl_re6e6.msh -format msh2
"""

import math
from pathlib import Path

# Non-dimensional simulation parameters
U_INF  = 1.0
RHO    = 1.0
MU     = 1.667e-7
RE     = RHO * U_INF * 1.0 / MU  # = 5.999e6

# BL first-cell sizing for y+ = 1
CF     = 0.026 / RE**0.143
U_TAU  = U_INF * math.sqrt(CF / 2.0)
Y_PLUS = 1.0
Y1     = Y_PLUS * MU / (RHO * U_TAU)

BL_RATIO     = 1.25
BL_THICKNESS = 0.015

n_layers = math.log(1 + BL_THICKNESS * (BL_RATIO - 1) / Y1) / math.log(BL_RATIO)
print(f"Re     = {RE:.3e}")
print(f"y1     = {Y1:.3e} chord  (y+ = {Y_PLUS})")
print(f"layers = {n_layers:.0f}  (ratio {BL_RATIO}, thickness {BL_THICKNESS})")

# Airfoil
NACA_DIGITS = "0012"
N_PANELS    = 100
CHORD       = 1.0
LE_X, LE_Y  = 0.0, 0.0

# Domain — same compact size as naca0012v3.msh, NOT 500c NASA domain
X_IN  = -10.0
X_OUT =  30.0
Y_BOT = -20.0
Y_TOP =  20.0

# Mesh sizes
LC_TE   = 0.005
LC_LE   = 0.002
LC_WALL = 0.004
LC_FAR  = 2.0

DIST_MIN       = 0.08
DIST_MAX       = 1.5
TRANS_SIZE_MIN = 0.008
TRANS_SIZE_MAX = LC_FAR

OUTPUT = Path(__file__).parent / "geometry_bl_re6e6.geo"

def naca_yt(x, t=0.12):
    a = [0.2969, -0.1260, -0.3516, 0.2843, -0.1036]
    return 5*t*(a[0]*math.sqrt(x)+a[1]*x+a[2]*x**2+a[3]*x**3+a[4]*x**4)

def cosine_pts(n):
    return [0.5*(1-math.cos(i*math.pi/(n-1))) for i in range(n)]

t_naca = int(NACA_DIGITS[2:]) / 100.0
xc = cosine_pts(N_PANELS + 1)
yt = [naca_yt(xi, t_naca) for xi in xc]

xu = [xi*CHORD+LE_X for xi in reversed(xc)]
yu = [yi*CHORD+LE_Y for yi in reversed(yt)]
xl = [xi*CHORD+LE_X for xi in xc]
yl = [-yi*CHORD+LE_Y for yi in yt]

n_upper          = N_PANELS + 1   # 101
n_lower_interior = N_PANELS - 1   # 99
n_pts            = n_upper + n_lower_interior  # 200

id_TE = 1
id_LE = n_upper  # 101

with open(OUTPUT, "w") as f:
    w = f.write

    w(f"// NACA{NACA_DIGITS} — BL mesh Re=6e6 non-dimensional (compact domain)\n")
    w(f"// y+ = {Y_PLUS},  y1 = {Y1:.3e} chord,  Re = {RE:.3e}\n")
    w(f"// Domain: x=[{X_IN},{X_OUT}], y=[{Y_BOT},{Y_TOP}]  (same as naca0012v3)\n\n")

    w(f"lc_TE   = {LC_TE};\n")
    w(f"lc_LE   = {LC_LE};\n")
    w(f"lc_wall = {LC_WALL};\n")
    w(f"lc_far  = {LC_FAR};\n\n")

    # Upper surface (TE→LE)
    w("// Upper surface  (TE -> LE)\n")
    for i in range(n_upper):
        pid = i + 1
        xi, yi = xu[i], yu[i]
        dist_TE = math.hypot(xi - (LE_X+CHORD), yi - LE_Y)
        dist_LE = math.hypot(xi - LE_X, yi - LE_Y)
        lc = "lc_TE" if dist_TE < 0.02 else ("lc_LE" if dist_LE < 0.02 else "lc_wall")
        w(f"Point({pid}) = {{{xi:.8f}, {yi:.8f}, 0, {lc}}};\n")

    # Lower surface interior
    w("\n// Lower surface interior  (past LE -> before TE)\n")
    for j in range(n_lower_interior):
        pid = n_upper + 1 + j
        xi, yi = xl[j + 1], yl[j + 1]
        dist_TE = math.hypot(xi - (LE_X+CHORD), yi - LE_Y)
        dist_LE = math.hypot(xi - LE_X, yi - LE_Y)
        lc = "lc_TE" if dist_TE < 0.02 else ("lc_LE" if dist_LE < 0.02 else "lc_wall")
        w(f"Point({pid}) = {{{xi:.8f}, {yi:.8f}, 0, {lc}}};\n")

    # Splines
    upper_ids = ",".join(str(i) for i in range(1, n_upper + 1))
    lower_ids = (
        str(id_LE) + "," +
        ",".join(str(i) for i in range(n_upper + 1, n_upper + 1 + n_lower_interior)) +
        "," + str(id_TE)
    )
    w(f"\n// Two open splines sharing TE ({id_TE}) and LE ({id_LE})\n")
    w(f"Spline(1) = {{{upper_ids}}};   // upper: TE -> LE\n")
    w(f"Spline(6) = {{{lower_ids}}};   // lower: LE -> TE\n\n")

    # Tunnel corners
    b = n_pts
    w("// Tunnel corners\n")
    w(f"Point({b+1}) = {{{X_IN},  {Y_BOT}, 0, lc_far}};\n")
    w(f"Point({b+2}) = {{{X_OUT}, {Y_BOT}, 0, lc_far}};\n")
    w(f"Point({b+3}) = {{{X_OUT}, {Y_TOP}, 0, lc_far}};\n")
    w(f"Point({b+4}) = {{{X_IN},  {Y_TOP}, 0, lc_far}};\n\n")

    w("// Tunnel edges\n")
    w(f"Line(2) = {{{b+1}, {b+2}}};  // farfield_bot\n")
    w(f"Line(3) = {{{b+2}, {b+3}}};  // outlet\n")
    w(f"Line(4) = {{{b+3}, {b+4}}};  // farfield_top\n")
    w(f"Line(5) = {{{b+4}, {b+1}}};  // inlet\n\n")

    w("// Surface with airfoil hole\n")
    w("Curve Loop(1) = {2, 3, 4, 5};\n")
    w("Curve Loop(2) = {1, 6};\n")
    w("Plane Surface(1) = {1, 2};\n\n")

    # Transition field
    w("Field[1] = Distance;\n")
    w("Field[1].CurvesList = {1, 6};\n")
    w("Field[1].NumPointsPerCurve = 300;\n\n")
    w("Field[2] = Threshold;\n")
    w("Field[2].InField  = 1;\n")
    w(f"Field[2].SizeMin  = {TRANS_SIZE_MIN};\n")
    w(f"Field[2].SizeMax  = {TRANS_SIZE_MAX};\n")
    w(f"Field[2].DistMin  = {DIST_MIN};\n")
    w(f"Field[2].DistMax  = {DIST_MAX};\n\n")
    w("Background Field = 2;\n\n")

    # BoundaryLayer
    w(f"// BL: y1={Y1:.3e},  ratio={BL_RATIO},  thickness={BL_THICKNESS},  ~{n_layers:.0f} layers\n")
    w("Field[3] = BoundaryLayer;\n")
    w("Field[3].CurvesList      = {1, 6};\n")
    w(f"Field[3].Size            = {Y1:.6e};\n")
    w(f"Field[3].Ratio           = {BL_RATIO};\n")
    w(f"Field[3].Thickness       = {BL_THICKNESS};\n")
    w("Field[3].Quads           = 1;\n")
    w("Field[3].AnisoMax        = 1000;\n")
    w("Field[3].IntersectMetrics = 0;\n\n")
    w("BoundaryLayer Field = 3;\n\n")

    # Physical groups — same tags as existing configs (1,2,3,4,5)
    w("Physical Curve(\"inlet\", 1)         = {5};\n")
    w("Physical Curve(\"outlet\", 2)        = {3};\n")
    w("Physical Curve(\"airfoil\", 3)       = {1, 6};\n")
    w("Physical Curve(\"farfield_top\", 4)  = {4};\n")
    w("Physical Curve(\"farfield_bot\", 5)  = {2};\n")
    w("Physical Surface(\"fluid\", 6)       = {1};\n\n")

    # Mesh options
    w("Mesh.MshFileVersion = 2.2;\n")
    w("Mesh.Algorithm = 5;\n")
    w("Mesh.RecombinationAlgorithm = 3;\n")
    w("Recombine Surface {1};\n")
    w("Mesh.Smoothing = 10;\n")

print(f"\nGenerated: {OUTPUT}")
print(f"Run: ~/.local/bin/gmsh {OUTPUT.name} -2 -o naca0012_bl_re6e6.msh -format msh2")
