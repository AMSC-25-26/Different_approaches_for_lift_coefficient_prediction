"""
Coarse mesh of mesh_oldbutcorrect tuned for Cl-only extraction.

Rationale: Cl comes from pressure integration over the airfoil surface.
It is far less sensitive to near-wall resolution than Cd (skin friction).
We can therefore:
    - coarsen LC_WALL x3  (0.0035 -> 0.010)
    - coarsen LE/TE  x4   (0.001  -> 0.004)
    - coarsen farfield x3 (0.78   -> 2.5)
    - shrink transition zone (DistMax 4.0 -> 1.5)
    - reduce airfoil panels (100 -> 60)
The wake is intentionally not treated with a special local refinement box.
Expected: ~10 000-15 000 nodes vs 52 000 in mesh_oldbutcorrect.

Output: geometry_coarse_cl.geo  ->  mesh_coarse_cl.msh
"""

import math
from pathlib import Path

NACA_DIGITS = "0012"
N_PANELS    = 60        # 100 in oldbutcorrect — fewer pts OK for pressure
CHORD       = 1.0
LE_X, LE_Y  = 0.0, 0.0

X_INLET  = -10.0
X_OUTLET =  30.0
Y_BOTTOM = -20.0
Y_TOP    =  20.0

LC_TE   = 0.004   # was 0.001
LC_LE   = 0.004   # was 0.001
LC_WALL = 0.010   # was 0.0035  — Cl insensitive to near-wall detail
LC_FAR  = 2.5     # was 0.78

DIST_MIN = 0.02   # was 0.01
DIST_MAX = 1.5    # was 4.0   — no wake box needed for Cl

OUTPUT = Path(__file__).parent / "geometry_coarse_cl.geo"


def naca_thickness(x, t=0.12):
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1036
    return 5.0 * t * (a0*math.sqrt(x) + a1*x + a2*x**2 + a3*x**3 + a4*x**4)

def cosine_distribution(n):
    if n < 2:
        return [0.0]
    return [0.5*(1.0 - math.cos(i*math.pi/(n-1))) for i in range(n)]


x = cosine_distribution(N_PANELS + 1)
y = [naca_thickness(xi, t=int(NACA_DIGITS[2:])/100.0) for xi in x]

x_all = x[::-1] + x[1:]
y_all = y[::-1] + [-yi for yi in y[1:]]
x_all = [xi*CHORD + LE_X for xi in x_all]
y_all = [yi*CHORD + LE_Y for yi in y_all]
n_airfoil = len(x_all)

with open(OUTPUT, "w") as f:
    f.write(f"// NACA{NACA_DIGITS} coarse mesh — Cl only\n")
    f.write(f"// Coarsened from mesh_oldbutcorrect for lift-coefficient extraction\n\n")

    f.write(f"lc_TE   = {LC_TE};\n")
    f.write(f"lc_LE   = {LC_LE};\n")
    f.write(f"lc_wall = {LC_WALL};\n")
    f.write(f"lc_far  = {LC_FAR};\n\n")

    f.write("// Airfoil points\n")
    for i, (xi, yi) in enumerate(zip(x_all, y_all), start=1):
        dist_LE = math.hypot(xi - LE_X,          yi - LE_Y)
        dist_TE = math.hypot(xi - (LE_X+CHORD),  yi - LE_Y)
        if dist_TE < 0.002:
            lc = "lc_TE"
        elif dist_LE < 0.008:
            lc = "lc_LE"
        else:
            lc = "lc_wall"
        f.write(f"Point({i}) = {{{xi:.8f}, {yi:.8f}, 0, {lc}}};\n")

    pts = ",".join(str(i) for i in range(1, n_airfoil+1)) + ",1"
    f.write(f"\nSpline(1) = {{{pts}}};\n\n")

    base = n_airfoil
    f.write(f"Point({base+1}) = {{{X_INLET},  {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+2}) = {{{X_OUTLET}, {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+3}) = {{{X_OUTLET}, {Y_TOP},    0, lc_far}};\n")
    f.write(f"Point({base+4}) = {{{X_INLET},  {Y_TOP},    0, lc_far}};\n\n")

    f.write(f"Line(2) = {{{base+1}, {base+2}}};\n")
    f.write(f"Line(3) = {{{base+2}, {base+3}}};\n")
    f.write(f"Line(4) = {{{base+3}, {base+4}}};\n")
    f.write(f"Line(5) = {{{base+4}, {base+1}}};\n\n")

    f.write("Curve Loop(1) = {2, 3, 4, 5};\n")
    f.write("Curve Loop(2) = {1};\n")
    f.write("Plane Surface(1) = {1, 2};\n\n")

    f.write("Field[1] = Distance;\n")
    f.write("Field[1].CurvesList = {1};\n")
    f.write("Field[1].Sampling = 100;\n\n")

    f.write("Field[2] = Threshold;\n")
    f.write("Field[2].InField = 1;\n")
    f.write("Field[2].SizeMin = lc_wall;\n")
    f.write("Field[2].SizeMax = lc_far;\n")
    f.write(f"Field[2].DistMin = {DIST_MIN};\n")
    f.write(f"Field[2].DistMax = {DIST_MAX};\n\n")
    f.write("Background Field = 2;\n\n")

    f.write("Physical Curve(\"inlet\", 1)         = {5};\n")
    f.write("Physical Curve(\"outlet\", 2)        = {3};\n")
    f.write("Physical Curve(\"airfoil\", 3)       = {1};\n")
    f.write("Physical Curve(\"farfield_top\", 4)  = {4};\n")
    f.write("Physical Curve(\"farfield_bot\", 5)  = {2};\n")
    f.write("Physical Surface(\"fluid\", 6)       = {1};\n\n")

    f.write("Mesh.MshFileVersion = 2.2;\n")
    f.write("Mesh.Algorithm = 5;\n")
    f.write("Mesh.RecombinationAlgorithm = 3;\n")
    f.write("Recombine Surface {1};\n")

print(f"Generated {OUTPUT}")
print(f"  Airfoil points: {n_airfoil}  (was 200 in oldbutcorrect)")
print(f"  LC_WALL={LC_WALL}  LC_FAR={LC_FAR}  DistMax={DIST_MAX}")
