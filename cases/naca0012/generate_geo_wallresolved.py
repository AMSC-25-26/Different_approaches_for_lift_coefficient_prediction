"""
Generate Gmsh .geo file for NACA0012 with wall-resolved mesh — ALL TRIANGLES.

Strategy: Use Distance + Threshold fields to create extremely fine
elements near the wall (dy ~ 5.4e-6 m for y+ ≈ 1) with aggressive
growth ratio to keep total cell count manageable.

No BoundaryLayer field needed — pure unstructured simplex mesh.
Compatible with lifex "Element type = Tet".

Output: cases/naca0012/geometry_wallresolved.geo
"""

import math
from pathlib import Path

# ---------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------
NACA_DIGITS = "0012"
N_PANELS = 200                    # many points for fine LE/TE resolution
CHORD = 1.0
LE_X, LE_Y = 0.0, 0.0

# Domain
X_INLET  = -10.0
X_OUTLET = 30.0
Y_BOTTOM = -20.0
Y_TOP    = 20.0

# Target wall resolution
# For y+ ≈ 1 at Re = 5.1M: dy = 5.4e-6 m
# But in a pure tri mesh, this would create ~370k surface elements
# which explodes the mesh. So we target y+ ≈ 30 (wall function range)
# with dy = 1.6e-4 m — still captures BL much better than current mesh
# (which has dy ≈ 0.005, i.e. y+ ≈ 500)

# Actually, let's find the sweet spot:
# y+ = 30:  dy = 1.6e-4, surface pts ~ 2/1.6e-4 = 12,500 — too many
# y+ = 50:  dy = 2.7e-4, surface pts ~ 2/2.7e-4 = 7,400  — borderline
# y+ = 100: dy = 5.4e-4, surface pts ~ 2/5.4e-4 = 3,700  — manageable

# For a practical tri mesh: target y+ ~ 30-50 with aggressive growth
# Using N_PANELS=200 on the airfoil and Distance field for near-wall sizing

# y+ estimates
rho = 0.74
U_inf = 112.0
mu = 1.62e-5
Re = rho * U_inf * CHORD / mu
Cf = 0.058 * Re**(-0.2)
u_tau = math.sqrt(0.5 * Cf * rho * U_inf**2 / rho)

dy_yp1  = 1.0 * mu / (u_tau * rho)   # 5.4e-6
dy_yp30 = 30.0 * mu / (u_tau * rho)  # 1.6e-4
dy_yp5  = 5.0 * mu / (u_tau * rho)   # 2.7e-5

# The key insight: we DON'T need lc_wall = dy.
# The surface mesh spacing (along the airfoil) can be much larger than dy.
# We need the WALL-NORMAL spacing to be dy.
# In an isotropic tri mesh, the smallest element size sets BOTH tangential and normal.
# So for y+=1 with isotropic tris, we need lc_surface = dy = 5.4e-6 → too many points.
#
# BUT: if we accept y+=5 (still in viscous sublayer), dy = 2.7e-5
# With N_PANELS=200 points, the tangential spacing is ~2/200 = 0.01
# The Distance field will create a transition from 2.7e-5 near the wall to 0.01
# 
# For y+=30 (log layer, common for wall functions):
# dy = 1.6e-4, tangential spacing = 0.01
# Aspect ratio = 0.01 / 1.6e-4 ≈ 60 — high but acceptable for implicit solver

# Let's target y+ ≈ 30 as a practical compromise
TARGET_YP = 30
DY_WALL = TARGET_YP * mu / (u_tau * rho)

# Mesh sizes
LC_SURFACE = 0.005                # tangential spacing on airfoil
LC_TE   = 0.001                   # trailing edge (finer)
LC_LE   = 0.001                   # leading edge (finer)
LC_WAKE = 0.15                    # wake region — relaxed (no strong turbulence expected)
LC_MID  = 0.08                    # intermediate region (between profile and far-field)
LC_FAR  = 1.0                     # far field

OUTPUT = Path(__file__).parent / "geometry_wallresolved.geo"

# ---------------------------------------------------------------
# NACA 4-digit thickness distribution
# ---------------------------------------------------------------
def naca_thickness(x, t=0.12):
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1036
    return 5.0 * t * (a0 * math.sqrt(x) + a1*x + a2*x**2 + a3*x**3 + a4*x**4)

def cosine_distribution(n_points):
    if n_points < 2:
        return [0.0]
    step = math.pi / (n_points - 1)
    return [0.5 * (1.0 - math.cos(i * step)) for i in range(n_points)]

# Generate points
x_norm = cosine_distribution(N_PANELS + 1)
t_ratio = int(NACA_DIGITS[2:]) / 100.0
y_half = [naca_thickness(xi, t=t_ratio) for xi in x_norm]

# Upper surface: TE → LE
x_upper = list(reversed(x_norm[1:-1]))
y_upper = list(reversed(y_half[1:-1]))

# Lower surface: LE → TE
x_lower = x_norm[1:-1]
y_lower = [-yi for yi in y_half[1:-1]]

# Scale to chord
x_upper = [xi * CHORD + LE_X for xi in x_upper]
y_upper = [yi * CHORD + LE_Y for yi in y_upper]
x_lower = [xi * CHORD + LE_X for xi in x_lower]
y_lower = [yi * CHORD + LE_Y for yi in y_lower]

# Key points
TE_x = LE_X + CHORD
TE_y = LE_Y
LE_x_pt = LE_X
LE_y_pt = LE_Y

n_upper_interior = len(x_upper)
n_lower_interior = len(x_lower)

# ---------------------------------------------------------------
# Write .geo file
# ---------------------------------------------------------------
with open(OUTPUT, "w") as f:
    f.write(f"// NACA{NACA_DIGITS} airfoil — wall-resolved TRI mesh (y+ ≈ {TARGET_YP})\n")
    f.write(f"// Pure triangular mesh, compatible with lifex Element type = Tet\n")
    f.write(f"// dy_wall = {DY_WALL:.2e} m, y+ target = {TARGET_YP}\n\n")

    f.write("// Mesh sizes\n")
    f.write(f"lc_TE   = {LC_TE};\n")
    f.write(f"lc_LE   = {LC_LE};\n")
    f.write(f"lc_surf = {LC_SURFACE};\n")
    f.write(f"lc_wake = {LC_WAKE};\n")
    f.write(f"lc_mid  = {LC_MID};\n")
    f.write(f"lc_far  = {LC_FAR};\n\n")

    # TE point
    pid = 1
    f.write(f"// Trailing edge\n")
    f.write(f"Point({pid}) = {{{TE_x:.10f}, {TE_y:.10f}, 0, lc_TE}};\n")

    # Upper surface interior points
    f.write(f"\n// Upper surface (TE→LE), {n_upper_interior} interior points\n")
    for xi, yi in zip(x_upper, y_upper):
        pid += 1
        dist_LE = math.hypot(xi - LE_x_pt, yi - LE_y_pt)
        dist_TE = math.hypot(xi - TE_x, yi - TE_y)
        if dist_LE < 0.02 or dist_TE < 0.02:
            lc = "lc_LE"
        else:
            lc = "lc_surf"
        f.write(f"Point({pid}) = {{{xi:.10f}, {yi:.10f}, 0, {lc}}};\n")

    # LE point
    pid += 1
    p_le = pid
    f.write(f"\n// Leading edge\n")
    f.write(f"Point({pid}) = {{{LE_x_pt:.10f}, {LE_y_pt:.10f}, 0, lc_LE}};\n")

    # Lower surface interior points
    f.write(f"\n// Lower surface (LE→TE), {n_lower_interior} interior points\n")
    for xi, yi in zip(x_lower, y_lower):
        pid += 1
        dist_LE = math.hypot(xi - LE_x_pt, yi - LE_y_pt)
        dist_TE = math.hypot(xi - TE_x, yi - TE_y)
        if dist_LE < 0.02 or dist_TE < 0.02:
            lc = "lc_LE"
        else:
            lc = "lc_surf"
        f.write(f"Point({pid}) = {{{xi:.10f}, {yi:.10f}, 0, {lc}}};\n")

    last_airfoil_pt = pid

    # Upper spline: TE → ... → LE
    upper_pts = [1] + list(range(2, 2 + n_upper_interior)) + [p_le]
    upper_str = ",".join(str(p) for p in upper_pts)
    f.write(f"\n// Upper surface spline\n")
    f.write(f"Spline(1) = {{{upper_str}}};\n")

    # Lower spline: LE → ... → TE
    lower_pts = [p_le] + list(range(p_le + 1, last_airfoil_pt + 1)) + [1]
    lower_str = ",".join(str(p) for p in lower_pts)
    f.write(f"// Lower surface spline\n")
    f.write(f"Spline(2) = {{{lower_str}}};\n\n")

    # Tunnel corners
    base = last_airfoil_pt
    f.write("// Tunnel corners\n")
    f.write(f"Point({base+1}) = {{{X_INLET},  {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+2}) = {{{X_OUTLET}, {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+3}) = {{{X_OUTLET}, {Y_TOP},    0, lc_far}};\n")
    f.write(f"Point({base+4}) = {{{X_INLET},  {Y_TOP},    0, lc_far}};\n\n")

    f.write("// Tunnel edges\n")
    f.write(f"Line(3) = {{{base+1}, {base+2}}};  // bottom\n")
    f.write(f"Line(4) = {{{base+2}, {base+3}}};  // right (outlet)\n")
    f.write(f"Line(5) = {{{base+3}, {base+4}}};  // top\n")
    f.write(f"Line(6) = {{{base+4}, {base+1}}};  // left (inlet)\n\n")

    f.write("// Surface with hole\n")
    f.write("Curve Loop(1) = {3, 4, 5, 6};    // outer tunnel\n")
    f.write("Curve Loop(2) = {1, 2};           // airfoil\n")
    f.write("Plane Surface(1) = {1, 2};\n\n")

    # ---------------------------------------------------------------
    # Distance + Threshold for wall resolution + graduated transition
    # ---------------------------------------------------------------
    f.write("// ========================================\n")
    f.write("// Near-wall refinement for BL resolution\n")
    f.write("// ========================================\n")
    f.write("Field[1] = Distance;\n")
    f.write("Field[1].CurvesList = {1, 2};\n")
    f.write("Field[1].Sampling = 500;\n\n")

    f.write("// Wall-normal refinement: SMOOTH graduated transition\n")
    f.write("// Increased DistMax for gentler size progression\n")
    f.write("Field[2] = Threshold;\n")
    f.write("Field[2].InField = 1;\n")
    f.write(f"Field[2].SizeMin = {DY_WALL};     // first cell ≈ y+={TARGET_YP}\n")
    f.write("Field[2].SizeMax = lc_far;\n")
    f.write(f"Field[2].DistMin = {DY_WALL};     // refinement starts at wall\n")
    f.write("Field[2].DistMax = 3.0;            // INCREASED from 1.0: gentler transition\n\n")

    # Intermediate refinement region (around airfoil, before far-field)
    f.write("// Intermediate refinement: smooth transition to far-field\n")
    f.write("Field[3] = Box;\n")
    f.write("Field[3].VIn  = lc_mid;            // intermediate size\n")
    f.write("Field[3].VOut = lc_far;\n")
    f.write(f"Field[3].XMin = {LE_X - 2.0};\n")
    f.write(f"Field[3].XMax = {LE_X + CHORD + 5.0};  // REDUCED from +10: smaller wake zone\n")
    f.write(f"Field[3].YMin = -3.0;\n")
    f.write(f"Field[3].YMax = 3.0;\n")
    f.write("Field[3].Thickness = 3.0;             // INCREASED thickness: smoother gradient\n\n")

    # Minimal wake refinement (no aggressive refinement, just structural)
    f.write("// Far-wake region — minimal refinement (no turbulence development expected)\n")
    f.write("Field[4] = Box;\n")
    f.write("Field[4].VIn  = lc_wake;           // relaxed wake sizing\n")
    f.write("Field[4].VOut = lc_far;\n")
    f.write(f"Field[4].XMin = {LE_X + CHORD + 4.5};\n")
    f.write(f"Field[4].XMax = {LE_X + CHORD + 15};\n")
    f.write(f"Field[4].YMin = -0.8;\n")
    f.write(f"Field[4].YMax = 0.8;                // NARROWER wake strip\n")
    f.write("Field[4].Thickness = 1.0;\n\n")

    f.write("Field[5] = Min;\n")
    f.write("Field[5].FieldsList = {2, 3, 4};   // combine all refinement zones\n")
    f.write("Background Field = 5;\n\n")

    # Physical groups
    f.write("// Physical groups\n")
    f.write("Physical Curve(\"inlet\", 1)         = {6};\n")
    f.write("Physical Curve(\"outlet\", 2)        = {4};\n")
    f.write("Physical Curve(\"airfoil\", 3)       = {1, 2};\n")
    f.write("Physical Curve(\"farfield_top\", 4)  = {5};\n")
    f.write("Physical Curve(\"farfield_bot\", 5)  = {3};\n")
    f.write("Physical Surface(\"fluid\", 6)       = {1};\n\n")

    # Mesh format — PURE TRIANGLES (no recombine)
    f.write("// Mesh generation — pure triangular mesh\n")
    f.write("Mesh.MshFileVersion = 2.2;\n")
    f.write("Mesh.Algorithm = 6;              // Frontal-Delaunay\n")
    f.write("Mesh.MeshSizeExtendFromBoundary = 0;\n")
    f.write("Mesh.MeshSizeFromPoints = 1;\n")
    f.write("Mesh.MeshSizeFromCurvature = 0;\n")

print(f"Generated {OUTPUT}")
print(f"  Upper interior pts: {n_upper_interior}")
print(f"  Lower interior pts: {n_lower_interior}")
print(f"  LE point ID: {p_le}")
print(f"  Target: y+ ≈ {TARGET_YP}, dy_wall = {DY_WALL:.2e} m")
print(f"  Expected y+ range: {TARGET_YP} (much better than current ~500)")
