"""
Generate Gmsh .geo file for NACA0012 with synthetic glaze ice horn.

The ice shape mimics a typical glaze ice accretion on a NACA0012 at:
- Icing conditions: LWC=0.5 g/m³, MVD=20 μm, T_static=-5°C
- Exposure time: 22.5 min
- Based on published NASA/ONERA ice shapes (GLC305 campaigns)

The horn protrudes ~4.5% chord from the leading edge region,
causing massive flow separation and significant Cd increase.

Output: cases/naca0012/geometry_iced.geo
"""

import math
from pathlib import Path

# ---------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------
NACA_DIGITS = "0012"
N_PANELS = 100                    # points per surface (upper/lower)
CHORD = 1.0
LE_X, LE_Y = 0.0, 0.0             # leading edge position

# Domain
X_INLET  = -10.0
X_OUTLET = 30.0
Y_BOTTOM = -20.0
Y_TOP    = 20.0

# Mesh sizes
LC_TE   = 0.002
LC_LE   = 0.002       # finer at LE for ice horn resolution
LC_ICE  = 0.001       # finest at ice horn tip
LC_WALL = 0.005
LC_WAKE = 0.03
LC_FAR  = 1.0

OUTPUT = Path(__file__).parent / "geometry_iced.geo"

# ---------------------------------------------------------------
# Ice shape parameters (simplified glaze ice horn)
# ---------------------------------------------------------------
# Horn parameters:
# - Horn starts at x/c ~ 0.02 (upper surface, near LE)
# - Horn tip at x/c ~ -0.01, y/c ~ 0.045 (protrudes forward and up)
# - Ice roughness extends to x/c ~ 0.08 (upper), x/c ~ 0.05 (lower)
# - Lower surface has smaller ridge (rime-like)

ICE_HORN_ACTIVE = True
# These control the horn shape on upper surface
HORN_BASE_X = 0.015      # x/c where horn starts
HORN_TIP_X  = -0.005     # x/c of horn tip (negative = protrudes past LE)
HORN_TIP_Y  = 0.045      # y/c of horn tip
HORN_END_X  = 0.06       # x/c where ice ends (merges back to clean)
# Lower surface ridge (smaller)
LOWER_RIDGE_X = 0.01     # x/c peak
LOWER_RIDGE_DY = -0.015  # additional y offset (downward)
LOWER_RIDGE_END = 0.04   # x/c where lower ridge ends


# ---------------------------------------------------------------
# NACA 4-digit thickness distribution
# ---------------------------------------------------------------
def naca_thickness(x, t=0.12):
    """NACA 4-digit half-thickness (closed TE)."""
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1036
    return 5.0 * t * (a0 * math.sqrt(x) + a1*x + a2*x**2 + a3*x**3 + a4*x**4)

def cosine_distribution(n_points):
    """Cosine clustering: dense near LE and TE."""
    if n_points < 2:
        return [0.0]
    step = math.pi / (n_points - 1)
    return [0.5 * (1.0 - math.cos(i * step)) for i in range(n_points)]


def ice_perturbation_upper(x_c):
    """
    Compute ice-induced y-displacement for upper surface.
    Returns (x_new, y_displacement) — the x coordinate may also shift.
    Uses a piecewise cubic for the horn shape.
    """
    if not ICE_HORN_ACTIVE:
        return x_c, 0.0

    if x_c > HORN_END_X:
        return x_c, 0.0  # clean region
    
    if x_c <= 0.0:
        # Very close to LE — part of the horn base
        return x_c, 0.0
    
    if x_c < HORN_BASE_X:
        # Rising part of horn: from LE to horn base
        # Smooth transition using cubic
        t = x_c / HORN_BASE_X  # 0 at LE, 1 at horn base
        # At horn base: full displacement toward horn tip
        # The horn bulges outward
        y_disp = HORN_TIP_Y * 0.8 * (3*t**2 - 2*t**3)  # smooth rise
        x_shift = (HORN_TIP_X - 0.0) * 0.5 * (3*t**2 - 2*t**3)  # slight forward shift
        return x_c + x_shift, y_disp
    
    if x_c < HORN_BASE_X + 0.005:
        # Horn tip region: maximum protrusion
        t = (x_c - HORN_BASE_X) / 0.005
        y_disp = HORN_TIP_Y * 0.8 * (1.0 - t * 0.3)  # peak then start decreasing
        return x_c, y_disp

    # Decay region: horn tip to clean surface
    t = (x_c - (HORN_BASE_X + 0.005)) / (HORN_END_X - HORN_BASE_X - 0.005)
    t = max(0, min(1, t))
    y_disp = HORN_TIP_Y * 0.8 * 0.7 * (1 - 3*t**2 + 2*t**3)  # smooth decay
    return x_c, y_disp


def ice_perturbation_lower(x_c):
    """
    Compute ice-induced y-displacement for lower surface.
    Smaller ridge, typical of glaze ice asymmetry.
    """
    if not ICE_HORN_ACTIVE:
        return 0.0
    
    if x_c > LOWER_RIDGE_END:
        return 0.0
    
    if x_c < 0.001:
        return 0.0
    
    # Simple bump
    t = x_c / LOWER_RIDGE_END
    # Bell-shaped bump, peak at LOWER_RIDGE_X/LOWER_RIDGE_END
    peak_t = LOWER_RIDGE_X / LOWER_RIDGE_END
    if t < peak_t:
        s = t / peak_t
        return LOWER_RIDGE_DY * (3*s**2 - 2*s**3)
    else:
        s = (t - peak_t) / (1 - peak_t)
        return LOWER_RIDGE_DY * (1 - 3*s**2 + 2*s**3)


# ---------------------------------------------------------------
# Generate clean profile points
# ---------------------------------------------------------------
x_norm = cosine_distribution(N_PANELS + 1)    # x from 0 to 1
y_half = [naca_thickness(xi, t=int(NACA_DIGITS[2:]) / 100.0) for xi in x_norm]

# Upper surface: TE -> LE (reverse order)
x_upper = list(reversed(x_norm))
y_upper = list(reversed(y_half))

# Lower surface: LE -> TE (skip first to avoid duplicate)
x_lower = x_norm[1:]
y_lower = [-yi for yi in y_half[1:]]

# ---------------------------------------------------------------
# Apply ice shape perturbation
# ---------------------------------------------------------------
x_upper_iced = []
y_upper_iced = []
for xi, yi in zip(x_upper, y_upper):
    x_new, y_disp = ice_perturbation_upper(xi)
    x_upper_iced.append(x_new)
    y_upper_iced.append(yi + y_disp)

x_lower_iced = []
y_lower_iced = []
for xi, yi in zip(x_lower, y_lower):
    y_disp = ice_perturbation_lower(xi)
    x_lower_iced.append(xi)
    y_lower_iced.append(yi + y_disp)

# Combine, forming closed loop: TE -> (upper) -> LE -> (lower) -> TE
x_all = x_upper_iced + x_lower_iced
y_all = y_upper_iced + y_lower_iced

# Apply LE offset and chord scaling
x_all = [xi * CHORD + LE_X for xi in x_all]
y_all = [yi * CHORD + LE_Y for yi in y_all]

n_airfoil = len(x_all)

# ---------------------------------------------------------------
# Write .geo file
# ---------------------------------------------------------------
with open(OUTPUT, "w") as f:
    f.write(f"// NACA{NACA_DIGITS} airfoil with glaze ice horn\n")
    f.write(f"// Auto-generated by generate_iced_geo.py\n\n")

    f.write("// Mesh sizes\n")
    f.write(f"lc_TE   = {LC_TE};\n")
    f.write(f"lc_LE   = {LC_LE};\n")
    f.write(f"lc_ice  = {LC_ICE};\n")
    f.write(f"lc_wall = {LC_WALL};\n")
    f.write(f"lc_wake = {LC_WAKE};\n")
    f.write(f"lc_far  = {LC_FAR};\n\n")

    # Airfoil points
    f.write("// Iced airfoil points (starting TE, going upper surface to LE, then lower to TE)\n")
    for i, (xi, yi) in enumerate(zip(x_all, y_all), start=1):
        # Detect regions for lc
        dist_LE = math.hypot(xi - LE_X, yi - LE_Y)
        dist_TE = math.hypot(xi - (LE_X + CHORD), yi - LE_Y)
        x_norm_i = (xi - LE_X) / CHORD
        
        # Use finest mesh at ice horn region
        if x_norm_i < HORN_END_X and dist_LE < 0.1:
            lc = "lc_ice"
        elif dist_TE < 0.001:
            lc = "lc_TE"
        elif dist_LE < 0.005:
            lc = "lc_LE"
        else:
            lc = "lc_wall"
        f.write(f"Point({i}) = {{{xi:.8f}, {yi:.8f}, 0, {lc}}};\n")

    # Airfoil spline (closed)
    pts = ",".join(str(i) for i in range(1, n_airfoil + 1)) + ",1"
    f.write(f"\n// Iced airfoil closed spline\n")
    f.write(f"Spline(1) = {{{pts}}};\n\n")

    # Tunnel corners
    base = n_airfoil
    f.write("// Tunnel corners\n")
    f.write(f"Point({base+1}) = {{{X_INLET},  {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+2}) = {{{X_OUTLET}, {Y_BOTTOM}, 0, lc_far}};\n")
    f.write(f"Point({base+3}) = {{{X_OUTLET}, {Y_TOP},    0, lc_far}};\n")
    f.write(f"Point({base+4}) = {{{X_INLET},  {Y_TOP},    0, lc_far}};\n\n")

    # Tunnel edges
    f.write("// Tunnel edges\n")
    f.write(f"Line(2) = {{{base+1}, {base+2}}};  // bottom\n")
    f.write(f"Line(3) = {{{base+2}, {base+3}}};  // right (outlet)\n")
    f.write(f"Line(4) = {{{base+3}, {base+4}}};  // top\n")
    f.write(f"Line(5) = {{{base+4}, {base+1}}};  // left (inlet)\n\n")

    # Loops
    f.write("// Surface with hole\n")
    f.write("Curve Loop(1) = {2, 3, 4, 5};    // outer tunnel\n")
    f.write("Curve Loop(2) = {1};             // iced airfoil (hole)\n")
    f.write("Plane Surface(1) = {1, 2};\n\n")

    # Wake refinement box
    f.write("// Wake refinement (larger for iced case — more separation)\n")
    f.write("Field[1] = Box;\n")
    f.write("Field[1].VIn  = lc_wake;\n")
    f.write("Field[1].VOut = lc_far;\n")
    f.write(f"Field[1].XMin = {LE_X + CHORD * 0.5};\n")  # starts earlier — separation
    f.write(f"Field[1].XMax = {LE_X + CHORD + 15};\n")
    f.write(f"Field[1].YMin = -2.0;\n")  # wider wake for separated flow
    f.write(f"Field[1].YMax = 2.0;\n")
    f.write("Field[1].Thickness = 2.0;\n\n")

    # Near-wall refinement (distance field)
    f.write("// Distance-based refinement around iced airfoil\n")
    f.write("Field[2] = Distance;\n")
    f.write("Field[2].CurvesList = {1};\n")
    f.write("Field[2].NumPointsPerCurve = 300;\n\n")  # more points for ice detail

    f.write("Field[3] = Threshold;\n")
    f.write("Field[3].InField = 2;\n")
    f.write(f"Field[3].SizeMin = {LC_ICE};\n")  # finest near ice
    f.write("Field[3].SizeMax = lc_far;\n")
    f.write("Field[3].DistMin = 0.005;\n")  # closer refinement band
    f.write("Field[3].DistMax = 2.0;\n\n")

    f.write("Field[4] = Min;\n")
    f.write("Field[4].FieldsList = {1, 3};\n")
    f.write("Background Field = 4;\n\n")

    # Physical groups (matching lifex defaults — same tags as clean)
    f.write("// Physical groups\n")
    f.write("Physical Curve(\"inlet\", 1)         = {5};\n")
    f.write("Physical Curve(\"outlet\", 2)        = {3};\n")
    f.write("Physical Curve(\"airfoil\", 3)       = {1};\n")
    f.write("Physical Curve(\"farfield_top\", 4)  = {4};\n")
    f.write("Physical Curve(\"farfield_bot\", 5)  = {2};\n")
    f.write("Physical Surface(\"fluid\", 6)       = {1};\n\n")

    # Mesh format
    f.write("// Mesh generation\n")
    f.write("Mesh.MshFileVersion = 2.2;\n")
    f.write("Mesh.Algorithm = 5;\n")
    f.write("Mesh.RecombinationAlgorithm = 3;\n")
    f.write("Recombine Surface {1};\n")

print(f"Generated {OUTPUT}")
print(f"  Iced airfoil points: {n_airfoil}")
print(f"  Tunnel: x=[{X_INLET},{X_OUTLET}], y=[{Y_BOTTOM},{Y_TOP}]")
print(f"  Ice horn: tip at ({HORN_TIP_X:.3f}, {HORN_TIP_Y:.3f})")
print(f"  Lower ridge: dy={LOWER_RIDGE_DY:.3f}")
