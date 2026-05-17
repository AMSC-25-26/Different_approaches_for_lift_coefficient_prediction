#!/usr/bin/env python3
"""
C-mesh strutturata quad – famiglia NACA 00xx
Re ≤ 1e6  |  y+ ≈ 0.5  |  Gmsh 2.2  |  physical groups life-x
"""
import gmsh
import numpy as np

# ══════════════════════════════════════════════════════════════════
# PARAMETRI MESH (comuni a tutti i profili)
# ══════════════════════════════════════════════════════════════════
R         = 500.0
THETA_DEG = 30.0
N_HALF    = 57
N_NORM    = 70
GROWTH    = 1.27
BUMP      = 5.0

PROFILES  = [6, 8, 12, 18, 24]   # percentuale spessore

# ══════════════════════════════════════════════════════════════════
def naca00xx(thickness_pct, n=200):
    t  = thickness_pct / 100.0
    b  = np.linspace(0, np.pi, n + 1)
    x  = (1 - np.cos(b)) / 2
    yt = 5*t*(0.2969*np.sqrt(np.maximum(x, 1e-12))
              - 0.1260*x  - 0.3516*x**2
              + 0.2843*x**3 - 0.1015*x**4)
    return x, yt

# ══════════════════════════════════════════════════════════════════
def build_mesh(thickness_pct, outpath):
    xs, ys = naca00xx(thickness_pct)
    θ = np.radians(THETA_DEG)

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(f"naca00{thickness_pct:02d}")

    # Punti angolo
    P_TE      = gmsh.model.geo.addPoint(1.0,           0.0,          0.0)
    P_LE      = gmsh.model.geo.addPoint(0.0,           0.0,          0.0)
    P_FAR_TOP = gmsh.model.geo.addPoint(R*np.cos(θ),  R*np.sin(θ),  0.0)
    P_FAR_MID = gmsh.model.geo.addPoint(-R,            0.0,          0.0)
    P_FAR_BOT = gmsh.model.geo.addPoint(R*np.cos(θ), -R*np.sin(θ),  0.0)
    P_CTR     = gmsh.model.geo.addPoint(0.0,           0.0,          0.0)

    # Punti profilo (interni, senza estremi)
    pts_up = [gmsh.model.geo.addPoint(x_, y_, 0.0)
              for x_, y_ in zip(xs[::-1][1:-1], ys[::-1][1:-1])]
    pts_lo = [gmsh.model.geo.addPoint(x_, -y_, 0.0)
              for x_, y_ in zip(xs[1:-1], ys[1:-1])]

    # Curve
    C_up = gmsh.model.geo.addSpline([P_TE] + pts_up + [P_LE])
    C_lo = gmsh.model.geo.addSpline([P_LE] + pts_lo + [P_TE])
    C_LE = gmsh.model.geo.addLine(P_LE,  P_FAR_MID)
    C_WU = gmsh.model.geo.addLine(P_TE,  P_FAR_TOP)
    C_WL = gmsh.model.geo.addLine(P_TE,  P_FAR_BOT)
    C_AU = gmsh.model.geo.addCircleArc(P_FAR_TOP, P_CTR, P_FAR_MID)
    C_AL = gmsh.model.geo.addCircleArc(P_FAR_MID, P_CTR, P_FAR_BOT)

    # Superfici
    LU = gmsh.model.geo.addCurveLoop([ C_WU,  C_AU, -C_LE, -C_up])
    SU = gmsh.model.geo.addPlaneSurface([LU])
    LL = gmsh.model.geo.addCurveLoop([ C_LE,  C_AL, -C_WL, -C_lo])
    SL = gmsh.model.geo.addPlaneSurface([LL])

    gmsh.model.geo.synchronize()

    # Transfinite
    for c in (C_up, C_lo, C_AU, C_AL):
        gmsh.model.mesh.setTransfiniteCurve(c, N_HALF, "Bump", BUMP)
    for c in (C_LE, C_WU, C_WL):
        gmsh.model.mesh.setTransfiniteCurve(c, N_NORM, "Progression", GROWTH)

    gmsh.model.mesh.setTransfiniteSurface(SU, "Left",
        [P_TE, P_FAR_TOP, P_FAR_MID, P_LE])
    gmsh.model.mesh.setTransfiniteSurface(SL, "Left",
        [P_LE, P_FAR_MID, P_FAR_BOT, P_TE])

    gmsh.model.mesh.setRecombine(2, SU)
    gmsh.model.mesh.setRecombine(2, SL)

    # Physical groups
    gmsh.model.addPhysicalGroup(1, [C_AU, C_AL], tag=1, name="inlet")
    gmsh.model.addPhysicalGroup(1, [C_WU, C_WL], tag=2, name="outlet")
    gmsh.model.addPhysicalGroup(1, [C_up, C_lo], tag=3, name="airfoil")
    gmsh.model.addPhysicalGroup(2, [SU,  SL],    tag=6, name="fluid")

    # Genera e salva
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("Laplace2D")
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(outpath)

    # Stats
    nn = len(gmsh.model.mesh.getNodes()[0])
    eT, eTags, _ = gmsh.model.mesh.getElements(dim=2)
    nq = next((len(t) for typ, t in zip(eT, eTags) if typ == 3), 0)

    gmsh.finalize()
    return nn, nq

# ══════════════════════════════════════════════════════════════════
y1 = R * (GROWTH - 1) / (GROWTH**(N_NORM-1) - 1)
print(f"\n{'─'*54}")
print(f"  {'Profilo':<12} {'Nodi':>8} {'Quad':>8}  File")
print(f"{'─'*54}")

for t in PROFILES:
    name    = f"naca00{t:02d}"
    outpath = f"/mnt/user-data/outputs/{name}_re1e6.msh"
    nn, nq  = build_mesh(t, outpath)
    print(f"  {name:<12} {nn:>8} {nq:>8}  {name}_re1e6.msh")

print(f"{'─'*54}")
print(f"  y1 = {y1:.2e} chord  |  strati = {N_NORM-1}  |  farfield = {R} chord")
print(f"  y+ ≈ {y1/2e-5:.1f} a Re=1e6\n")
