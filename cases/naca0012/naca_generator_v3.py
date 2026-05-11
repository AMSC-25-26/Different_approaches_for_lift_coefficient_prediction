"""
Generatore mesh 2D – Profilo NACA 0012
Produce un file .geo e lo processa con Gmsh per ottenere il .msh

Struttura seguita dallo script funzionante (generate_geo_coarse_cl.py):
  - Dominio rettangolare (no archi circolari -> topologia stabile)
  - Singola Spline chiusa per l'intero profilo
  - No BoundaryLayer field (solo Distance + Threshold)
  - Recombine Surface esplicito -> full-quad garantito
  - Coefficiente a4 = -0.1036 -> trailing edge chiuso esattamente a zero

Physical tags compatibili con il file di configurazione solver:
  "Airfoil wall tag"    : 2   -> Curve "airfoil"      (no-slip)
  "Inlet tag"           : 3   -> Curve "inlet"         (parete sinistra)
  "Farfield top tag"    : 3   -> Curve "farfield_top"  (parete superiore)
  "Farfield bottom tag" : 3   -> Curve "farfield_bot"  (parete inferiore)
  "Outlet tag"          : 4   -> Curve "outlet"        (parete destra)
  Physical Surface      : 10  -> Surface "fluid"

Requisiti: pip install gmsh
"""

import math
import subprocess
import sys
from pathlib import Path

# ====================================================================
#  PARAMETRI CONFIGURABILI
# ====================================================================

NACA_DIGITS = "0012"
N_PANELS    = 400        # Punti per semiprofilo — alta risoluzione per lift
CHORD       = 1.0
LE_X, LE_Y  = 0.0, 0.0

# Dominio rettangolare
X_INLET     = -15.0     # Ingresso (upstream dal leading edge)
X_OUTLET    =  30.0     # Uscita (downstream per la scia)
Y_BOTTOM    = -20.0     # Parete inferiore
Y_TOP       =  20.0     # Parete superiore

# Dimensioni caratteristiche celle — target ~200k-400k nodi per 128 core
#
#   Versione  | LC_WALL | LC_LE  | LC_FAR | Nodi stimati
#   coarse    | 0.0100  | 0.0030 | 2.5    |   ~8 000
#   fine      | 0.0035  | 0.0008 | 1.2    |   ~8 252  (misurato)
#   HPC       | 0.0006  | 0.0002 | 0.6    | ~250 000  (target)
#
# Per il lift il fattore critico e la risoluzione vicino al leading edge
# (primo 30% di corda) dove si forma il picco di pressione cp.
LC_TE       = 0.0003    # Trailing edge — sufficiente per Kutta condition
LC_LE       = 0.0002    # Leading edge  — risolve il picco cp
LC_WALL     = 0.0006    # Superficie profilo
LC_FAR      = 0.6       # Campo lontano — piu fine per migliore farfield BC

# Campo sizing: transizione airfoil -> farfield
# DIST_MAX piu grande = gradiente piu dolce = meno distorsione nella transizione
DIST_MIN    = 0.003
DIST_MAX    = 8.0

# File di output
GEO_FILE    = Path("naca0012.geo")
MSH_FILE    = Path("naca0012.msh")


# ====================================================================
#  GEOMETRIA NACA 0012
# ====================================================================

def naca_thickness(x: float, t: float = 0.12) -> float:
    """
    Semispessore normalizzato NACA 4 cifre.
    a4 = -0.1036: chiude il trailing edge esattamente a zero.
    Verifica: 0.2969 - 0.1260 - 0.3516 + 0.2843 - 0.1036 = 0.0000
    """
    a0, a1, a2, a3, a4 = 0.2969, -0.1260, -0.3516, 0.2843, -0.1036
    return 5.0 * t * (
        a0 * math.sqrt(x)
        + a1 * x
        + a2 * x ** 2
        + a3 * x ** 3
        + a4 * x ** 4
    )


def cosine_distribution(n: int) -> list:
    """Distribuzione coseno in [0,1]: densita maggiore a LE e TE."""
    return [0.5 * (1.0 - math.cos(i * math.pi / (n - 1))) for i in range(n)]


# ====================================================================
#  GENERAZIONE FILE .GEO
# ====================================================================

def generate_geo() -> int:
    """
    Genera il file .geo in linguaggio Gmsh script.
    Ritorna il numero di punti del profilo.
    """
    t = int(NACA_DIGITS[2:]) / 100.0

    # Coordinate profilo ---------------------------------------------------
    x_half = cosine_distribution(N_PANELS + 1)
    y_half = [naca_thickness(xi, t) for xi in x_half]

    # Percorso completo CW: estradosso TE->LE, poi intradosso LE->TE
    # Questo crea una Spline chiusa orientata CW (foro nel dominio fluido)
    x_all = x_half[::-1] + x_half[1:]
    y_all = y_half[::-1] + [-yi for yi in y_half[1:]]
    x_all = [xi * CHORD + LE_X for xi in x_all]
    y_all = [yi * CHORD + LE_Y for yi in y_all]
    n_air = len(x_all)

    with open(GEO_FILE, "w") as f:

        # Header
        f.write(f"// NACA{NACA_DIGITS} mesh full-quad per deal.II / Lethe\n\n")

        # Variabili lc
        f.write(f"lc_TE   = {LC_TE};\n")
        f.write(f"lc_LE   = {LC_LE};\n")
        f.write(f"lc_wall = {LC_WALL};\n")
        f.write(f"lc_far  = {LC_FAR};\n\n")

        # Punti profilo
        f.write("// --- Punti profilo alare ---\n")
        for i, (xi, yi) in enumerate(zip(x_all, y_all), start=1):
            d_LE = math.hypot(xi - LE_X,         yi - LE_Y)
            d_TE = math.hypot(xi - (LE_X+CHORD), yi - LE_Y)
            if d_TE < 0.002:
                lc = "lc_TE"
            elif d_LE < 0.008:
                lc = "lc_LE"
            else:
                lc = "lc_wall"
            f.write(f"Point({i}) = {{{xi:.8f}, {yi:.8f}, 0, {lc}}};\n")

        # Spline chiusa: ",1" alla fine chiude il loop sul punto iniziale (TE)
        pts = ",".join(str(i) for i in range(1, n_air + 1)) + ",1"
        f.write(f"\nSpline(1) = {{{pts}}};\n\n")

        # Punti dominio rettangolare
        b = n_air
        f.write("// --- Punti dominio esterno ---\n")
        f.write(f"Point({b+1}) = {{{X_INLET},  {Y_BOTTOM}, 0, lc_far}};\n")
        f.write(f"Point({b+2}) = {{{X_OUTLET}, {Y_BOTTOM}, 0, lc_far}};\n")
        f.write(f"Point({b+3}) = {{{X_OUTLET}, {Y_TOP},    0, lc_far}};\n")
        f.write(f"Point({b+4}) = {{{X_INLET},  {Y_TOP},    0, lc_far}};\n\n")

        # Linee del rettangolo
        #   Line 2 = bottom  -> farfield_bot (tag 3)
        #   Line 3 = right   -> outlet       (tag 4)
        #   Line 4 = top     -> farfield_top (tag 3)
        #   Line 5 = left    -> inlet        (tag 3)
        f.write("// --- Linee dominio ---\n")
        f.write(f"Line(2) = {{{b+1}, {b+2}}};\n")   # bottom
        f.write(f"Line(3) = {{{b+2}, {b+3}}};\n")   # right (outlet)
        f.write(f"Line(4) = {{{b+3}, {b+4}}};\n")   # top
        f.write(f"Line(5) = {{{b+4}, {b+1}}};\n\n") # left (inlet)

        # Superfici
        # Curve Loop(1): rettangolo esterno, percorso CCW (antiorario)
        # Curve Loop(2): profilo alare, percorso CW (orario = foro)
        # Il segno della Spline nel loop NON viene invertito:
        # Gmsh tratta il Loop(2) come foro perche e interno al Loop(1).
        f.write("// --- Superficie fluido ---\n")
        f.write("Curve Loop(1) = {2, 3, 4, 5};\n")
        f.write("Curve Loop(2) = {1};\n")
        f.write("Plane Surface(1) = {1, 2};\n\n")

        # Campo sizing Distance + Threshold
        f.write("// --- Campo di sizing ---\n")
        f.write("Field[1] = Distance;\n")
        f.write("Field[1].CurvesList = {1};\n")
        f.write("Field[1].Sampling   = 200;\n\n")

        f.write("Field[2] = Threshold;\n")
        f.write("Field[2].InField  = 1;\n")
        f.write("Field[2].SizeMin  = lc_wall;\n")
        f.write("Field[2].SizeMax  = lc_far;\n")
        f.write(f"Field[2].DistMin  = {DIST_MIN};\n")
        f.write(f"Field[2].DistMax  = {DIST_MAX};\n\n")
        f.write("Background Field = 2;\n\n")

        # Physical Groups — tag identici allo script di riferimento funzionante:
        #   1 = inlet        (parete sinistra)
        #   2 = outlet       (parete destra)
        #   3 = airfoil      (profilo, no-slip)
        #   4 = farfield_top (parete superiore)
        #   5 = farfield_bot (parete inferiore)
        #   6 = fluid        (superficie 2D, obbligatoria per deal.II)
        #
        # Il config del solver va aggiornato di conseguenza:
        #   "Airfoil wall tag":    "3"
        #   "Inlet tag":           "1"
        #   "Outlet tag":          "2"
        #   "Farfield top tag":    "4"
        #   "Farfield bottom tag": "5"
        f.write("// --- Physical Groups (Boundary IDs per deal.II / lifex) ---\n")
        f.write("Physical Curve(\"inlet\",        1) = {5};\n")   # left wall
        f.write("Physical Curve(\"outlet\",       2) = {3};\n")   # right wall
        f.write("Physical Curve(\"airfoil\",      3) = {1};\n")   # airfoil spline
        f.write("Physical Curve(\"farfield_top\", 4) = {4};\n")   # top wall
        f.write("Physical Curve(\"farfield_bot\", 5) = {2};\n")   # bottom wall
        f.write("Physical Surface(\"fluid\",      6) = {1};\n\n")

        # Parametri mesh
        f.write("// --- Parametri mesh ---\n")
        f.write("Mesh.MshFileVersion             = 2.2;\n")
        f.write("Mesh.Algorithm                  = 5;\n")   # Delaunay
        f.write("Mesh.RecombinationAlgorithm     = 3;\n")   # Blossom full-quad
        f.write("Mesh.MeshSizeExtendFromBoundary = 0;\n")
        f.write("Mesh.MeshSizeFromPoints         = 0;\n")
        f.write("Mesh.MeshSizeFromCurvature      = 0;\n")
        f.write("Recombine Surface{1};\n")

    return n_air


# ====================================================================
#  ESECUZIONE GMSH
# ====================================================================

def run_gmsh():
    """Genera il .msh dal .geo tramite Gmsh Python API o CLI."""
    try:
        import gmsh
        _via_api()
    except ImportError:
        _via_cli()


def _via_api():
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.open(str(GEO_FILE))
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("Laplace2D")
    gmsh.write(str(MSH_FILE))

    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=2)
    n_2d = sum(len(t) for t in elem_tags)
    print(f"  Elementi 2D totali : {n_2d}")

    if "--nopopup" not in sys.argv:
        try:
            gmsh.fltk.run()
        except Exception:
            pass
    gmsh.finalize()


def _via_cli():
    """Fallback se l'API Python non e disponibile."""
    cmd = ["gmsh", str(GEO_FILE), "-2", "-o", str(MSH_FILE)]
    print(f"  Esecuzione: {' '.join(cmd)}")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[ERRORE Gmsh]\n", res.stderr)
        sys.exit(1)
    print(res.stdout)


# ====================================================================
#  ENTRY POINT
# ====================================================================

def main():
    print("=" * 60)
    print("  NACA 0012 – Generatore mesh full-quad")
    print("=" * 60)

    print(f"\n[1/2] Generazione {GEO_FILE} ...")
    n_air = generate_geo()
    print(f"  Punti profilo  : {n_air}  (N_PANELS={N_PANELS})")
    print(f"  Dominio        : x=[{X_INLET}, {X_OUTLET}]  "
          f"y=[{Y_BOTTOM}, {Y_TOP}]")
    print(f"  lc_wall={LC_WALL}  lc_far={LC_FAR}  DistMax={DIST_MAX}")

    print(f"\n[2/2] Generazione {MSH_FILE} ...")
    run_gmsh()

    print("\n" + "=" * 60)
    print(f"  Mesh salvata: {MSH_FILE}")
    print()
    print("  Boundary IDs (uguali allo script di riferimento funzionante):")
    print("    1  ->  inlet          (parete sinistra)")
    print("    2  ->  outlet         (parete destra)")
    print("    3  ->  airfoil        (no-slip)")
    print("    4  ->  farfield_top   (parete superiore)")
    print("    5  ->  farfield_bot   (parete inferiore)")
    print("    6  ->  fluid          (dominio 2D)")
    print()
    print("  Config del solver da aggiornare:")
    print("    \"Airfoil wall tag\":    \"3\"")
    print("    \"Inlet tag\":           \"1\"")
    print("    \"Outlet tag\":          \"2\"")
    print("    \"Farfield top tag\":    \"4\"")
    print("    \"Farfield bottom tag\": \"5\"")
    print("=" * 60)


if __name__ == "__main__":
    main()
