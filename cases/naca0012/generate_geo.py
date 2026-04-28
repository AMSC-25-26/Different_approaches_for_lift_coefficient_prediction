import numpy as np

def naca0012_blunt_half_thickness(x):
    # La formula originale NACA modificata (ultimo coefficiente -0.1015) 
    # garantisce un bordo d'uscita smussato di circa lo 0.25% della corda.
    return 0.6 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)

def generate_overhauled_geo(filename="geometry_iced_ready.geo"):
    # Utilizziamo una distribuzione coseno per raggruppare i punti vicino a LE e TE
    # 256 segmenti per lato equivalgono a 512 punti sul profilo
    theta = np.linspace(0, np.pi, 257)
    x_points = 0.5 * (1 - np.cos(theta))

    with open(filename, 'w') as f:
        f.write("// Mesh O-Grid ibrida per profili aero-ghiacciati (y+ <= 1)\n\n")

        # Parametri
        f.write("chord = 1.0;\n")
        f.write("R_farfield = 100.0;\n") # Far-field a 100 corde
        f.write("lc_far = 5.0;\n")
        f.write("lc_airfoil = 0.005;\n\n") # Dimensione base superficiale (sovrascritta dal Boundary Layer)

        # Generazione dei punti del profilo
        point_idx = 1
        
        # Estradosso (dal bordo d'uscita al bordo d'attacco)
        for x in reversed(x_points):
            y = naca0012_blunt_half_thickness(x)
            f.write(f"Point({point_idx}) = {{{x}, {y}, 0, lc_airfoil}};\n")
            point_idx += 1

        # Intradosso (dal bordo d'attacco al bordo d'uscita, saltando il LE)
        for x in x_points[1:]:
            y = -naca0012_blunt_half_thickness(x)
            f.write(f"Point({point_idx}) = {{{x}, {y}, 0, lc_airfoil}};\n")
            point_idx += 1

        f.write("\n// Linee del Profilo\n")
        num_airfoil_points = point_idx - 1
        for i in range(1, num_airfoil_points):
            f.write(f"Line({i}) = {{{i}, {i+1}}};\n")
        
        # Chiusura netta del bordo d'uscita (Blunt TE)
        f.write(f"Line({num_airfoil_points}) = {{{num_airfoil_points}, 1}};\n")
        f.write(f"Curve Loop(1) = {{1:{num_airfoil_points}}};\n\n")

        # Generazione del far-field circolare (Topologia O-Grid)
        f.write("// Far-Field Circolare\n")
        center = 0.5
        f.write(f"Point({point_idx}) = {{{center}, 0, 0, lc_far}}; // Centroide\n")
        f.write(f"Point({point_idx+1}) = {{{center}+R_farfield, 0, 0, lc_far}};\n")
        f.write(f"Point({point_idx+2}) = {{{center}, R_farfield, 0, lc_far}};\n")
        f.write(f"Point({point_idx+3}) = {{{center}-R_farfield, 0, 0, lc_far}};\n")
        f.write(f"Point({point_idx+4}) = {{{center}, -R_farfield, 0, lc_far}};\n")

        f.write(f"Circle({num_airfoil_points+1}) = {{{point_idx+1}, {point_idx}, {point_idx+2}}};\n")
        f.write(f"Circle({num_airfoil_points+2}) = {{{point_idx+2}, {point_idx}, {point_idx+3}}};\n")
        f.write(f"Circle({num_airfoil_points+3}) = {{{point_idx+3}, {point_idx}, {point_idx+4}}};\n")
        f.write(f"Circle({num_airfoil_points+4}) = {{{point_idx+4}, {point_idx}, {point_idx+1}}};\n")

        f.write(f"Curve Loop(2) = {{{num_airfoil_points+1}, {num_airfoil_points+2}, {num_airfoil_points+3}, {num_airfoil_points+4}}};\n")
        f.write("Plane Surface(1) = {2, 1};\n\n")

        # Strategia di meshatura dello Strato Limite
        f.write("// Costruzione del Boundary Layer per risolvere il sottostrato viscoso\n")
        f.write("Field[1] = BoundaryLayer;\n")
        f.write(f"Field.[1]CurvesList = {{1:{num_airfoil_points}}};\n")
        f.write("Field.[1]SizeFar = 0.05;\n")
        f.write("Field.[1]Thickness = 0.05; // Spessore totale strato prismi\n")
        f.write("Field.[1]Ratio = 1.15; // Tasso di crescita controllato\n")
        f.write("Field.[1]Size = 1e-5; // Altezza prima cella (y+ <= 1)\n")
        f.write("BoundaryLayer Field = 1;\n\n")

        # Gruppi Fisici
        f.write("Physical Curve(\"airfoil\") = {1:%d};\n" % num_airfoil_points)
        f.write("Physical Curve(\"farfield\") = {%d:%d};\n" % (num_airfoil_points+1, num_airfoil_points+4))
        f.write("Physical Surface(\"fluid\") = {1};\n\n")

        # Algoritmi per forzare celle quadrilatere
        f.write("Mesh.Algorithm = 8; // Frontal-Delaunay for Quads\n")
        f.write("Mesh.RecombinationAlgorithm = 3;\n")
        f.write("Recombine Surface {1};\n")

if __name__ == '__main__':
    generate_overhauled_geo()