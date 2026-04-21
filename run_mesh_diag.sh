#!/bin/bash
cd /work/u10834099/Ice_acceleration_model_on_airplane_wing

echo "=== STEP 6.4.b: Python Meshio ==="
/tmp/h5diag_venv/bin/pip install --quiet meshio

/tmp/h5diag_venv/bin/python <<'PYEOF'
import meshio
import numpy as np

mesh_path = 'cases/naca0012/mesh.msh'
m = meshio.read(mesh_path)

print(f"=== Mesh {mesh_path} ===")
print(f"Total points: {len(m.points)}")
print(f"Cell blocks: {[(cb.type, len(cb.data)) for cb in m.cells]}")

for cb in m.cells:
    if cb.type == 'quad':
        cells = cb.data
        print(f"\n=== Quad cells: {len(cells)} ===")
        
        areas = []
        aspect_ratios = []
        inverted_count = 0
        very_small_count = 0
        
        for c in cells[:100000]:  # limite per velocità
            p = m.points[c, :2]
            x = p[:,0]; y = p[:,1]
            area = 0.5 * abs((x[0]*y[1] - x[1]*y[0]) + (x[1]*y[2] - x[2]*y[1]) + 
                             (x[2]*y[3] - x[3]*y[2]) + (x[3]*y[0] - x[0]*y[3]))
            areas.append(area)
            
            signed = 0.5 * ((x[0]*y[1] - x[1]*y[0]) + (x[1]*y[2] - x[2]*y[1]) + 
                            (x[2]*y[3] - x[3]*y[2]) + (x[3]*y[0] - x[0]*y[3]))
            if signed < 0:
                inverted_count += 1
            
            if area < 1e-12:
                very_small_count += 1
            
            edges = [np.linalg.norm(p[1]-p[0]), np.linalg.norm(p[2]-p[1]),
                     np.linalg.norm(p[3]-p[2]), np.linalg.norm(p[0]-p[3])]
            max_e = max(edges)
            min_e = min(edges)
            if min_e > 0:
                aspect_ratios.append(max_e / min_e)
            else:
                aspect_ratios.append(float('inf'))
        
        print(f"  Inverted (signed area < 0): {inverted_count}")
        print(f"  Degenerate (area < 1e-12): {very_small_count}")
        print(f"  Areas: min={min(areas):.4e}, max={max(areas):.4e}, median={np.median(areas):.4e}")
        print(f"  Aspect ratios: median={np.median(aspect_ratios):.2f}, 95%={np.percentile(aspect_ratios, 95):.2f}, max={max(aspect_ratios):.2f}")

print("\n=== Point bounding box ===")
print(f"  x: [{m.points[:,0].min():.3f}, {m.points[:,0].max():.3f}]")
print(f"  y: [{m.points[:,1].min():.3f}, {m.points[:,1].max():.3f}]")

airfoil_nodes_mask = (m.points[:,0] > -0.01) & (m.points[:,0] < 1.1) & (abs(m.points[:,1]) < 0.08)
print(f"\n=== Near-airfoil zone (x in [-0.01,1.1], |y|<0.08) ===")
print(f"  N nodes: {airfoil_nodes_mask.sum()}")

near_airfoil_points = m.points[airfoil_nodes_mask][:, :2]
dists_to_chord = np.abs(near_airfoil_points[:,1])
print(f"  Min |y| in airfoil zone: {dists_to_chord.min():.2e}")
print(f"  Sorted |y| first 10: {sorted(dists_to_chord)[:10]}")

PYEOF

echo
echo "=== STEP 6.4.c: Gmsh Check ==="
cd cases/naca0012
gmsh -check mesh.msh 2>&1 | tail -30

echo
echo '=== Proviamo post-process gmsh ==='
gmsh mesh.msh -0 -v 5 2>&1 | grep -i "warning\|error\|invalid\|negative" | head

echo
echo "=== STEP 6.4.d: Smoke Test ==="
cd /work/u10834099/Ice_acceleration_model_on_airplane_wing

apptainer exec --cleanenv --bind $PWD:/work --bind $PWD:/workspace containers/lifex_env.sif bash -lc '
  source /opt/lifex-env/configuration/enable_lifex.sh
  export LD_LIBRARY_PATH=/workspace/external/lifex-public/build_2d/lib:$LD_LIBRARY_PATH
  
  cd /tmp
  rm -rf /tmp/airfoil_bl_test
  mkdir -p /tmp/airfoil_bl_test
  cd /tmp/airfoil_bl_test
  
  # Config copia ISA ma Final time=0.01 (10 step con dt=1e-3) per quick sanity
  cat > bl_smoke.json << EOF
{
    "Example fluid dynamics airfoil": {
        "Boundary conditions": {
            "Airfoil wall tag": "3",
            "Inlet tag": "1",
            "Outlet tag": "2",
            "Farfield top tag": "4",
            "Farfield bottom tag": "5",
            "Obstacle characteristic length": "1.0",
            "Freestream": {
                "Time evolution": "Ramp",
                "Space distribution": "Freestream",
                "Ramp": {
                    "Initial value": "0.0",
                    "Final value": "1.0",
                    "Start time": "0.0",
                    "Load time": "0.1"
                },
                "Freestream": {
                    "Angle of attack": "0.0"
                }
            }
        },
        "Aerodynamics coefficients": {
            "Inlet velocity": "112.0",
            "Obstacle characteristic surface area": "1.0",
            "Output filename": "force.csv"
        }
    },
    "Fluid dynamics": {
        "Mesh and space discretization": {
            "Mesh type": "File",
            "Element type": "Hex",
            "Number of refinements": "0",
            "File": {
                "Filename": "/work/cases/naca0012/mesh.msh",
                "Scaling factor": "1"
            }
        },
        "Non-linear solver": {
            "Linearized": "false"
        },
        "Physical constants and models": {
            "Density": "0.74",
            "Viscosity": "1.62e-5"
        },
        "Stabilization and turbulence models": {
            "Stabilization method": "SUPG-PSPG",
            "Turbulence model": "VMS-LES"
        },
        "Time solver": {
            "Final time": "0.01",
            "Time step": "1e-3",
            "BDF order": "2",
            "Non-linearity treatment": "Implicit"
        },
        "Output": {
            "Save output every n timesteps": "5"
        }
    }
}
EOF

  echo "=== Quick smoke test 10 step ==="
  timeout 600 /workspace/external/lifex-public/build_2d/examples/fluid_dynamics_airfoil/lifex_example_fluid_dynamics_airfoil -f bl_smoke.json > smoke.log 2>&1
  echo "EXIT: $?"
  echo
  echo "=== Step count ==="
  grep -c "Fluid dynamics timestep number" smoke.log
  echo
  echo "=== Tail -30 smoke.log ==="
  tail -30 smoke.log
  echo
  echo "=== force.csv ==="
  cat force.csv | head -15
'
