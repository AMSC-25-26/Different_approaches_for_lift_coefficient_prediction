#!/bin/bash
cd /work/u10834099/Ice_acceleration_model_on_airplane_wing/cases/naca0012

echo "=== Free memory prima di Gmsh ==="
free -h | head -2

echo "=== Rigenerazione .geo ==="
python3 generate_geo.py > /tmp/task65v2_genpy.log 2>&1
echo "PY EXIT: $?"

echo
echo '=== Parametri nel .geo ==='
grep "^lc_\|Field\[3\]" geometry.geo | head

echo
echo '=== Gmsh con timeout di 5 minuti ==='
timeout 300 gmsh -2 geometry.geo -o mesh.msh > /tmp/task65v2_gmsh.log 2>&1
GMSH_EXIT=$?
echo "GMSH EXIT: $GMSH_EXIT"

echo
echo '=== Gmsh log tail ==='
tail -20 /tmp/task65v2_gmsh.log

echo
echo '=== Mesh size ==='
ls -lh mesh.msh 2>/dev/null || echo "Mesh NON generata"

if [ $GMSH_EXIT -ne 0 ]; then
  echo "Gmsh fallito, stop."
  exit 1
fi

cd /work/u10834099/Ice_acceleration_model_on_airplane_wing
echo
echo '=== Controllo qualita mesh ==='
/tmp/h5diag_venv/bin/python <<'PYEOF'
import meshio
import numpy as np

m = meshio.read('cases/naca0012/mesh.msh')

print(f"Total points: {len(m.points)}")
print(f"Cell blocks: {[(cb.type, len(cb.data)) for cb in m.cells]}")

for cb in m.cells:
    if cb.type == 'quad':
        cells = cb.data
        print(f"\n=== {len(cells)} Quad cells ===")
        
        inverted = 0
        areas = []
        for c in cells:
            p = m.points[c, :2]
            x = p[:,0]; y = p[:,1]
            signed = 0.5 * ((x[0]*y[1] - x[1]*y[0]) + (x[1]*y[2] - x[2]*y[1]) + 
                            (x[2]*y[3] - x[3]*y[2]) + (x[3]*y[0] - x[0]*y[3]))
            areas.append(abs(signed))
            if signed < 0:
                inverted += 1
        
        print(f"  Inverted quads: {inverted}")
        print(f"  Area: min={min(areas):.4e}, max={max(areas):.4e}, median={np.median(areas):.4e}")
    
    if cb.type == 'triangle':
        print(f"\n=== WARNING: {len(cb.data)} triangles present (should be 0) ===")

near_airfoil = (m.points[:,0] > -0.01) & (m.points[:,0] < 1.01) & (abs(m.points[:,1]) < 0.08)
print(f"\n=== Near-airfoil zone ===")
print(f"  N nodes: {near_airfoil.sum()}")
near = m.points[near_airfoil][:, :2]
if len(near) > 0:
    print(f"  Min |y|: {abs(near[:,1]).min():.2e}")
    nonzero_y = abs(near[:,1])[abs(near[:,1]) > 1e-10]
    if len(nonzero_y) > 0:
        print(f"  Min nonzero |y|: {nonzero_y.min():.2e}")
        print(f"  First 10 sorted nonzero |y|: {sorted(nonzero_y)[:10]}")
PYEOF

echo
echo '=== Smoke test 10 step ==='
apptainer exec --cleanenv --bind $PWD:/work --bind $PWD:/workspace containers/lifex_env.sif bash -lc '
  source /opt/lifex-env/configuration/enable_lifex.sh
  export LD_LIBRARY_PATH=/workspace/external/lifex-public/build_2d/lib:$LD_LIBRARY_PATH
  
  cd /tmp
  rm -rf /tmp/airfoil_t4_smoke
  mkdir -p /tmp/airfoil_t4_smoke
  cd /tmp/airfoil_t4_smoke
  
  cat > smoke.json << EOF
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
  
  echo "=== Quick smoke test ==="
  timeout 900 /workspace/external/lifex-public/build_2d/examples/fluid_dynamics_airfoil/lifex_example_fluid_dynamics_airfoil -f smoke.json > smoke.log 2>&1
  echo "EXIT: $?"
  echo
  echo "=== Step count ==="
  grep -c "Fluid dynamics timestep number" smoke.log
  echo
  echo "=== Tail smoke.log ==="
  tail -30 smoke.log
  echo
  echo "=== force.csv ==="
  head -15 force.csv 2>/dev/null || echo "force.csv non trovato"
'
