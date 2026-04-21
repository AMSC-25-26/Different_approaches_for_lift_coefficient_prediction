#!/bin/bash
cd /work/u10834099/Ice_acceleration_model_on_airplane_wing/cases/naca0012

echo "=== Rigenerazione .geo e mesh ==="
python3 generate_geo.py
gmsh -2 geometry.geo -o mesh.msh > /tmp/task64bis_gmsh.log 2>&1
echo "GMSH EXIT: $?"

cd /work/u10834099/Ice_acceleration_model_on_airplane_wing
echo "=== Verifica Qualita Mesh (meshio) ==="
/tmp/h5diag_venv/bin/python <<'PYEOF'
import meshio
import numpy as np

mesh_path = 'cases/naca0012/mesh.msh'
m = meshio.read(mesh_path)

print(f"Total points: {len(m.points)}")
print(f"Cell blocks: {[(cb.type, len(cb.data)) for cb in m.cells]}")

for cb in m.cells:
    if cb.type == 'triangle':
        cells = cb.data
        print(f"\n=== Triangle cells: {len(cells)} ===")
        inverted_count = 0
        very_small_count = 0
        
        for c in cells[:100000]:
            p = m.points[c, :2]
            x = p[:,0]; y = p[:,1]
            signed = 0.5 * ((x[0]*y[1] - x[1]*y[0]) + (x[1]*y[2] - x[2]*y[1]) + (x[2]*y[0] - x[0]*y[2]))
            if signed < 0:
                inverted_count += 1
            if abs(signed) < 1e-12:
                very_small_count += 1
                
        print(f"  Inverted (signed area < 0): {inverted_count}")
        print(f"  Degenerate (area < 1e-12): {very_small_count}")

    if cb.type == 'quad':
        print(f"\n=== Quad cells: {len(cb.data)} ===")
PYEOF

echo
echo "=== STEP 6.4bis.d: Smoke Test (Tet) ==="
apptainer exec --cleanenv --bind $PWD:/work --bind $PWD:/workspace containers/lifex_env.sif bash -lc '
  source /opt/lifex-env/configuration/enable_lifex.sh
  export LD_LIBRARY_PATH=/workspace/external/lifex-public/build_2d/lib:$LD_LIBRARY_PATH
  
  cd /tmp
  rm -rf /tmp/airfoil_bl_tet
  mkdir -p /tmp/airfoil_bl_tet
  cd /tmp/airfoil_bl_tet
  
  # Config con Element type: Tet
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
            "Element type": "Tet",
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
'
