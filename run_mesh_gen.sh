cd /work/u10834099/Ice_acceleration_model_on_airplane_wing

echo '=== Verifica LC_WALL modificato ==='
grep -n "LC_WALL\s*=" cases/naca0012/generate_geo.py

echo
echo '=== Verifica BoundaryLayer aggiunto ==='
grep -n "BoundaryLayer\|hwall_n\|Field\[5\]" cases/naca0012/generate_geo.py

echo
echo '=== Verifica DistMin aggiornato ==='
grep -n "DistMin" cases/naca0012/generate_geo.py

cd cases/naca0012

# Regen
python3 generate_geo.py

echo '=== Blocco Field nel nuovo .geo ==='
grep -n "Field\[\|BoundaryLayer\|hwall_n" geometry.geo | head -30

echo
echo '=== LC_WALL nel nuovo .geo ==='
grep -n "lc_wall" geometry.geo

# Rigenera mesh
gmsh -2 geometry.geo -o mesh.msh > /tmp/task63_gmsh.log 2>&1
echo "GMSH EXIT: $?"

echo
echo '=== Tail Gmsh log ==='
tail -30 /tmp/task63_gmsh.log

echo
echo '=== Mesh stats ==='
grep -A2 "PhysicalNames\|^\$Nodes\|^\$Elements" mesh.msh | head -20

echo
echo '=== Mesh size (MB) ==='
ls -lh mesh.msh
