cd /work/u10834099/Ice_acceleration_model_on_airplane_wing
cp cases/naca0012/mesh.msh cases/naca0012/mesh.msh.bak_v2_2tri
./run_task65_v2.sh > run_task65_v3.out 2>&1

echo "=== Triangles count from output ==="
grep -A2 "Cell blocks\|triangle" run_task65_v3.out | head

echo
echo "=== Quad count ==="
grep "Quad cells" run_task65_v3.out

echo
echo "=== Smoke test exit ==="
grep -E "EXIT:|Step count" run_task65_v3.out | head
