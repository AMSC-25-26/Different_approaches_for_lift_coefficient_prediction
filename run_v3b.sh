cd /work/u10834099/Ice_acceleration_model_on_airplane_wing
cp cases/naca0012/mesh.msh cases/naca0012/mesh.msh.bak_v3_alg8
./run_task65_v2.sh > run_task65_v3b.out 2>&1

echo "=== Triangles count from output ==="
grep -A2 "Cell blocks\|triangle" run_task65_v3b.out | head

echo
echo "=== Quad count ==="
grep "Quad cells" run_task65_v3b.out

echo
echo "=== Smoke test exit ==="
grep -E "EXIT:|Step count" run_task65_v3b.out | head
