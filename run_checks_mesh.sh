echo '=== Blocco Field nel generate_geo.py ==='
grep -n "Field\[" cases/naca0012/generate_geo.py

echo
echo '=== Contesto (righe 130-170 circa) ==='
sed -n '130,170p' cases/naca0012/generate_geo.py

echo
echo '=== Backup mesh attuale ==='
ls -la cases/naca0012/mesh.msh
cp cases/naca0012/mesh.msh cases/naca0012/mesh.msh.bak_preBL 2>/dev/null && echo "Backup creato" || echo "Backup fallito"
