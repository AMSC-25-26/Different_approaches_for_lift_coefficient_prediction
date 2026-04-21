echo '=== 1. Cerca wall function/model nel source lifex ==='
grep -rn -l "wall_function\|wall_model\|WallModel\|WallFunction\|y_plus\|Reichardt\|Spalding\|Werner.Wengle\|law.of.the.wall" \
  external/lifex-public/source/ 2>/dev/null | head

echo
echo '=== 2. Turbulence models disponibili (label/enum) ==='
grep -rn "Turbulence model\|VMS-LES\|SUPG-PSPG\|Smagorinsky\|Spalart" \
  external/lifex-public/source/ 2>/dev/null | grep -iE "label|valid_|enum" | head -30

echo
echo '=== 3. Stabilization & turbulence subsection nel prm di external_flow ==='
grep -B2 -A50 "subsection Stabilization and turbulence" \
  external/lifex-public/examples/fluid_dynamics_external_flow/lifex_example_fluid_dynamics_external_flow.prm 2>/dev/null | head -80

echo
echo '=== 4. Log params dal run ISA completato (steady-state) ==='
RUN_DIR_ISA=$(ls -1dt output/*isa* output/*ISA* output/naca0012_stepC* 2>/dev/null | head -1)
echo "RUN_DIR_ISA=$RUN_DIR_ISA"
if [ -n "$RUN_DIR_ISA" ] && [ -f "$RUN_DIR_ISA/log_params.json" ]; then
  python3 -c "
import json, pprint
with open('$RUN_DIR_ISA/log_params.json') as f:
    d = json.load(f)
fd = d.get('Fluid dynamics', {})
sat = fd.get('Stabilization and turbulence models', {})
print('=== Stabilization and turbulence models ===')
pprint.pprint(sat)
print()
print('=== Keys in Fluid dynamics section ===')
for k in fd.keys():
    print(f'  {k}')
"
fi

echo
echo '=== 5. Cerca nel core turbulence_models.cpp/hpp se esiste ==='
find external/lifex-public/source -name "*turbulence*" -o -name "*wall*" 2>/dev/null | head
find external/lifex-public/source -name "*LES*" -o -name "*RANS*" -o -name "*Spalart*" 2>/dev/null | head
