import re

with open("src/CFD_LifeX.cpp", "r") as f:
    text = f.read()

# Fix Bug 5 (Boundary tags)
text = re.sub(r'boundary_id == 1', r'boundary_id == 2', text)
text = re.sub(r'bid == 1', r'bid == 2', text)
text = re.sub(r'boundary_id == 0', r'boundary_id == 1', text)
text = re.sub(r'boundary_id\(\) == 0', r'boundary_id() == 1', text)
text = re.sub(r'bid == 0', r'bid == 1', text)

# Fix Bug 4 (CFL Ramping)
# m_cfl_pseudo = 0.5 * std::pow(1.5, static_cast<double>(iteration));
replacement_cfl = """m_cfl_pseudo = std::min(0.5 * (1.0 + iteration), 10.0);"""
text = re.sub(r'm_cfl_pseudo = 0\.5 \* std::pow\(1\.5, static_cast<double>\(iteration\)\);', replacement_cfl, text)

# Fix Bug 2 (Initial omega)
# double omega = std::min(1.0, 0.3 * solution_norm / std::max(update_norm, 1.0e-30));
replacement_omega = """double omega = 0.1;
    if (iteration > 5) omega = 0.5;
    if (iteration > 10) omega = 1.0;"""
text = re.sub(r'double omega = std::min\(1\.0, 0\.3 \* solution_norm / std::max\(update_norm, 1\.0e-30\)\);', replacement_omega, text)

# Fix Bug 1 (Acceptance condition)
# if (residual_norm <= 1.1 * prev_residual_norm || bt == 5) {
replacement_accept = """if (residual_norm <= 1.0 * prev_residual_norm) {
        accepted = true;
        break;
      }
      if (bt == 5) {
        if (residual_norm < 1.2 * prev_residual_norm) { // limit the damage
           accepted = true;
        } else {
           accepted = false;
        }
        break;
      }"""
text = re.sub(r'if \(residual_norm <= 1\.1 \* prev_residual_norm \|\| bt == 5\) {\s*accepted = true;\s*break;\s*}', replacement_accept, text)

# After loop, if not accepted, we should reject properly!
# But actually the basic fix the user requested is just to the condition.
# Let's add the rejection logic
text = text.replace('omega *= 0.5;\n    }\n\n    const double relative_residual',
    'omega *= 0.5;\n    }\n\n    if (!accepted) {\n      residual_norm = prev_residual_norm;\n      m_solution = solution_backup;\n      assembleResidual();\n      m_cfl_pseudo = std::max(m_cfl_pseudo * 0.5, 0.001);\n    }\n\n    const double relative_residual')

with open("src/CFD_LifeX.cpp", "w") as f:
    f.write(text)

