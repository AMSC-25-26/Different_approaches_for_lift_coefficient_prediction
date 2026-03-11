#include "CFD_LifeX.hpp"
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <cmath>

#include <deal.II/grid/grid_in.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>

// Physical constants
namespace
{
    constexpr double gamma_gas = 1.4;  // ratio of specific heats (air)
}

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD_LifeX::CFD_LifeX()
    : CFD("LifeX")
    , m_fe(dealii::FE_Q<2>(1), 5)       // 5 components: [rho, rho*u, rho*v, rho*E, nu_tilde]
    , m_dof_handler(m_triangulation)
{
}

// -----------------------------------------------------------------
// Pipeline stages
// -----------------------------------------------------------------

void CFD_LifeX::assemble()
{
    validateSetup();
    computeFreestreamState();

    // ------------------------------------------------------------------
    // Step 1: Read the mesh into the deal.II Triangulation
    // ------------------------------------------------------------------
    dealii::GridIn<2> grid_in;
    grid_in.attach_triangulation(m_triangulation);

    std::string filepath = m_mesh->filepath();
    std::ifstream mesh_file(filepath);
    if (!mesh_file.is_open())
    {
        throw std::runtime_error(
            "[LifeX] Cannot open mesh file: " + filepath);
    }

    grid_in.read(mesh_file);
    mesh_file.close();

    // ------------------------------------------------------------------
    // Step 2: Distribute degrees of freedom
    // ------------------------------------------------------------------
    m_dof_handler.distribute_dofs(m_fe);

    std::cout << "[LifeX] Mesh loaded: "
              << m_triangulation.n_active_cells() << " active cells, "
              << m_dof_handler.n_dofs() << " DoFs."
              << std::endl;

    // ------------------------------------------------------------------
    // Step 2b: Allocate linear algebra structures (monolithic)
    // ------------------------------------------------------------------
    dealii::DynamicSparsityPattern dsp(m_dof_handler.n_dofs(),
                                       m_dof_handler.n_dofs());
    dealii::DoFTools::make_sparsity_pattern(m_dof_handler, dsp);
    m_sparsity_pattern.copy_from(dsp);

    m_system_matrix.reinit(m_sparsity_pattern);

    m_solution.reinit(m_dof_handler.n_dofs());
    m_newton_update.reinit(m_dof_handler.n_dofs());
    m_system_rhs.reinit(m_dof_handler.n_dofs());

    std::cout << "[LifeX] Linear algebra allocated: "
              << m_sparsity_pattern.n_nonzero_elements()
              << " non-zero entries in system matrix."
              << std::endl;

    // ------------------------------------------------------------------
    // Step 3: Assemble the FEM residual (skeleton)
    // ------------------------------------------------------------------
    m_system_rhs = 0.0;

    dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
    dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

    dealii::FEValues<2> fe_values(m_fe,
                                  quadrature_formula,
                                  dealii::update_values |
                                  dealii::update_gradients |
                                  dealii::update_JxW_values);

    dealii::FEFaceValues<2> fe_face_values(m_fe,
                                           face_quadrature_formula,
                                           dealii::update_values |
                                           dealii::update_normal_vectors |
                                           dealii::update_JxW_values);

    const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
    const unsigned int n_q_points    = quadrature_formula.size();

    dealii::Vector<double> cell_rhs(dofs_per_cell);
    std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

    std::cout << "[LifeX] Assembling FEM residual (" 
              << dofs_per_cell << " DoFs/cell, "
              << n_q_points << " quadrature pts)..." << std::endl;

    // Solution values at quadrature points (5 components per q-point)
    std::vector<dealii::Vector<double>> present_solution_values(
        n_q_points, dealii::Vector<double>(5));

    // Solution values at face quadrature points
    const unsigned int n_face_q_points = face_quadrature_formula.size();
    std::vector<dealii::Vector<double>> face_solution_values(
        n_face_q_points, dealii::Vector<double>(5));

    for (const auto &cell : m_dof_handler.active_cell_iterators())
    {
        fe_values.reinit(cell);
        cell_rhs = 0;

        // Extract current solution at quadrature points
        fe_values.get_function_values(m_solution, present_solution_values);

        // Loop over quadrature points: compute Euler inviscid fluxes
        for (unsigned int q = 0; q < n_q_points; ++q)
        {
            // Conservative variables
            const double rho   = present_solution_values[q](0);
            const double rho_u = present_solution_values[q](1);
            const double rho_v = present_solution_values[q](2);
            const double rho_E = present_solution_values[q](3);

            // Primitive variables (guard against zero density)
            const double rho_safe = std::max(rho, 1.0e-12);
            const double u = rho_u / rho_safe;
            const double v = rho_v / rho_safe;

            // Pressure (ideal gas EOS)
            const double p = (gamma_gas - 1.0)
                             * (rho_E - 0.5 * rho * (u * u + v * v));

            // Convective (Euler) flux in x-direction:  F_x
            const double flux_x[4] = {rho_u,
                                      rho_u * u + p,
                                      rho_v * u,
                                      u * (rho_E + p)};

            // Convective (Euler) flux in y-direction:  F_y
            const double flux_y[4] = {rho_v,
                                      rho_u * v,
                                      rho_v * v + p,
                                      v * (rho_E + p)};

            const double JxW = fe_values.JxW(q);

            // Loop over local DoFs: weak form  ∫ ∇φ_i · F  dΩ
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
                const unsigned int c =
                    m_fe.system_to_component_index(i).first;

                if (c < 4)  // Euler equations (components 0..3)
                {
                    cell_rhs(i) +=
                        (fe_values.shape_grad(i, q)[0] * flux_x[c]
                       + fe_values.shape_grad(i, q)[1] * flux_y[c])
                        * JxW;
                }
                // Component 4 (Spalart-Allmaras ν̃) – TODO in a later step
            }
        }

        // ==============================================================
        // Boundary face integrals (weak BCs for Euler)
        // ==============================================================
        for (unsigned int f = 0; f < dealii::GeometryInfo<2>::faces_per_cell; ++f)
        {
            if (cell->face(f)->at_boundary())
            {
                fe_face_values.reinit(cell, f);

                const dealii::types::boundary_id boundary_id =
                    cell->face(f)->boundary_id();

                // Extract solution on this face
                fe_face_values.get_function_values(m_solution,
                                                   face_solution_values);

                if (boundary_id == 0)
                {
                    // --------------------------------------------------
                    // Wall (airfoil) – inviscid slip: u·n = 0
                    // Only the pressure flux survives on momentum eqs.
                    // --------------------------------------------------
                    for (unsigned int q = 0; q < n_face_q_points; ++q)
                    {
                        const double rho_w   = face_solution_values[q](0);
                        const double rho_u_w = face_solution_values[q](1);
                        const double rho_v_w = face_solution_values[q](2);
                        const double rho_E_w = face_solution_values[q](3);

                        const double rho_safe_w = std::max(rho_w, 1.0e-12);
                        const double u_w = rho_u_w / rho_safe_w;
                        const double v_w = rho_v_w / rho_safe_w;

                        const double p_w = (gamma_gas - 1.0)
                            * (rho_E_w - 0.5 * rho_w * (u_w * u_w + v_w * v_w));

                        const dealii::Tensor<1, 2> normal =
                            fe_face_values.normal_vector(q);
                        const double face_JxW = fe_face_values.JxW(q);

                        for (unsigned int i = 0; i < dofs_per_cell; ++i)
                        {
                            const unsigned int c =
                                m_fe.system_to_component_index(i).first;

                            // Pressure flux on momentum equations only
                            if (c == 1 || c == 2)
                            {
                                const unsigned int dir = c - 1;  // 0→x, 1→y
                                cell_rhs(i) -=
                                    fe_face_values.shape_value(i, q)
                                    * p_w * normal[dir]
                                    * face_JxW;
                            }
                        }
                    }
                }
                else if (boundary_id == 1)
                {
                    // --------------------------------------------------
                    // Far-field: Lax-Friedrichs numerical flux
                    //   H = ½(F_int·n + F_ext·n) - ½λ(U_ext - U_int)
                    // --------------------------------------------------
                    for (unsigned int q = 0; q < n_face_q_points; ++q)
                    {
                        // Normal vector
                        const double nx = fe_face_values.normal_vector(q)[0];
                        const double ny = fe_face_values.normal_vector(q)[1];

                        // --- External (freestream) state ---
                        const double U_ext[4] = {m_rho_inf,
                                                  m_rho_inf * m_u_inf,
                                                  m_rho_inf * m_v_inf,
                                                  m_rho_inf * m_E_inf};
                        const double p_ext  = m_p_inf;
                        const double Vn_ext = m_u_inf * nx + m_v_inf * ny;

                        // --- Internal state ---
                        const double rho_int  = face_solution_values[q](0);
                        const double rhou_int = face_solution_values[q](1);
                        const double rhov_int = face_solution_values[q](2);
                        const double rhoE_int = face_solution_values[q](3);

                        const double rho_int_safe = std::max(rho_int, 1.0e-12);
                        const double u_int = rhou_int / rho_int_safe;
                        const double v_int = rhov_int / rho_int_safe;

                        const double p_int = (gamma_gas - 1.0)
                            * (rhoE_int - 0.5 * rho_int * (u_int * u_int + v_int * v_int));
                        const double Vn_int = u_int * nx + v_int * ny;

                        const double U_int[4] = {rho_int, rhou_int, rhov_int, rhoE_int};

                        // --- Normal fluxes  F(U)·n ---
                        const double F_ext_n[4] = {
                            U_ext[0] * Vn_ext,
                            U_ext[1] * Vn_ext + p_ext * nx,
                            U_ext[2] * Vn_ext + p_ext * ny,
                            (U_ext[3] + p_ext) * Vn_ext};

                        const double F_int_n[4] = {
                            U_int[0] * Vn_int,
                            U_int[1] * Vn_int + p_int * nx,
                            U_int[2] * Vn_int + p_int * ny,
                            (U_int[3] + p_int) * Vn_int};

                        // --- Maximum wave speed (dissipation) ---
                        const double a_int = std::sqrt(
                            gamma_gas * std::max(p_int, 1.0e-12) / rho_int_safe);
                        const double lambda = std::abs(Vn_int) + a_int;

                        // --- Lax-Friedrichs flux ---
                        double H[4];
                        for (int c = 0; c < 4; ++c)
                            H[c] = 0.5 * (F_int_n[c] + F_ext_n[c])
                                 - 0.5 * lambda * (U_ext[c] - U_int[c]);

                        const double face_JxW = fe_face_values.JxW(q);

                        // --- Assemble into cell_rhs ---
                        for (unsigned int i = 0; i < dofs_per_cell; ++i)
                        {
                            const unsigned int comp =
                                m_fe.system_to_component_index(i).first;

                            if (comp < 4)
                            {
                                cell_rhs(i) -= H[comp]
                                    * fe_face_values.shape_value(i, q)
                                    * face_JxW;
                            }
                        }
                    }
                }
            }
        }

        cell->get_dof_indices(local_dof_indices);

        for (unsigned int i = 0; i < dofs_per_cell; ++i)
            m_system_rhs(local_dof_indices[i]) += cell_rhs(i);
    }

    std::cout << "[LifeX] Residual assembly skeleton complete." << std::endl;

    m_assembled = true;
    std::cout << "[LifeX] Assembly complete." << std::endl;
}

// -----------------------------------------------------------------
// Freestream state computation (ISA 5000 m)
// -----------------------------------------------------------------

void CFD_LifeX::computeFreestreamState()
{
    // Base flight conditions (ISA 5000 m)
    m_p_inf   = 54000.0;   // [Pa]
    m_rho_inf = 0.74;      // [kg/m^3]
    const double mach = 0.35;

    // Angle of attack (override via setParameter("alpha", "..."))
    const std::string alpha_str = getParameter("alpha");
    m_alpha_deg = alpha_str.empty() ? 0.0 : std::stod(alpha_str);
    const double alpha_rad = m_alpha_deg * M_PI / 180.0;

    // Speed of sound and velocity magnitude
    const double a_inf = std::sqrt(gamma_gas * m_p_inf / m_rho_inf);
    const double V_inf = mach * a_inf;

    // Velocity components
    m_u_inf = V_inf * std::cos(alpha_rad);
    m_v_inf = V_inf * std::sin(alpha_rad);

    // Total specific energy:  E = p / ((γ-1)ρ) + ½(u² + v²)
    m_E_inf = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf)
              + 0.5 * (m_u_inf * m_u_inf + m_v_inf * m_v_inf);

    std::cout << "[LifeX] Freestream state (ISA 5000 m):" << std::endl
              << "        alpha = " << m_alpha_deg << " deg" << std::endl
              << "        rho   = " << m_rho_inf << " kg/m^3" << std::endl
              << "        p     = " << m_p_inf << " Pa" << std::endl
              << "        V_inf = " << V_inf << " m/s  (Mach " << mach << ")" << std::endl
              << "        u_inf = " << m_u_inf << " m/s" << std::endl
              << "        v_inf = " << m_v_inf << " m/s" << std::endl
              << "        E_inf = " << m_E_inf << " J/kg" << std::endl;
}

void CFD_LifeX::assembleLinearized()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[LifeX] Cannot linearize before assembly. Call assemble() first.");
    }

    std::cout << "[LifeX] Assembling linearized system (Newton)..." << std::endl;

    // TODO: Build the Jacobian for Newton linearization via LifeX.

    std::cout << "[LifeX] Linearized assembly complete." << std::endl;
}

void CFD_LifeX::solve()
{
    if (!m_assembled)
    {
        throw std::runtime_error(
            "[LifeX] System not assembled. Call assemble() first.");
    }

    std::cout << "[LifeX] Launching FEM solver..." << std::endl;

    // TODO: Invoke LifeX linear/non-linear solver.

    m_solved = true;
    std::cout << "[LifeX] Solver finished." << std::endl;
}

void CFD_LifeX::output(const std::string &outputDir)
{
    if (!m_solved)
    {
        throw std::runtime_error(
            "[LifeX] No solution available. Call solve() first.");
    }

    std::cout << "[LifeX] Writing results to " << outputDir << std::endl;

    if (!std::filesystem::exists(outputDir))
    {
        std::filesystem::create_directories(outputDir);
    }

    // TODO: Export solution in VTK / HDF5 format via LifeX.

    std::cout << "[LifeX] Output complete." << std::endl;
}

// -----------------------------------------------------------------
// Post-processing
// -----------------------------------------------------------------

double CFD_LifeX::computeLiftCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[LifeX] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Integrate pressure and viscous forces on the airfoil boundary.
    std::cout << "[LifeX] Computing lift coefficient (stub)." << std::endl;
    return 0.0;
}

double CFD_LifeX::computeDragCoefficient() const
{
    if (!m_solved)
    {
        std::cerr << "[LifeX] Warning: solve() has not been called yet." << std::endl;
        return 0.0;
    }

    // TODO: Integrate pressure and viscous forces on the airfoil boundary.
    std::cout << "[LifeX] Computing drag coefficient (stub)." << std::endl;
    return 0.0;
}
