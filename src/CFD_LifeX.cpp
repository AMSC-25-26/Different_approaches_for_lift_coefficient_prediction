#include "CFD_LifeX.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <deal.II/base/mpi.h>

// Rank-0 guard: prevents 4× duplicate output with multiple MPI processes.
#define LIFEX_LOG \
  if (dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0) LIFEX_LOG

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

// Physical constants & Spalart-Allmaras closure coefficients
namespace {
constexpr double gamma_gas = 1.4; // ratio of specific heats (air)
constexpr double c_p_air =
    1004.5; // specific heat at constant pressure [J/(kg·K)]

// --- Spalart-Allmaras model constants (standard SA-neg) ---
constexpr double c_b1 = 0.1355;
constexpr double c_b2 = 0.622;
constexpr double sigma_sa = 2.0 / 3.0; // σ in the SA model
constexpr double kappa_sa = 0.41;       // von Kármán constant
constexpr double c_w2 = 0.3;
constexpr double c_w3 = 2.0;
constexpr double c_v1 = 7.1;
constexpr double c_t3 = 1.2;
constexpr double c_t4 = 0.5;

// Derived constant  c_w1 = c_b1/κ² + (1+c_b2)/σ
constexpr double c_w1 =
    c_b1 / (kappa_sa * kappa_sa) + (1.0 + c_b2) / sigma_sa;
} // namespace

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD_LifeX::CFD_LifeX()
    : CFD("LifeX"),
      m_fe(dealii::FE_Q<2>(1),
           5) // 5 components: [rho, rho*u, rho*v, rho*E, rho*nu_tilde]
      ,
      m_dof_handler(m_triangulation) {}

// -----------------------------------------------------------------
// Pipeline stages
// -----------------------------------------------------------------

void CFD_LifeX::assemble() {
  validateSetup();
  computeFreestreamState();

  // ------------------------------------------------------------------
  // Step 1: Read the mesh into the deal.II Triangulation (only once)
  // ------------------------------------------------------------------
  if (!m_mesh_loaded) {
    dealii::GridIn<2> grid_in;
    grid_in.attach_triangulation(m_triangulation);

    std::string filepath = m_mesh->filepath();
    LIFEX_LOG << "[LifeX] Loading mesh from: " << filepath << std::endl;

    if (!std::filesystem::exists(filepath)) {
      throw std::runtime_error("[LifeX] Cannot find mesh file: " + filepath);
    }

    // Open the mesh file
    std::ifstream mesh_file(filepath);
    if (!mesh_file.is_open()) {
        throw std::runtime_error("[LifeX] Failed to open mesh file: " + filepath);
    }

    grid_in.read_msh(mesh_file);
    mesh_file.close();

    // Cache wall vertices for distance computation
    initializeWallPoints();


    // ------------------------------------------------------------------
    // Step 2: Distribute degrees of freedom
    // ------------------------------------------------------------------
    m_dof_handler.distribute_dofs(m_fe);

    LIFEX_LOG << "[LifeX] Mesh loaded: " << m_triangulation.n_active_cells()
              << " active cells, " << m_dof_handler.n_dofs() << " DoFs."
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

    LIFEX_LOG << "[LifeX] Linear algebra allocated: "
              << m_sparsity_pattern.n_nonzero_elements()
              << " non-zero entries in system matrix." << std::endl;

    // ------------------------------------------------------------------
    // Step 2c: Initialize solution to freestream (uniform) state
    // ------------------------------------------------------------------
    initializeSolutionToFreestream();

    m_mesh_loaded = true;
  }

  // ------------------------------------------------------------------
  // Step 3: Assemble the FEM residual
  // ------------------------------------------------------------------
  assembleResidual();

  m_assembled = true;
  LIFEX_LOG << "[LifeX] Assembly complete." << std::endl;
}

// -----------------------------------------------------------------
// Initialize solution to uniform freestream
// -----------------------------------------------------------------

void CFD_LifeX::initializeSolutionToFreestream() {
  LIFEX_LOG << "[LifeX] Initializing solution to freestream state..."
            << std::endl;

  // Freestream conservative state
  const double U_inf[5] = {
      m_rho_inf,                         // ρ
      m_rho_inf * m_u_inf,               // ρu
      m_rho_inf * m_v_inf,               // ρv
      m_rho_inf * m_E_inf,               // ρE
      m_rho_inf * m_nu_tilde_inf         // ρν̃
  };

  // Loop over all DoFs and set each component to its freestream value
  for (unsigned int i = 0; i < m_dof_handler.n_dofs(); ++i) {
    const unsigned int comp =
        m_fe.system_to_component_index(i % m_fe.dofs_per_cell).first;
    // More robust: use the component extractor from the DoFHandler
  }

  // Use deal.II's VectorTools to interpolate a constant function
  // We need a vector-valued function returning the freestream state
  // at all points. For simplicity, set DoF-by-DoF using component index.

  // Each DoF belongs to a specific component. Walk over cells and set.
  std::vector<dealii::types::global_dof_index> local_dof_indices(
      m_fe.dofs_per_cell);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    cell->get_dof_indices(local_dof_indices);
    for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
      const unsigned int comp = m_fe.system_to_component_index(i).first;
      m_solution(local_dof_indices[i]) = U_inf[comp];
    }
  }

  LIFEX_LOG << "[LifeX] Solution initialized: L2 norm = "
            << m_solution.l2_norm() << std::endl;
}

// -----------------------------------------------------------------
// Assemble FEM residual (RHS only) from current m_solution
// -----------------------------------------------------------------

void CFD_LifeX::assembleResidual() {
  m_system_rhs = 0.0;

  dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
  dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

  dealii::FEValues<2> fe_values(m_fe, quadrature_formula,
                                dealii::update_values |
                                    dealii::update_gradients |
                                    dealii::update_JxW_values |
                                    dealii::update_quadrature_points);

  dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature_formula,
      dealii::update_values | dealii::update_gradients |
          dealii::update_normal_vectors | dealii::update_JxW_values);

  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const unsigned int n_q_points = quadrature_formula.size();

  dealii::Vector<double> cell_rhs(dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

  // Solution values at quadrature points (5 components per q-point)
  std::vector<dealii::Vector<double>> present_solution_values(
      n_q_points, dealii::Vector<double>(5));

  // Solution GRADIENTS at quadrature points (5 components × 2D gradient)
  std::vector<std::vector<dealii::Tensor<1, 2>>> present_solution_gradients(
      n_q_points, std::vector<dealii::Tensor<1, 2>>(5));

  // Solution values / gradients at face quadrature points
  const unsigned int n_face_q_points = face_quadrature_formula.size();
  std::vector<dealii::Vector<double>> face_solution_values(
      n_face_q_points, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> face_solution_gradients(
      n_face_q_points, std::vector<dealii::Tensor<1, 2>>(5));

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    cell_rhs = 0;

    // Extract current solution at quadrature points
    fe_values.get_function_values(m_solution, present_solution_values);
    fe_values.get_function_gradients(m_solution, present_solution_gradients);

    // Loop over quadrature points: compute Euler + viscous + SA fluxes
    for (unsigned int q = 0; q < n_q_points; ++q) {
      // Conservative variables
      const double rho = present_solution_values[q](0);
      const double rho_u = present_solution_values[q](1);
      const double rho_v = present_solution_values[q](2);
      const double rho_E = present_solution_values[q](3);

      // Primitive variables (guard against zero density)
      const double rho_safe = std::max(rho, 1.0e-12);
      const double u = rho_u / rho_safe;
      const double v = rho_v / rho_safe;

      // Pressure (ideal gas EOS) – clamped to avoid negative pressure
      const double p = std::max(
          (gamma_gas - 1.0) * (rho_E - 0.5 * rho * (u * u + v * v)),
          1.0e-6 * m_p_inf);

      // Convective (Euler) flux in x-direction:  F_x
      const double flux_x[4] = {rho_u, rho_u * u + p, rho_v * u,
                                u * (rho_E + p)};

      // Convective (Euler) flux in y-direction:  F_y
      const double flux_y[4] = {rho_v, rho_u * v, rho_v * v + p,
                                v * (rho_E + p)};

      const double JxW = fe_values.JxW(q);

      // Loop over local DoFs: weak form  ∫ ∇φ_i · F  dΩ
      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int c = m_fe.system_to_component_index(i).first;

        if (c < 4) // Euler equations (components 0..3)
        {
          cell_rhs(i) += (fe_values.shape_grad(i, q)[0] * flux_x[c] +
                          fe_values.shape_grad(i, q)[1] * flux_y[c]) *
                         JxW;
        }
      }

      // ==========================================================
      // Viscous (diffusive) flux terms – Navier-Stokes
      // ==========================================================

      // Gradients of conservative variables
      const dealii::Tensor<1, 2> &grad_rho =
          present_solution_gradients[q][0];
      const dealii::Tensor<1, 2> &grad_rho_u =
          present_solution_gradients[q][1];
      const dealii::Tensor<1, 2> &grad_rho_v =
          present_solution_gradients[q][2];
      const dealii::Tensor<1, 2> &grad_rho_E =
          present_solution_gradients[q][3];

      // Velocity gradients (from conservative → primitive)
      const double du_dx = (grad_rho_u[0] - u * grad_rho[0]) / rho_safe;
      const double du_dy = (grad_rho_u[1] - u * grad_rho[1]) / rho_safe;
      const double dv_dx = (grad_rho_v[0] - v * grad_rho[0]) / rho_safe;
      const double dv_dy = (grad_rho_v[1] - v * grad_rho[1]) / rho_safe;

      // Divergence of velocity
      const double div_u = du_dx + dv_dy;

      // SA eddy viscosity ν_t = ν̃ · f_v1(χ)
      const double nu_tilde = std::max(present_solution_values[q](4) / rho_safe, 0.0);
      const double nu_lam = m_mu_inf / rho_safe; // kinematic viscosity
      const double chi = nu_tilde / std::max(nu_lam, 1.0e-20);
      const double chi3 = chi * chi * chi;
      const double f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
      const double mu_t = rho * nu_tilde * f_v1;

      // Shock-capturing artificial viscosity  μ_num = c_art_visc * ρ * |V| * h
      const double h_cell = cell->diameter();
      const double V_mag = std::sqrt(u * u + v * v);
      const double mu_num = m_c_art_visc * rho * V_mag * h_cell;

      // Effective dynamic viscosity (physical + turbulent + numerical)
      const double mu_eff = m_mu_inf + mu_t + mu_num;

      // Viscous stress tensor  τ = μ_eff ( ∇u + ∇uᵀ − ⅔(∇·u)I )
      const double tau_xx = mu_eff * (2.0 * du_dx - (2.0 / 3.0) * div_u);
      const double tau_yy = mu_eff * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
      const double tau_xy = mu_eff * (du_dy + dv_dx);

      // Temperature gradient (for heat flux)
      const double R_air = c_p_air * (gamma_gas - 1.0) / gamma_gas;
      const double T = p / (rho_safe * R_air);

      const double dp_dx =
          (gamma_gas - 1.0) *
          (grad_rho_E[0] - 0.5 * (u * u + v * v) * grad_rho[0] -
           rho * (u * du_dx + v * dv_dx));
      const double dp_dy =
          (gamma_gas - 1.0) *
          (grad_rho_E[1] - 0.5 * (u * u + v * v) * grad_rho[1] -
           rho * (u * du_dy + v * dv_dy));

      const double dT_dx =
          (dp_dx - T * R_air * grad_rho[0]) / (rho_safe * R_air);
      const double dT_dy =
          (dp_dy - T * R_air * grad_rho[1]) / (rho_safe * R_air);

      // Effective thermal conductivity  k_eff = c_p (μ/Pr + μ_t/Pr_t)
      const double k_eff = c_p_air * (m_mu_inf / m_Pr + mu_t / m_Pr_t);

      // Viscous flux tensor
      const double visc_flux_x[4] = {0.0, tau_xx, tau_xy,
                                     u * tau_xx + v * tau_xy + k_eff * dT_dx};
      const double visc_flux_y[4] = {0.0, tau_xy, tau_yy,
                                     u * tau_xy + v * tau_yy + k_eff * dT_dy};

      // Weak form:  −∫ ∇φ_i · G  dΩ
      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int c = m_fe.system_to_component_index(i).first;

        if (c >= 1 && c <= 3) // momentum + energy
        {
          cell_rhs(i) -= (fe_values.shape_grad(i, q)[0] * visc_flux_x[c] +
                          fe_values.shape_grad(i, q)[1] * visc_flux_y[c]) *
                         JxW;
        }
      }

      // ==========================================================
      // Spalart-Allmaras transport equation (component 4: ρ ν̃)
      // ==========================================================

      // Gradient of ν̃
      const dealii::Tensor<1, 2> &grad_rho_nu_tilde =
          present_solution_gradients[q][4];
      const double dnt_dx =
          (grad_rho_nu_tilde[0] - nu_tilde * grad_rho[0]) / rho_safe;
      const double dnt_dy =
          (grad_rho_nu_tilde[1] - nu_tilde * grad_rho[1]) / rho_safe;

      // Smoothed vorticity |Ω| = sqrt((∂v/∂x−∂u/∂y)²+ε²)  — C¹ continuity
      // avoids the kink of std::abs that corrupts FD Jacobian consistency.
      constexpr double omega_eps = 1.0e-8;
      const double omega_raw = dv_dx - du_dy;
      const double omega_mag = std::sqrt(omega_raw * omega_raw + omega_eps * omega_eps);

      // Wall distance computation from cached wall points
      const double d_wall = computeDistanceToWall(fe_values.quadrature_point(q));

      const double f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
      const double S_tilde =
          omega_mag +
          nu_tilde * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
      const double S_tilde_safe = std::max(S_tilde, 1.0e-20);

      // Production
      const double production = c_b1 * S_tilde_safe * nu_tilde;

      // Destruction
      const double r_arg =
          nu_tilde / (S_tilde_safe * kappa_sa * kappa_sa * d_wall * d_wall);
      const double r_sa = std::min(r_arg, 10.0);
      const double g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
      const double g6 = std::pow(g_sa, 6.0);
      const double c_w3_6 = std::pow(c_w3, 6.0);
      const double f_w =
          g_sa * std::pow((1.0 + c_w3_6) / (g6 + c_w3_6), 1.0 / 6.0);
      const double destruction =
          c_w1 * f_w * (nu_tilde * nu_tilde) / (d_wall * d_wall);

      // Diffusion
      const double diff_coeff = (nu_lam + nu_tilde) / sigma_sa;
      const double grad_nt_sq = dnt_dx * dnt_dx + dnt_dy * dnt_dy;
      const double cb2_source = (c_b2 / sigma_sa) * grad_nt_sq;

      // Source contribution for comp 4
      const double sa_source = (production - destruction + cb2_source) * rho;

      // SUPG relaxation parameter for SA equation
      // τ_SA = (2|V|/h + 4(ν_lam + ν̃/σ)/h²)^-1
      const double V_mag_safe = std::max(V_mag, 1.0e-12);
      const double tau_SA = 1.0 / (2.0 * V_mag_safe / h_cell + 
                                   4.0 * diff_coeff / (h_cell * h_cell));

      // Strong residual of SA (advection + source, omitting 2nd order diffusion on Q1)
      // R_SA = V · ∇(ρν̃) - sa_source
      const double R_SA = u * grad_rho_nu_tilde[0] + v * grad_rho_nu_tilde[1] - sa_source;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int c = m_fe.system_to_component_index(i).first;

        if (c == 4) {
          // SA Galerkin convective flux: ∫ ∇φ · (u·ρν̃, v·ρν̃) dΩ
          const double rho_nu_tilde_q = present_solution_values[q](4);
          cell_rhs(i) += (fe_values.shape_grad(i, q)[0] * u * rho_nu_tilde_q +
                          fe_values.shape_grad(i, q)[1] * v * rho_nu_tilde_q) *
                         JxW;

          // Diffusion
          cell_rhs(i) -= diff_coeff *
                         (fe_values.shape_grad(i, q)[0] * dnt_dx +
                          fe_values.shape_grad(i, q)[1] * dnt_dy) *
                         JxW;
          // Galerkin Source
          cell_rhs(i) += fe_values.shape_value(i, q) * sa_source * JxW;

          // SUPG Stabilization
          const double v_dot_grad_phi = u * fe_values.shape_grad(i, q)[0] + 
                                        v * fe_values.shape_grad(i, q)[1];
          cell_rhs(i) -= m_c_supg_sa * tau_SA * v_dot_grad_phi * R_SA * JxW;
        }
      }
    }

    // ==============================================================
    // Boundary face integrals (weak BCs)
    // ==============================================================
    for (unsigned int f = 0; f < cell->n_faces();
         ++f) {
      if (cell->face(f)->at_boundary()) {
        fe_face_values.reinit(cell, f);

        const dealii::types::boundary_id boundary_id =
            cell->face(f)->boundary_id();

        fe_face_values.get_function_values(m_solution, face_solution_values);
        fe_face_values.get_function_gradients(m_solution,
                                              face_solution_gradients);

        if (boundary_id == 1) {
          // --------------------------------------------------
          // Wall (airfoil) – no-slip viscous wall
          // --------------------------------------------------
          for (unsigned int q = 0; q < n_face_q_points; ++q) {
            const double rho_w = face_solution_values[q](0);
            const double rho_u_w = face_solution_values[q](1);
            const double rho_v_w = face_solution_values[q](2);
            const double rho_E_w = face_solution_values[q](3);

            const double rho_safe_w = std::max(rho_w, 1.0e-12);
            const double u_w = rho_u_w / rho_safe_w;
            const double v_w = rho_v_w / rho_safe_w;

            const double p_w = std::max(
                (gamma_gas - 1.0) *
                (rho_E_w - 0.5 * rho_w * (u_w * u_w + v_w * v_w)),
                1.0e-6 * m_p_inf);

            const dealii::Tensor<1, 2> normal =
                fe_face_values.normal_vector(q);
            const double face_JxW = fe_face_values.JxW(q);

            // Viscous stress at wall
            const dealii::Tensor<1, 2> &wg_rho_u =
                face_solution_gradients[q][1];
            const dealii::Tensor<1, 2> &wg_rho_v =
                face_solution_gradients[q][2];
            const dealii::Tensor<1, 2> &wg_rho =
                face_solution_gradients[q][0];

            const double uw_dx =
                (wg_rho_u[0] - u_w * wg_rho[0]) / rho_safe_w;
            const double uw_dy =
                (wg_rho_u[1] - u_w * wg_rho[1]) / rho_safe_w;
            const double vw_dx =
                (wg_rho_v[0] - v_w * wg_rho[0]) / rho_safe_w;
            const double vw_dy =
                (wg_rho_v[1] - v_w * wg_rho[1]) / rho_safe_w;
            const double div_uw = uw_dx + vw_dy;

            const double tw_xx =
                m_mu_inf * (2.0 * uw_dx - (2.0 / 3.0) * div_uw);
            const double tw_yy =
                m_mu_inf * (2.0 * vw_dy - (2.0 / 3.0) * div_uw);
            const double tw_xy = m_mu_inf * (uw_dy + vw_dx);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int c =
                  m_fe.system_to_component_index(i).first;

              if (c == 1) // x-momentum
              {
                cell_rhs(i) -=
                    fe_face_values.shape_value(i, q) *
                    (p_w * normal[0] - tw_xx * normal[0] -
                     tw_xy * normal[1]) *
                    face_JxW;
              } else if (c == 2) // y-momentum
              {
                cell_rhs(i) -=
                    fe_face_values.shape_value(i, q) *
                    (p_w * normal[1] - tw_xy * normal[0] -
                     tw_yy * normal[1]) *
                    face_JxW;
              } else if (c == 4) // SA: ν̃ = 0 on wall (Nitsche penalty ∝ μ/h)
              {
                // Scales with mesh: cond(J) stays O(h⁻²) instead of blowing up.
                const double h_face_sa = cell->face(f)->diameter();
                const double penalty_sa = m_mu_inf / std::max(h_face_sa, 1.0e-12);
                const double nu_tilde_w =
                    face_solution_values[q](4) / rho_safe_w;
                cell_rhs(i) -= penalty_sa * fe_face_values.shape_value(i, q) *
                               rho_w * nu_tilde_w * face_JxW;
              }
            }
          }
        } else if (boundary_id == 2) {
          // --------------------------------------------------
          // Far-field: Lax-Friedrichs numerical flux
          // --------------------------------------------------
          for (unsigned int q = 0; q < n_face_q_points; ++q) {
            const double nx = fe_face_values.normal_vector(q)[0];
            const double ny = fe_face_values.normal_vector(q)[1];

            // External (freestream) state
            const double U_ext[4] = {m_rho_inf, m_rho_inf * m_u_inf,
                                     m_rho_inf * m_v_inf,
                                     m_rho_inf * m_E_inf};
            const double p_ext = m_p_inf;
            const double Vn_ext = m_u_inf * nx + m_v_inf * ny;

            // Internal state
            const double rho_int = face_solution_values[q](0);
            const double rhou_int = face_solution_values[q](1);
            const double rhov_int = face_solution_values[q](2);
            const double rhoE_int = face_solution_values[q](3);

            const double rho_int_safe = std::max(rho_int, 1.0e-12);
            const double u_int = rhou_int / rho_int_safe;
            const double v_int = rhov_int / rho_int_safe;

            const double p_int = std::max(
                (gamma_gas - 1.0) *
                (rhoE_int -
                 0.5 * rho_int * (u_int * u_int + v_int * v_int)),
                1.0e-6 * m_p_inf);
            const double Vn_int = u_int * nx + v_int * ny;

            const double U_int[4] = {rho_int, rhou_int, rhov_int,
                                     rhoE_int};

            // Normal fluxes
            const double F_ext_n[4] = {
                U_ext[0] * Vn_ext, U_ext[1] * Vn_ext + p_ext * nx,
                U_ext[2] * Vn_ext + p_ext * ny,
                (U_ext[3] + p_ext) * Vn_ext};

            const double F_int_n[4] = {
                U_int[0] * Vn_int, U_int[1] * Vn_int + p_int * nx,
                U_int[2] * Vn_int + p_int * ny,
                (U_int[3] + p_int) * Vn_int};

            // Maximum wave speed
            const double a_int = std::sqrt(
                std::max(gamma_gas * p_int / rho_int_safe, 1.0e-12));
            const double lambda = std::abs(Vn_int) + a_int;

            // Lax-Friedrichs flux
            double H[4];
            for (int c = 0; c < 4; ++c)
              H[c] = 0.5 * (F_int_n[c] + F_ext_n[c]) -
                     0.5 * lambda * (U_ext[c] - U_int[c]);

            const double face_JxW = fe_face_values.JxW(q);

            // SA far-field flux
            const double nt_ext = std::max(m_nu_tilde_inf, 0.0);
            const double nt_int = std::max(face_solution_values[q](4) /
                                  std::max(rho_int, 1.0e-12), 0.0);
            const double F_nt_ext = nt_ext * Vn_ext;
            const double F_nt_int = nt_int * Vn_int;
            const double H_nt =
                0.5 * (F_nt_int + F_nt_ext) -
                0.5 * lambda *
                    (m_rho_inf * nt_ext - rho_int * nt_int);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int comp =
                  m_fe.system_to_component_index(i).first;

              if (comp < 4) {
                cell_rhs(i) -= H[comp] *
                               fe_face_values.shape_value(i, q) *
                               face_JxW;
              } else if (comp == 4) {
                cell_rhs(i) -= H_nt *
                               fe_face_values.shape_value(i, q) *
                               face_JxW;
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
}

// -----------------------------------------------------------------
// Freestream state computation (ISA 5000 m)
// -----------------------------------------------------------------

void CFD_LifeX::computeFreestreamState() {
  // Base flight conditions (ISA 5000 m)
  m_p_inf = 54000.0; // [Pa]
  m_rho_inf = 0.74;  // [kg/m^3]
  const double mach = 0.35;

  // Angle of attack
  const std::string alpha_str = getParameter("alpha");
  m_alpha_deg = alpha_str.empty() ? 0.0 : std::stod(alpha_str);
  const double alpha_rad = m_alpha_deg * M_PI / 180.0;

  // Speed of sound and velocity magnitude
  const double a_inf = std::sqrt(gamma_gas * m_p_inf / m_rho_inf);
  m_V_inf = mach * a_inf;

  // Velocity components
  m_u_inf = m_V_inf * std::cos(alpha_rad);
  m_v_inf = m_V_inf * std::sin(alpha_rad);

  // Total specific energy
  m_E_inf = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf) +
            0.5 * (m_u_inf * m_u_inf + m_v_inf * m_v_inf);

  LIFEX_LOG << "[LifeX] Freestream state (ISA 5000 m):" << std::endl
            << "        alpha = " << m_alpha_deg << " deg" << std::endl
            << "        rho   = " << m_rho_inf << " kg/m^3" << std::endl
            << "        p     = " << m_p_inf << " Pa" << std::endl
            << "        V_inf = " << m_V_inf << " m/s  (Mach " << mach << ")"
            << std::endl
            << "        u_inf = " << m_u_inf << " m/s" << std::endl
            << "        v_inf = " << m_v_inf << " m/s" << std::endl
            << "        E_inf = " << m_E_inf << " J/kg" << std::endl;

  // SA freestream: ν̃_∞ ≈ 3 × ν_∞
  const double nu_inf = m_mu_inf / m_rho_inf;
  m_nu_tilde_inf = 3.0 * nu_inf;

  // Reference chord (trailing edge x ≈ 1.0, LE x ≈ 0.0)
  m_c_ref = 1.0;

  LIFEX_LOG << "        ν̃_inf = " << m_nu_tilde_inf << " m²/s" << std::endl;
}

// -----------------------------------------------------------------
// Wall distance computation for SA model
// -----------------------------------------------------------------

void CFD_LifeX::initializeWallPoints() {
  m_wall_points.clear();
  auto point_cmp = [](const dealii::Point<2> &a, const dealii::Point<2> &b) {
    return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
  };
  std::set<dealii::Point<2>, decltype(point_cmp)> unique_points(point_cmp);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    for (unsigned int f = 0; f < cell->n_faces(); ++f) {
      if (cell->face(f)->at_boundary() && cell->face(f)->boundary_id() == 1) {
        for (unsigned int v = 0; v < dealii::GeometryInfo<2>::vertices_per_face; ++v) {
          unique_points.insert(cell->face(f)->vertex(v));
        }
      }
    }
  }

  m_wall_points.assign(unique_points.begin(), unique_points.end());
  LIFEX_LOG << "[LifeX] Cached " << m_wall_points.size() << " wall points for SA distance." << std::endl;
}

double CFD_LifeX::computeDistanceToWall(const dealii::Point<2> &p) const {
  if (m_wall_points.empty()) return 1.0; // Fallback if no wall
  double min_dist = std::numeric_limits<double>::max();
  for (const auto &wp : m_wall_points) {
    const double dist = p.distance(wp);
    if (dist < min_dist) min_dist = dist;
  }
  return std::max(min_dist, 1.0e-12);
}

// -----------------------------------------------------------------
// Linearized system (Newton Jacobian)
// -----------------------------------------------------------------

void CFD_LifeX::assembleLinearized() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] Cannot linearize before assembly. Call assemble() first.");
  }

  LIFEX_LOG << "[LifeX] Assembling linearized system (Newton)..." << std::endl;

  m_system_matrix = 0.0;

  dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
  dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

  dealii::FEValues<2> fe_values(m_fe, quadrature_formula,
                                dealii::update_values |
                                    dealii::update_gradients |
                                    dealii::update_JxW_values |
                                    dealii::update_quadrature_points);

  dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature_formula,
      dealii::update_values | dealii::update_gradients |
          dealii::update_normal_vectors | dealii::update_JxW_values);

  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const unsigned int n_q_points = quadrature_formula.size();

  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

  // Solution at quadrature points
  std::vector<dealii::Vector<double>> sol_values(n_q_points,
                                                 dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> sol_gradients(
      n_q_points, std::vector<dealii::Tensor<1, 2>>(5));

  // Face quadrature
  const unsigned int n_face_q = face_quadrature_formula.size();
  std::vector<dealii::Vector<double>> face_sol_values(
      n_face_q, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> face_sol_gradients(
      n_face_q, std::vector<dealii::Tensor<1, 2>>(5));

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    cell_matrix = 0;

    fe_values.get_function_values(m_solution, sol_values);
    fe_values.get_function_gradients(m_solution, sol_gradients);

    for (unsigned int q = 0; q < n_q_points; ++q) {
      const double JxW = fe_values.JxW(q);
      const double rho = sol_values[q](0);
      const double rho_u = sol_values[q](1);
      const double rho_v = sol_values[q](2);
      const double rho_E = sol_values[q](3);

      const double rho_s = std::max(rho, 1.0e-12);
      const double u = rho_u / rho_s;
      const double v = rho_v / rho_s;
      const double V2 = u * u + v * v;
      const double p = std::max((gamma_gas - 1.0) * (rho_E - 0.5 * rho * V2),
                                1.0e-6 * m_p_inf);
      const double H = (rho_E + p) / rho_s;

      // ==========================================================
      // STRADA B (ACTIVE) — Full FD Jacobian with gradient perturbation
      // ==========================================================
      // Viscous fluxes F_visc depend primarily on ∇U. Perturbing only U
      // at fixed ∇U (old code) missed the dominant viscous Jacobian columns.
      //
      // Two passes per quadrature point:
      //   Pass 1 (5 evals): ∂F/∂U_k  at fixed ∇U  — convective + SA source
      //   Pass 2 (10 evals): ∂F/∂(∇U_c)[d] at fixed U — viscous stress, heat flux, SA diffusion
      //                      scattered via chain rule ∂(∇U_c)/∂U_j = ∇φ_j
      // Total: 16 flux evaluations per q-point (1 base + 5 + 10).

      // ── Flux lambda: returns (τ_SA, R_SA) ──────────────────────
      auto evalF = [&](const dealii::Vector<double>& U_,
                        const std::vector<dealii::Tensor<1,2>>& gU_,
                        std::vector<double>& Fx_, std::vector<double>& Fy_,
                        std::vector<double>& S_) -> std::pair<double,double>
      {
        const double r_  = std::max(U_(0), 1.0e-12);
        const double ru_ = U_(1), rv_ = U_(2), rE_ = U_(3), rnt_ = U_(4);
        const double uv_ = ru_/r_, vv_ = rv_/r_;
        const double Vs_ = uv_*uv_ + vv_*vv_;
        const double pr_ = std::max((gamma_gas-1.0)*(rE_-0.5*r_*Vs_), 1.0e-6*m_p_inf);
        const double Vm_ = std::sqrt(Vs_);
        const double hc_ = cell->diameter();

        Fx_[0]=ru_;          Fy_[0]=rv_;
        Fx_[1]=ru_*uv_+pr_;  Fy_[1]=ru_*vv_;
        Fx_[2]=rv_*uv_;      Fy_[2]=rv_*vv_+pr_;
        Fx_[3]=uv_*(rE_+pr_);Fy_[3]=vv_*(rE_+pr_);
        Fx_[4]=uv_*rnt_;     Fy_[4]=vv_*rnt_;

        const double dudx_=(gU_[1][0]-uv_*gU_[0][0])/r_;
        const double dudy_=(gU_[1][1]-uv_*gU_[0][1])/r_;
        const double dvdx_=(gU_[2][0]-vv_*gU_[0][0])/r_;
        const double dvdy_=(gU_[2][1]-vv_*gU_[0][1])/r_;
        const double div_=(dudx_+dvdy_);
        const double omr_=(dvdx_-dudy_);
        const double omg_=std::sqrt(omr_*omr_+1.0e-16); // smoothed |Ω|

        const double nt_  =std::max(rnt_/r_,0.0);
        const double nlm_ =m_mu_inf/r_;
        const double chi_ =nt_/std::max(nlm_,1.0e-20);
        const double c3_  =chi_*chi_*chi_;
        const double fv1_ =c3_/(c3_+c_v1*c_v1*c_v1);
        const double mut_ =r_*nt_*fv1_;
        const double mun_ =m_c_art_visc*r_*Vm_*hc_;
        const double mue_ =m_mu_inf+mut_+mun_;

        const double txx_=mue_*(2.0*dudx_-(2.0/3.0)*div_);
        const double tyy_=mue_*(2.0*dvdy_-(2.0/3.0)*div_);
        const double txy_=mue_*(dudy_+dvdx_);

        const double Ra_  =c_p_air*(gamma_gas-1.0)/gamma_gas;
        const double T_   =pr_/(r_*Ra_);
        const double dpdx_=(gamma_gas-1.0)*(gU_[3][0]-0.5*Vs_*gU_[0][0]-r_*(uv_*dudx_+vv_*dvdx_));
        const double dpdy_=(gamma_gas-1.0)*(gU_[3][1]-0.5*Vs_*gU_[0][1]-r_*(uv_*dudy_+vv_*dvdy_));
        const double dTdx_=(dpdx_-T_*Ra_*gU_[0][0])/(r_*Ra_);
        const double dTdy_=(dpdy_-T_*Ra_*gU_[0][1])/(r_*Ra_);
        const double kef_ =c_p_air*(m_mu_inf/m_Pr+mut_/m_Pr_t);

        Fx_[1]-=txx_;                              Fy_[1]-=txy_;
        Fx_[2]-=txy_;                              Fy_[2]-=tyy_;
        Fx_[3]-=(uv_*txx_+vv_*txy_+kef_*dTdx_);  Fy_[3]-=(uv_*txy_+vv_*tyy_+kef_*dTdy_);

        const double dntx_=(gU_[4][0]-nt_*gU_[0][0])/r_;
        const double dnty_=(gU_[4][1]-nt_*gU_[0][1])/r_;
        const double dfc_ =(nlm_+nt_)/sigma_sa;
        Fx_[4]-=dfc_*dntx_;  Fy_[4]-=dfc_*dnty_;

        const double dw_  =computeDistanceToWall(fe_values.quadrature_point(q));
        const double fv2_ =1.0-chi_/(1.0+chi_*fv1_);
        const double Stld_=omg_+nt_*fv2_/(kappa_sa*kappa_sa*dw_*dw_);
        const double Ss_  =std::max(Stld_,1.0e-20);
        const double prd_ =c_b1*Ss_*nt_;
        const double rar_ =nt_/(Ss_*kappa_sa*kappa_sa*dw_*dw_);
        const double rsa_ =std::min(rar_,10.0);
        const double gsa_ =rsa_+c_w2*(std::pow(rsa_,6.0)-rsa_);
        const double fw_  =gsa_*std::pow((1.0+std::pow(c_w3,6.0))/(std::pow(gsa_,6.0)+std::pow(c_w3,6.0)),1.0/6.0);
        const double dst_ =c_w1*fw_*(nt_*nt_)/(dw_*dw_);
        const double crs_ =(c_b2/sigma_sa)*(dntx_*dntx_+dnty_*dnty_);
        const double src4_=(prd_-dst_+crs_)*r_;

        for(int c_=0;c_<5;++c_) S_[c_]=0.0;
        S_[4]=src4_;

        const double tau_=(1.0/(2.0*std::max(Vm_,1.0e-12)/hc_+4.0*dfc_/(hc_*hc_)));
        const double RSA_=uv_*gU_[4][0]+vv_*gU_[4][1]-src4_;
        return {tau_, RSA_};
      };

      // ── Base evaluation ─────────────────────────────────────────
      std::vector<double> Fx0(5),Fy0(5),S0(5),Fxp(5),Fyp(5),Sp(5);
      auto [tau0,RSA0]=evalF(sol_values[q],sol_gradients[q],Fx0,Fy0,S0);
      const double uB_=sol_values[q](1)/std::max(sol_values[q](0),1.0e-12);
      const double vB_=sol_values[q](2)/std::max(sol_values[q](0),1.0e-12);

      // Helper: scatter (dFx,dFy,dS,dtau,dRSA)/delta into cell_matrix column k
      auto scatter=[&](unsigned int col_comp,
                        const std::vector<double>& dFx_,
                        const std::vector<double>& dFy_,
                        const std::vector<double>& dS_,
                        double dtau_, double dRSA_,
                        double col_weight_fn, // φ_j or ∇φ_j[d]
                        unsigned int j_dof)
      {
        for(unsigned int i=0;i<dofs_per_cell;++i){
          const unsigned int ci=m_fe.system_to_component_index(i).first;
          double val=(fe_values.shape_grad(i,q)[0]*dFx_[ci]+
                      fe_values.shape_grad(i,q)[1]*dFy_[ci])*col_weight_fn
                    +dS_[ci]*fe_values.shape_value(i,q)*col_weight_fn;
          if(ci==4){
            const double vdg=uB_*fe_values.shape_grad(i,q)[0]+vB_*fe_values.shape_grad(i,q)[1];
            val-=m_c_supg_sa*(dtau_*RSA0+tau0*dRSA_)*vdg*col_weight_fn;
          }
          cell_matrix(i,j_dof)+=val*JxW;
        }
      };

      // ── Pass 1: perturb U_k, ∇U fixed ──────────────────────────
      for(unsigned int k=0;k<5;++k){
        dealii::Vector<double> Up=sol_values[q];
        const double dk=m_fd_eps*std::max(std::abs(Up(k)),1.0);
        Up(k)+=dk;
        auto [taup,RSAp]=evalF(Up,sol_gradients[q],Fxp,Fyp,Sp);
        std::vector<double> dFx(5),dFy(5),dS(5);
        for(int c_=0;c_<5;++c_){
          dFx[c_]=(Fxp[c_]-Fx0[c_])/dk;
          dFy[c_]=(Fyp[c_]-Fy0[c_])/dk;
          dS[c_] =(Sp[c_] -S0[c_] )/dk;
        }
        const double dtau=(taup-tau0)/dk, dRSA=(RSAp-RSA0)/dk;
        for(unsigned int j=0;j<dofs_per_cell;++j){
          if(m_fe.system_to_component_index(j).first!=k) continue;
          scatter(k,dFx,dFy,dS,dtau,dRSA,fe_values.shape_value(j,q),j);
        }
      }

      // ── Pass 2: perturb ∇U_gc in direction gd, U fixed ─────────
      // Chain rule: ∂(∇U_gc)/∂U_j = ∇φ_j  when comp(j)==gc
      for(unsigned int gc=0;gc<5;++gc){
        for(unsigned int gd=0;gd<2;++gd){
          std::vector<dealii::Tensor<1,2>> gUp=sol_gradients[q];
          const double hg=m_fd_eps*std::max(std::abs(gUp[gc][gd]),1.0e-4);
          gUp[gc][gd]+=hg;
          auto [taup2,RSAp2]=evalF(sol_values[q],gUp,Fxp,Fyp,Sp);
          std::vector<double> dFxG(5),dFyG(5),dSG(5);
          for(int c_=0;c_<5;++c_){
            dFxG[c_]=(Fxp[c_]-Fx0[c_])/hg;
            dFyG[c_]=(Fyp[c_]-Fy0[c_])/hg;
            dSG[c_] =(Sp[c_] -S0[c_] )/hg;
          }
          const double dtauG=(taup2-tau0)/hg, dRSAG=(RSAp2-RSA0)/hg;
          for(unsigned int j=0;j<dofs_per_cell;++j){
            if(m_fe.system_to_component_index(j).first!=gc) continue;
            const double phi_jd=fe_values.shape_grad(j,q)[gd];
            if(std::abs(phi_jd)<1.0e-30) continue;
            scatter(gc,dFxG,dFyG,dSG,dtauG,dRSAG,phi_jd,j);
          }
        }
      }

      // ── Pseudo-time damping + viscous diagonal ──────────────────
      {
        const double rv2 =std::max(sol_values[q](0),1.0e-12);
        const double nk  =m_mu_inf/rv2;
        const double Vl  =std::sqrt(V2);
        const double al  =std::sqrt(std::max(gamma_gas*p/rho_s,1.0e-12));
        const double hl  =cell->diameter();
        const double dtps=m_cfl_pseudo*hl/(Vl+al+1.0e-12);
        for(unsigned int i=0;i<dofs_per_cell;++i){
          const unsigned int ci=m_fe.system_to_component_index(i).first;
          for(unsigned int j=0;j<dofs_per_cell;++j){
            if(m_fe.system_to_component_index(j).first!=ci) continue;
            double val=(rv2/dtps)*fe_values.shape_value(i,q)*fe_values.shape_value(j,q);
            if(ci==1||ci==2)
              val+=nk*(fe_values.shape_grad(i,q)*fe_values.shape_grad(j,q));
            else if(ci==4){
              const double ntv=std::max(sol_values[q](4)/rv2,0.0);
              val+=((nk+ntv)/sigma_sa)*(fe_values.shape_grad(i,q)*fe_values.shape_grad(j,q));
            }
            cell_matrix(i,j)+=val*JxW;
          }
        }
      }

      // ==========================================================
      // STRADA A (COMMENTED — Picard frozen-coefficient fallback)
      // ==========================================================
      // Activate by commenting out STRADA B above and uncommenting below.
      // Converges linearly but is more robust for badly-initialised fields.
      //
      // for(unsigned int i=0;i<dofs_per_cell;++i)
      //   const unsigned int ci=m_fe.system_to_component_index(i).first;
      //   for(unsigned int j=0;j<dofs_per_cell;++j)
      //     if(m_fe.system_to_component_index(j).first!=ci) continue;
      //     const double sp=std::sqrt(V2)+std::sqrt(std::max(gamma_gas*p/rho_s,1.0e-12));
      //     const double hl=cell->diameter();
      //     const double dtps=m_cfl_pseudo*hl/(sp+1.0e-12);
      //     const double vdg=u*fe_values.shape_grad(i,q)[0]+v*fe_values.shape_grad(i,q)[1];
      //     double val=fe_values.shape_value(j,q)*vdg
      //               +(rho_s/dtps)*fe_values.shape_value(i,q)*fe_values.shape_value(j,q);
      //     const double nk=m_mu_inf/rho_s;
      //     if(ci==1||ci==2) val+=nk*(fe_values.shape_grad(i,q)*fe_values.shape_grad(j,q));
      //     cell_matrix(i,j)+=val*JxW;
      //   // end j-loop
      // // end i-loop
      // ==========================================================

      }

    // ==============================================================
    // Boundary face Jacobian
    // ==============================================================
    for (unsigned int f = 0; f < cell->n_faces();
         ++f) {
      if (cell->face(f)->at_boundary()) {
        fe_face_values.reinit(cell, f);

        const dealii::types::boundary_id bid = cell->face(f)->boundary_id();

        fe_face_values.get_function_values(m_solution, face_sol_values);
        fe_face_values.get_function_gradients(m_solution,
                                              face_sol_gradients);

        if (bid == 1) {
          // ==========================================================
          // Wall Boundary Jacobian (Finite Difference)
          // ==========================================================
          auto computeWallFluxes = [&](const dealii::Vector<double>& U_f,
                                       const dealii::Tensor<1, 2>& n,
                                       std::vector<double>& F_n) {
            const double r = std::max(U_f(0), 1.0e-12);
            const double ru = U_f(1), rv = U_f(2), rE = U_f(3);
            const double u_vel = ru / r, v_vel = rv / r;
            const double Vsq = u_vel * u_vel + v_vel * v_vel;
            const double pr = std::max((gamma_gas - 1.0) * (rE - 0.5 * r * Vsq),
                                       1.0e-6 * m_p_inf);
            
            F_n[0] = 0.0;
            F_n[1] = pr * n[0];
            F_n[2] = pr * n[1];
            F_n[3] = 0.0;
            F_n[4] = 0.0;
          };

          for (unsigned int q = 0; q < n_face_q; ++q) {
            const dealii::Tensor<1, 2> n = fe_face_values.normal_vector(q);
            const double fJxW = fe_face_values.JxW(q);

            std::vector<double> Fn_base(5), Fn_pert(5);
            computeWallFluxes(face_sol_values[q], n, Fn_base);

            for (unsigned int k = 0; k < 5; ++k) {
              dealii::Vector<double> U_pert = face_sol_values[q];
              const double delta = m_fd_eps * std::max(std::abs(U_pert(k)), 1.0);
              U_pert(k) += delta;

              computeWallFluxes(U_pert, n, Fn_pert);

              std::vector<double> dFn_dU(5);
              for (int c = 0; c < 5; ++c) dFn_dU[c] = (Fn_pert[c] - Fn_base[c]) / delta;

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int ci = m_fe.system_to_component_index(i).first;
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int cj = m_fe.system_to_component_index(j).first;
                  if (cj == k) {
                    double val = 0.0;
                    if (ci == 1 || ci == 2) {
                      val += fe_face_values.shape_value(i, q) * dFn_dU[ci] * fe_face_values.shape_value(j, q);
                    }
                    if ((ci == 1 || ci == 2) && ci == cj) {
                      val += m_mu_inf * (fe_face_values.shape_grad(i, q) * fe_face_values.shape_grad(j, q));
                    }
                    if (ci == 4 && cj == 4) {
                      const double h_fsa = cell->face(f)->diameter();
                      const double penalty_sa = m_mu_inf / std::max(h_fsa, 1.0e-12);
                      val += penalty_sa * fe_face_values.shape_value(i, q) * fe_face_values.shape_value(j, q);
                    }
                    cell_matrix(i, j) += val * fJxW;
                  }
                }
              }
            }
          }
        } else if (bid == 2) {
          // ==========================================================
          // Far-Field Boundary Jacobian (Finite Difference Lax-Friedrichs)
          // ==========================================================
          auto computeLaxFriedrichsFluxes = [&](const dealii::Vector<double>& U_int,
                                                const dealii::Tensor<1, 2>& n,
                                                std::vector<double>& F_n) {
            const double r_in = std::max(U_int(0), 1.0e-12);
            const double u_in = U_int(1) / r_in, v_in = U_int(2) / r_in;
            const double Vsq_in = u_in * u_in + v_in * v_in;
            const double p_in = std::max((gamma_gas - 1.0) * (U_int(3) - 0.5 * r_in * Vsq_in),
                                        1.0e-6 * m_p_inf);
            const double H_in = (U_int(3) + p_in) / r_in;
            const double Vn_in = u_in * n[0] + v_in * n[1];
            const double a_in = std::sqrt(std::max(gamma_gas * p_in / r_in, 1.0e-12));
            const double lambda_in = std::abs(Vn_in) + a_in;

            double F_int[5] = {
              r_in * Vn_in,
              r_in * u_in * Vn_in + p_in * n[0],
              r_in * v_in * Vn_in + p_in * n[1],
              r_in * H_in * Vn_in,
              std::max(U_int(4), 0.0) * Vn_in
            };

            const double U_ext[5] = { m_rho_inf, m_rho_inf * m_u_inf, m_rho_inf * m_v_inf, m_rho_inf * m_E_inf, std::max(m_rho_inf * m_nu_tilde_inf, 0.0) };
            const double Vn_ext = m_u_inf * n[0] + m_v_inf * n[1];
            const double H_ext = (m_E_inf + m_p_inf / m_rho_inf);
            const double a_ext = std::sqrt(gamma_gas * m_p_inf / m_rho_inf);
            const double lambda_ext = std::abs(Vn_ext) + a_ext;

            double F_ext[5] = {
              U_ext[0] * Vn_ext,
              U_ext[1] * Vn_ext + m_p_inf * n[0],
              U_ext[2] * Vn_ext + m_p_inf * n[1],
              U_ext[0] * H_ext * Vn_ext,
              U_ext[4] * Vn_ext
            };

            const double lambda = std::max(lambda_in, lambda_ext);
            for (int c = 0; c < 5; ++c) {
              F_n[c] = 0.5 * (F_int[c] + F_ext[c]) - 0.5 * lambda * (U_ext[c] - U_int(c));
            }
          };

          for (unsigned int q = 0; q < n_face_q; ++q) {
            const dealii::Tensor<1, 2> n = fe_face_values.normal_vector(q);
            const double fJxW = fe_face_values.JxW(q);

            std::vector<double> Fn_base(5), Fn_pert(5);
            computeLaxFriedrichsFluxes(face_sol_values[q], n, Fn_base);

            for (unsigned int k = 0; k < 5; ++k) {
              dealii::Vector<double> U_pert = face_sol_values[q];
              const double delta = m_fd_eps * std::max(std::abs(U_pert(k)), 1.0);
              U_pert(k) += delta;

              computeLaxFriedrichsFluxes(U_pert, n, Fn_pert);

              std::vector<double> dFn_dU(5);
              for (int c = 0; c < 5; ++c) dFn_dU[c] = (Fn_pert[c] - Fn_base[c]) / delta;

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int ci = m_fe.system_to_component_index(i).first;
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int cj = m_fe.system_to_component_index(j).first;
                  if (cj == k) {
                    cell_matrix(i, j) += fe_face_values.shape_value(i, q) * dFn_dU[ci] * fe_face_values.shape_value(j, q) * fJxW;
                  }
                }
              }
            }
          }
        }
      }
    }

    // Scatter local → global
    cell->get_dof_indices(local_dof_indices);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      for (unsigned int j = 0; j < dofs_per_cell; ++j)
        m_system_matrix.add(local_dof_indices[i], local_dof_indices[j],
                            cell_matrix(i, j));
  }

  LIFEX_LOG << "[LifeX] Linearized assembly complete ("
            << m_system_matrix.n_nonzero_elements()
            << " non-zero entries)." << std::endl;
}

// -----------------------------------------------------------------
// Newton solver
// -----------------------------------------------------------------

void CFD_LifeX::solve() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] System not assembled. Call assemble() first.");
  }

  LIFEX_LOG << "[LifeX] Starting Newton iteration (max "
            << m_max_newton_iterations << " iterations, tol "
            << m_newton_tolerance << ")..." << std::endl;

  // Read optional parameters
  const std::string max_iter_str = getParameter("newton_max_iter");
  if (!max_iter_str.empty())
    m_max_newton_iterations =
        static_cast<unsigned int>(std::stoi(max_iter_str));

  const std::string tol_str = getParameter("newton_tol");
  if (!tol_str.empty())
    m_newton_tolerance = std::stod(tol_str);

  // Initial residual norm (already assembled)
  double residual_norm = m_system_rhs.l2_norm();
  const double initial_residual_norm = residual_norm;

  LIFEX_LOG << "[LifeX] Initial residual L2 norm: " << residual_norm
            << std::endl;

  // CFL=5 → Δτ≈3.8e-4s → ρ/Δτ≈1950, balanced against convective flux scales.
  // Adaptive logic grows it when residual falls, shrinks when it rises.
  m_cfl_pseudo = 5.0;

  dealii::SparseDirectUMFPACK direct_solver;

  for (unsigned int iteration = 0; iteration < m_max_newton_iterations;
       ++iteration) {
    // Adaptive CFL: grow when |R| falling, shrink when rising, hold otherwise.
    {
      const double rr = residual_norm / std::max(initial_residual_norm, 1.0e-30);
      if      (rr < 0.5) m_cfl_pseudo = std::min(m_cfl_pseudo * 1.5, 100.0);
      else if (rr > 1.0) m_cfl_pseudo = std::max(m_cfl_pseudo * 0.7,   1.0);
    }

    // 1. Assemble Jacobian  J = ∂R/∂U  (includes pseudo-time damping)
    assembleLinearized();

    // 2. Solve  J · δU = -R
    m_newton_update = m_system_rhs;
    m_newton_update *= -1.0;

    direct_solver.initialize(m_system_matrix);
    direct_solver.solve(m_newton_update);

    // Guard: check for NaN in Newton update
    {
      bool has_nan = false;
      for (unsigned int i = 0; i < m_newton_update.size(); ++i) {
        if (!std::isfinite(m_newton_update(i))) { has_nan = true; break; }
      }
      if (has_nan) {
        std::cerr << "[LifeX] WARNING: NaN detected in Newton update at iteration "
                  << (iteration + 1) << ". Skipping update." << std::endl;
        assembleResidual();
        continue;
      }
    }

    // 3. Backtracking line search
    const double update_norm = m_newton_update.l2_norm();
    const double solution_norm = m_solution.l2_norm();
    const double prev_residual_norm = residual_norm;

    // Fixed initial step — backtracking will halve it until strict descent found.
    double omega = 0.1;

    // Save current solution for backtracking
    dealii::Vector<double> solution_backup = m_solution;

    bool accepted = false;
    for (int bt = 0; bt < 12; ++bt) {
      m_solution = solution_backup;
      m_solution.add(omega, m_newton_update);

      // Clamp solution to physical realizability
      {
        std::vector<dealii::types::global_dof_index> local_dof_indices(
            m_fe.dofs_per_cell);
        const double rho_min = 1.0e-3 * m_rho_inf;
        const double p_min   = 1.0e-3 * m_p_inf;
        for (const auto &cell : m_dof_handler.active_cell_iterators()) {
          cell->get_dof_indices(local_dof_indices);
          for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
            const unsigned int comp = m_fe.system_to_component_index(i).first;
            const auto idx = local_dof_indices[i];
            if (comp == 0 && m_solution(idx) < rho_min)
              m_solution(idx) = rho_min;
            else if (comp == 4 && m_solution(idx) < 0.0)
              m_solution(idx) = 0.0;
          }
          for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
            const unsigned int comp = m_fe.system_to_component_index(i).first;
            if (comp == 3) {
              const unsigned int vert = m_fe.system_to_component_index(i).second;
              double rho_v_node = rho_min, ru_node = 0.0, rv_node = 0.0;
              for (unsigned int j = 0; j < m_fe.dofs_per_cell; ++j) {
                if (m_fe.system_to_component_index(j).second == vert) {
                  const unsigned int cj = m_fe.system_to_component_index(j).first;
                  if (cj == 0) rho_v_node = m_solution(local_dof_indices[j]);
                  else if (cj == 1) ru_node = m_solution(local_dof_indices[j]);
                  else if (cj == 2) rv_node = m_solution(local_dof_indices[j]);
                }
              }
              const double ke = 0.5 * (ru_node * ru_node + rv_node * rv_node) / std::max(rho_v_node, rho_min);
              const double rhoE_min = ke + p_min / (gamma_gas - 1.0);
              const auto idx = local_dof_indices[i];
              if (m_solution(idx) < rhoE_min)
                m_solution(idx) = rhoE_min;
            }
          }
        }
      }

      // Evaluate new residual
      assembleResidual();
      residual_norm = m_system_rhs.l2_norm();

      // Strict descent: accept only if residual actually decreased.
      // After 12 attempts, accept best found and let CFL adaptive logic adjust.
      if (residual_norm < prev_residual_norm || bt == 11) {
        accepted = true;
        break;
      }
      // Residual increased: halve omega and retry
      omega *= 0.5;
    }

    if (!accepted) {
      // All backtracking attempts failed — restore and shrink CFL further.
      residual_norm = prev_residual_norm;
      m_solution = solution_backup;
      assembleResidual();
      m_cfl_pseudo = std::max(m_cfl_pseudo * 0.5, 0.5);
    }

    const double relative_residual =
        residual_norm / std::max(initial_residual_norm, 1.0e-30);

    LIFEX_LOG << "[LifeX] Newton iteration " << (iteration + 1)
              << ": |R| = " << residual_norm
              << ", |R|/|R0| = " << relative_residual
              << ", |δU| = " << update_norm << ", ω = " << omega
              << std::endl;

    // 5. Check convergence
    if (relative_residual < m_newton_tolerance) {
      LIFEX_LOG << "[LifeX] Newton converged after " << (iteration + 1)
                << " iterations." << std::endl;
      m_solved = true;
      m_assembled = true; // residual is fresh
      return;
    }

    // Keep m_assembled = true for the next assembleLinearized() call
    m_assembled = true;
  }

  // Did not converge but still mark as solved with warning
  std::cerr << "[LifeX] WARNING: Newton did NOT converge after "
            << m_max_newton_iterations << " iterations. |R| = " << residual_norm
            << std::endl;
  m_solved = true;
  LIFEX_LOG << "[LifeX] Solver finished (non-converged)." << std::endl;
}

// -----------------------------------------------------------------
// VTK output using deal.II DataOut
// -----------------------------------------------------------------

void CFD_LifeX::output(const std::string &outputDir) {
  if (!m_solved) {
    throw std::runtime_error(
        "[LifeX] No solution available. Call solve() first.");
  }

  LIFEX_LOG << "[LifeX] Writing results to " << outputDir << std::endl;

  if (!std::filesystem::exists(outputDir)) {
    std::filesystem::create_directories(outputDir);
  }

  // Attach solution to DataOut with meaningful component names
  dealii::DataOut<2> data_out;
  data_out.attach_dof_handler(m_dof_handler);

  // Split the 5-component solution into named scalar fields
  std::vector<std::string> solution_names = {"rho", "rho_u", "rho_v", "rho_E",
                                             "rho_nu_tilde"};
  std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
      interpretation(
          5,
          dealii::DataComponentInterpretation::component_is_scalar);

  data_out.add_data_vector(m_solution, solution_names, dealii::DataOut<2>::type_dof_data,
                           interpretation);

  // Also output derived fields: pressure, Mach, velocity magnitude
  // Compute them as separate vectors
  dealii::Vector<double> pressure(m_triangulation.n_active_cells());
  dealii::Vector<double> mach_number(m_triangulation.n_active_cells());
  dealii::Vector<double> velocity_mag(m_triangulation.n_active_cells());

  dealii::QGauss<2> q_midpoint(1); // single point per cell (centroid)
  dealii::FEValues<2> fe_values(m_fe, q_midpoint, dealii::update_values);

  std::vector<dealii::Vector<double>> cell_sol(1,
                                               dealii::Vector<double>(5));

  unsigned int cell_idx = 0;
  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    fe_values.get_function_values(m_solution, cell_sol);

    const double rho = std::max(cell_sol[0](0), 1.0e-12);
    const double u = cell_sol[0](1) / rho;
    const double v = cell_sol[0](2) / rho;
    const double rho_E = cell_sol[0](3);

    const double p =
        (gamma_gas - 1.0) * (rho_E - 0.5 * rho * (u * u + v * v));
    const double V = std::sqrt(u * u + v * v);
    const double a = std::sqrt(gamma_gas * std::max(p, 1.0e-12) / rho);

    pressure(cell_idx) = p;
    velocity_mag(cell_idx) = V;
    mach_number(cell_idx) = V / std::max(a, 1.0e-12);

    ++cell_idx;
  }

  data_out.add_data_vector(pressure, "pressure");
  data_out.add_data_vector(mach_number, "Mach");
  data_out.add_data_vector(velocity_mag, "velocity_magnitude");

  data_out.build_patches();

  // Write VTK
  const std::string vtk_path = outputDir + "/solution.vtk";
  std::ofstream vtk_output(vtk_path);
  data_out.write_vtk(vtk_output);
  LIFEX_LOG << "[LifeX] VTK output written to " << vtk_path << std::endl;

  // Also write VTU (ParaView native format)
  const std::string vtu_path = outputDir + "/solution.vtu";
  std::ofstream vtu_output(vtu_path);
  data_out.write_vtu(vtu_output);
  LIFEX_LOG << "[LifeX] VTU output written to " << vtu_path << std::endl;

  LIFEX_LOG << "[LifeX] Output complete." << std::endl;
}

// -----------------------------------------------------------------
// Post-processing: Lift coefficient
// -----------------------------------------------------------------

double CFD_LifeX::computeLiftCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  LIFEX_LOG << "[LifeX] Computing lift coefficient..." << std::endl;

  // Integrate pressure and viscous forces on the airfoil boundary (id=0)
  // C_L = F_L / (½ ρ_∞ V_∞² c)
  // F_L = ∫_airfoil (-p·n_y + τ_xy·n_x + τ_yy·n_y) ds   (rotated by α)

  const double alpha_rad = m_alpha_deg * M_PI / 180.0;
  const double q_inf = 0.5 * m_rho_inf * m_V_inf * m_V_inf;

  dealii::QGauss<1> face_quadrature(m_fe.degree + 1);
  dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature,
      dealii::update_values | dealii::update_gradients |
          dealii::update_normal_vectors | dealii::update_JxW_values);

  const unsigned int n_face_q = face_quadrature.size();
  std::vector<dealii::Vector<double>> face_sol(n_face_q,
                                               dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> face_grads(
      n_face_q, std::vector<dealii::Tensor<1, 2>>(5));

  double force_x = 0.0, force_y = 0.0;

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    for (unsigned int f = 0; f < cell->n_faces();
         ++f) {
      if (cell->face(f)->at_boundary() &&
          cell->face(f)->boundary_id() == 1) {
        fe_face_values.reinit(cell, f);
        fe_face_values.get_function_values(m_solution, face_sol);
        fe_face_values.get_function_gradients(m_solution, face_grads);

        for (unsigned int q = 0; q < n_face_q; ++q) {
          const double rho_w = std::max(face_sol[q](0), 1.0e-12);
          const double u_w = face_sol[q](1) / rho_w;
          const double v_w = face_sol[q](2) / rho_w;
          const double rho_E_w = face_sol[q](3);

          const double p_w = (gamma_gas - 1.0) *
                             (rho_E_w - 0.5 * rho_w * (u_w * u_w + v_w * v_w));

          // Velocity gradients at wall
          const dealii::Tensor<1, 2> &g_rho = face_grads[q][0];
          const dealii::Tensor<1, 2> &g_rho_u = face_grads[q][1];
          const dealii::Tensor<1, 2> &g_rho_v = face_grads[q][2];

          const double du_dx = (g_rho_u[0] - u_w * g_rho[0]) / rho_w;
          const double du_dy = (g_rho_u[1] - u_w * g_rho[1]) / rho_w;
          const double dv_dx = (g_rho_v[0] - v_w * g_rho[0]) / rho_w;
          const double dv_dy = (g_rho_v[1] - v_w * g_rho[1]) / rho_w;
          const double div_u = du_dx + dv_dy;

          // Wall viscous stress (laminar only at wall, ν̃=0)
          const double tau_xx =
              m_mu_inf * (2.0 * du_dx - (2.0 / 3.0) * div_u);
          const double tau_yy =
              m_mu_inf * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
          const double tau_xy = m_mu_inf * (du_dy + dv_dx);

          const dealii::Tensor<1, 2> n =
              fe_face_values.normal_vector(q);
          const double JxW = fe_face_values.JxW(q);

          // Surface traction:  t = (-p I + τ) · n   (outward normal)
          // Note: normal points INTO the fluid (outward from airfoil)
          // Force on airfoil = -∫ t ds  (reaction)
          const double tx =
              (-p_w * n[0] + tau_xx * n[0] + tau_xy * n[1]);
          const double ty =
              (-p_w * n[1] + tau_xy * n[0] + tau_yy * n[1]);

          // Force on the airfoil = -traction (Newton's 3rd law)
          force_x -= tx * JxW;
          force_y -= ty * JxW;
        }
      }
    }
  }

  // Rotate to wind axes:
  //   Lift = -F_x sin(α) + F_y cos(α)
  //   Drag =  F_x cos(α) + F_y sin(α)
  const double lift =
      -force_x * std::sin(alpha_rad) + force_y * std::cos(alpha_rad);

  const double C_L = lift / (q_inf * m_c_ref);

  LIFEX_LOG << "[LifeX] Force: Fx = " << force_x << " N/m, Fy = " << force_y
            << " N/m" << std::endl;
  LIFEX_LOG << "[LifeX] Lift = " << lift << " N/m → C_L = " << C_L
            << std::endl;

  return C_L;
}

// -----------------------------------------------------------------
// Post-processing: Drag coefficient
// -----------------------------------------------------------------

double CFD_LifeX::computeDragCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  LIFEX_LOG << "[LifeX] Computing drag coefficient..." << std::endl;

  const double alpha_rad = m_alpha_deg * M_PI / 180.0;
  const double q_inf = 0.5 * m_rho_inf * m_V_inf * m_V_inf;

  dealii::QGauss<1> face_quadrature(m_fe.degree + 1);
  dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature,
      dealii::update_values | dealii::update_gradients |
          dealii::update_normal_vectors | dealii::update_JxW_values);

  const unsigned int n_face_q = face_quadrature.size();
  std::vector<dealii::Vector<double>> face_sol(n_face_q,
                                               dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> face_grads(
      n_face_q, std::vector<dealii::Tensor<1, 2>>(5));

  double force_x = 0.0, force_y = 0.0;

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    for (unsigned int f = 0; f < cell->n_faces();
         ++f) {
      if (cell->face(f)->at_boundary() &&
          cell->face(f)->boundary_id() == 1) {
        fe_face_values.reinit(cell, f);
        fe_face_values.get_function_values(m_solution, face_sol);
        fe_face_values.get_function_gradients(m_solution, face_grads);

        for (unsigned int q = 0; q < n_face_q; ++q) {
          const double rho_w = std::max(face_sol[q](0), 1.0e-12);
          const double u_w = face_sol[q](1) / rho_w;
          const double v_w = face_sol[q](2) / rho_w;
          const double rho_E_w = face_sol[q](3);

          const double p_w = (gamma_gas - 1.0) *
                             (rho_E_w - 0.5 * rho_w * (u_w * u_w + v_w * v_w));

          const dealii::Tensor<1, 2> &g_rho = face_grads[q][0];
          const dealii::Tensor<1, 2> &g_rho_u = face_grads[q][1];
          const dealii::Tensor<1, 2> &g_rho_v = face_grads[q][2];

          const double du_dx = (g_rho_u[0] - u_w * g_rho[0]) / rho_w;
          const double du_dy = (g_rho_u[1] - u_w * g_rho[1]) / rho_w;
          const double dv_dx = (g_rho_v[0] - v_w * g_rho[0]) / rho_w;
          const double dv_dy = (g_rho_v[1] - v_w * g_rho[1]) / rho_w;
          const double div_u = du_dx + dv_dy;

          const double tau_xx =
              m_mu_inf * (2.0 * du_dx - (2.0 / 3.0) * div_u);
          const double tau_yy =
              m_mu_inf * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
          const double tau_xy = m_mu_inf * (du_dy + dv_dx);

          const dealii::Tensor<1, 2> n =
              fe_face_values.normal_vector(q);
          const double JxW = fe_face_values.JxW(q);

          const double tx =
              (-p_w * n[0] + tau_xx * n[0] + tau_xy * n[1]);
          const double ty =
              (-p_w * n[1] + tau_xy * n[0] + tau_yy * n[1]);

          force_x -= tx * JxW;
          force_y -= ty * JxW;
        }
      }
    }
  }

  // Drag = F_x cos(α) + F_y sin(α)
  const double drag =
      force_x * std::cos(alpha_rad) + force_y * std::sin(alpha_rad);

  const double C_D = drag / (q_inf * m_c_ref);

  LIFEX_LOG << "[LifeX] Force: Fx = " << force_x << " N/m, Fy = " << force_y
            << " N/m" << std::endl;
  LIFEX_LOG << "[LifeX] Drag = " << drag << " N/m → C_D = " << C_D
            << std::endl;

  return C_D;
}