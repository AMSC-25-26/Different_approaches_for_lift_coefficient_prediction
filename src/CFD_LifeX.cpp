// ===================================================================
// MODIFICHE UNSTEADY – variabili membro da aggiungere a CFD_LifeX.hpp
// ===================================================================
//
//  // --- Time-stepping (unsteady ramp approach) ---
//  double m_dt          = 0.01;   // physical time step [s]
//  double m_t_ramp      = 10.0;   // ramp duration [s]
//  double m_t_end       = 10.0;   // total simulation time [s] (>= m_t_ramp)
//  double m_ramp_factor = 1.0;    // current ramp scale factor ∈ [0,1]
//  bool   m_unsteady_mode = false; // unused flag (kept for compatibility)
//  dealii::Vector<double> m_solution_old; // U^n  (previous time step)
//
//  NOTE: m_cfl_pseudo can be removed from .hpp if it was only used in
//        the old pseudo-time Newton loop (now replaced by physical Δt).
// ===================================================================

#include "CFD_LifeX.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

// =================================================================
// MODIFICATIONS FOR UNSTEADY RAMP APPROACH
// =================================================================
// The following members must be added to CFD_LifeX.hpp:
//
// --- In the private section ---
//
//   // Unsteady time-stepping
//   dealii::Vector<double>  m_solution_old;   // u^n  (previous time step)
//   bool                    m_unsteady_mode;  // true = adds M/Δt terms
//   double                  m_dt;             // time step [s]
//   double                  m_t_ramp;         // ramp duration [s]
//   double                  m_t_end;          // total simulation time [s]
//   double                  m_ramp_factor;    // current ramp value ∈ [0,1]
//
// --- In the public section ---
//
//   void solveUnsteady(const std::string &outputDir);
//
// --- Setters (optional but recommended) ---
//
//   void setTimeStep   (double dt)     { m_dt     = dt;     }
//   void setRampTime   (double t_ramp) { m_t_ramp = t_ramp; }
//   void setEndTime    (double t_end)  { m_t_end  = t_end;  }
//
// =================================================================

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
      m_dof_handler(m_triangulation),
      // --- Unsteady / ramp defaults ---
      m_unsteady_mode(false),
      m_dt(0.001),       // 1 ms time step
      m_t_ramp(40.0),    // 40-second smooth ramp
      m_t_end(40.0),     // simulate until ramp completes (extend if needed)
      m_ramp_factor(1.0) // 1.0 = full freestream (steady default)
{}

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
    std::cout << "[LifeX] Loading mesh from: " << filepath << std::endl;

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

    std::cout << "[LifeX] Mesh loaded: " << m_triangulation.n_active_cells()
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

    std::cout << "[LifeX] Linear algebra allocated: "
              << m_sparsity_pattern.n_nonzero_elements()
              << " non-zero entries in system matrix." << std::endl;

    // ------------------------------------------------------------------
    // Step 2c: Initialize solution to freestream (uniform) state
    // ------------------------------------------------------------------
    initializeSolutionToFreestream();

    // Keep the previous-time solution consistent before the first residual
    // assembly; otherwise FEValues sees a 0-sized vector and aborts.
    m_solution_old.reinit(m_dof_handler.n_dofs());
    m_solution_old = m_solution;

    m_mesh_loaded = true;
  }

  // ------------------------------------------------------------------
  // Step 3: Assemble the FEM residual
  // ------------------------------------------------------------------
  assembleResidual();

  m_assembled = true;
  std::cout << "[LifeX] Assembly complete." << std::endl;
}

// -----------------------------------------------------------------
// Initialize solution to uniform freestream
// -----------------------------------------------------------------

void CFD_LifeX::initializeSolutionToFreestream() {
  std::cout << "[LifeX] Initializing solution to zero-velocity state "
               "(ramp start)..." << std::endl;

  // Initialize at rest: zero velocity, freestream thermodynamic pressure/density.
  // The ramp in solve() will smoothly bring the far-field BC from 0 to V_inf.
  // rhoE_0 = p_inf / (gamma-1)  (pure thermal energy, no kinetic term)
  const double rhoE_zero = m_p_inf / (gamma_gas - 1.0);
  const double U_inf[5] = {
      m_rho_inf,               // ρ     (freestream density)
      0.0,                     // ρu    (zero x-momentum)
      0.0,                     // ρv    (zero y-momentum)
      rhoE_zero,               // ρE    (thermal energy only)
      m_rho_inf * m_nu_tilde_inf  // ρν̃ (SA variable at freestream level)
  };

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

  std::cout << "[LifeX] Solution initialized: L2 norm = "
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

  // Old solution values at quadrature points (for the mass term)
  std::vector<dealii::Vector<double>> old_solution_values(
      n_q_points, dealii::Vector<double>(5));

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    cell_rhs = 0;

    // Extract current solution at quadrature points
    fe_values.get_function_values(m_solution, present_solution_values);
    fe_values.get_function_gradients(m_solution, present_solution_gradients);

    // Extract old solution at quadrature points (for implicit Euler mass term)
    fe_values.get_function_values(m_solution_old, old_solution_values);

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

      const double JxW = fe_values.JxW(q);

      // ------------------------------------------------------------------
      // Implicit Euler mass term:  ∫ φ_i · (U^{n+1} - U^n) / Δt  dΩ
      // This contributes +φ_i · (U_current - U_old) / dt to the residual.
      // ------------------------------------------------------------------
      if (m_dt > 0.0) {
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int c = m_fe.system_to_component_index(i).first;
          const double delta_U = present_solution_values[q](c)
                                 - old_solution_values[q](c);
          cell_rhs(i) += fe_values.shape_value(i, q) * delta_U / m_dt * JxW;
        }
      }

      // Convective (Euler) flux in x-direction:  F_x
      const double flux_x[4] = {rho_u, rho_u * u + p, rho_v * u,
                                u * (rho_E + p)};

      // Convective (Euler) flux in y-direction:  F_y
      const double flux_y[4] = {rho_v, rho_u * v, rho_v * v + p,
                                v * (rho_E + p)};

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

      // Vorticity magnitude  |Ω| = |∂v/∂x − ∂u/∂y|
      const double omega_mag = std::abs(dv_dx - du_dy);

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
              } else if (c == 4) // SA: ν̃ = 0 on wall (penalty)
              {
                constexpr double penalty = 1.0e6;
                const double nu_tilde_w =
                    face_solution_values[q](4) / rho_safe_w;
                cell_rhs(i) -= penalty * fe_face_values.shape_value(i, q) *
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

            // External (freestream) state – velocity scaled by ramp factor.
            // Thermodynamic state (rho, p, E_thermal) is held constant;
            // only the kinetic part of E is ramped with the velocity.
            const double u_ext = m_ramp_factor * m_u_inf;
            const double v_ext = m_ramp_factor * m_v_inf;
            const double E_ext = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf)
                                 + 0.5 * (u_ext * u_ext + v_ext * v_ext);
            const double U_ext[4] = {m_rho_inf, m_rho_inf * u_ext,
                                     m_rho_inf * v_ext,
                                     m_rho_inf * E_ext};
            const double p_ext = m_p_inf;
            const double Vn_ext = u_ext * nx + v_ext * ny;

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

            // SA far-field flux (ν̃_ext also ramped with velocity)
            const double nt_ext = std::max(m_ramp_factor * m_nu_tilde_inf, 0.0);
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

  std::cout << "[LifeX] Freestream state (ISA 5000 m):" << std::endl
            << "        alpha = " << m_alpha_deg << " deg" << std::endl
            << "        rho   = " << m_rho_inf << " kg/m^3" << std::endl
            << "        p     = " << m_p_inf << " Pa" << std::endl
            << "        V_inf = " << m_V_inf << " m/s  (Mach " << mach << ")"
            << std::endl
            << "        u_inf = " << m_u_inf << " m/s" << std::endl
            << "        v_inf = " << m_v_inf << " m/s" << std::endl
            << "        E_inf = " << m_E_inf << " J/kg" << std::endl;

  // Calculate and display the actual Reynolds number
  const double reynolds_num = (m_rho_inf * m_V_inf * m_c_ref) / m_mu_inf;
  std::cout << "        Re    = " << reynolds_num << std::endl;

  // SA freestream:
  // For artificially low Reynolds numbers, the flow is purely laminar and the S-A diffusion
  // terms become infinitely stiff on the numerical Jacobian. We disable S-A (ν̃_∞ = 0).
  const double nu_inf = m_mu_inf / m_rho_inf;
  if (reynolds_num < 50000.0) {
      m_nu_tilde_inf = 0.0;
  } else {
      m_nu_tilde_inf = 3.0 * nu_inf; // S-A standard incoming turbulence
  }

  // Reference chord (trailing edge x ≈ 1.0, LE x ≈ 0.0)
  m_c_ref = 1.0;

  std::cout << "        ν̃_inf = " << m_nu_tilde_inf << " m²/s" << std::endl;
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
  std::cout << "[LifeX] Cached " << m_wall_points.size() << " wall points for SA distance." << std::endl;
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

  std::cout << "[LifeX] Assembling linearized system (Newton)..." << std::endl;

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

  // Component-aware FD perturbation for a more stable numerical Jacobian.
  const double fd_component_scale[5] = {1.0, 0.35, 0.35, 0.2, 0.1};
  const double fd_component_floor[5] = {
      std::max(m_rho_inf, 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_u_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_v_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_E_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_nu_tilde_inf), 1.0e-6), 1.0e-12)};
  auto fd_delta_for_component = [&](const unsigned int k,
                                    const double value) {
    const double magnitude = std::max(std::abs(value), fd_component_floor[k]);
    const double delta = m_fd_eps * fd_component_scale[k] * magnitude;
    return std::max(delta, 1.0e-12);
  };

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
      // ==========================================================
      // Finite Difference Block Jacobian
      // ==========================================================
      // Instead of hard-coding the analytical frozen Jacobian, we
      // compute the strong point-wise fluxes and source, perturb each
      // conservative variable by m_fd_eps, and compute ΔFlux / ΔU.

      // Lambda to compute (Flux_x, Flux_y, Source) given a state U and its gradients
      auto computeLocalFluxes = [&](const dealii::Vector<double>& U,
                                    const std::vector<dealii::Tensor<1, 2>>& grad_U,
                                    std::vector<double>& Fx,
                                    std::vector<double>& Fy,
                                    std::vector<double>& S) {
        
        const double r  = std::max(U(0), 1.0e-12);
        const double ru = U(1);
        const double rv = U(2);
        const double rE = U(3);
        const double rnt= U(4);

        const double u_vel = ru / r;
        const double v_vel = rv / r;
        const double Vsq = u_vel * u_vel + v_vel * v_vel;
        const double pr = std::max((gamma_gas - 1.0) * (rE - 0.5 * r * Vsq),
                                   1.0e-6 * m_p_inf);

        // Euler Fluxes
        Fx[0] = ru;                      Fy[0] = rv;
        Fx[1] = ru * u_vel + pr;         Fy[1] = ru * v_vel;
        Fx[2] = rv * u_vel;              Fy[2] = rv * v_vel + pr;
        Fx[3] = u_vel * (rE + pr);       Fy[3] = v_vel * (rE + pr);
        Fx[4] = u_vel * rnt;             Fy[4] = v_vel * rnt;

        // Viscous components
        const double dudx = (grad_U[1][0] - u_vel * grad_U[0][0]) / r;
        const double dudy = (grad_U[1][1] - u_vel * grad_U[0][1]) / r;
        const double dvdx = (grad_U[2][0] - v_vel * grad_U[0][0]) / r;
        const double dvdy = (grad_U[2][1] - v_vel * grad_U[0][1]) / r;
        const double divu = dudx + dvdy;
        const double omegamag = std::abs(dvdx - dudy);

        const double nt = std::max(rnt / r, 0.0);
        const double nu_lam = m_mu_inf / r;
        const double chi = nt / std::max(nu_lam, 1.0e-20);
        const double chi3 = chi * chi * chi;
        const double f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
        const double mu_turb = r * nt * f_v1;

        const double h_cell = cell->diameter();
        const double Vmag = std::sqrt(Vsq);
        const double mu_num = m_c_art_visc * r * Vmag * h_cell;
        const double mueff = m_mu_inf + mu_turb + mu_num;

        const double txx = mueff * (2.0 * dudx - (2.0 / 3.0) * divu);
        const double tyy = mueff * (2.0 * dvdy - (2.0 / 3.0) * divu);
        const double txy = mueff * (dudy + dvdx);

        const double R_air = c_p_air * (gamma_gas - 1.0) / gamma_gas;
        const double temp = pr / (r * R_air);
        const double dpdx = (gamma_gas - 1.0) * (grad_U[3][0] - 0.5 * Vsq * grad_U[0][0] - r * (u_vel * dudx + v_vel * dvdx));
        const double dpdy = (gamma_gas - 1.0) * (grad_U[3][1] - 0.5 * Vsq * grad_U[0][1] - r * (u_vel * dudy + v_vel * dvdy));
        const double dTdx = (dpdx - temp * R_air * grad_U[0][0]) / (r * R_air);
        const double dTdy = (dpdy - temp * R_air * grad_U[0][1]) / (r * R_air);
        const double keff = c_p_air * (m_mu_inf / m_Pr + mu_turb / m_Pr_t);

        Fx[1] -= txx;                            Fy[1] -= txy;
        Fx[2] -= txy;                            Fy[2] -= tyy;
        Fx[3] -= (u_vel * txx + v_vel * txy + keff * dTdx); Fy[3] -= (u_vel * txy + v_vel * tyy + keff * dTdy);

        // SA Equation (Component 4)
        const double dntdx = (grad_U[4][0] - nt * grad_U[0][0]) / r;
        const double dntdy = (grad_U[4][1] - nt * grad_U[0][1]) / r;
        const double diffcoeff = (nu_lam + nt) / sigma_sa;
        Fx[4] -= diffcoeff * dntdx;
        Fy[4] -= diffcoeff * dntdy;

        const double d_wall = computeDistanceToWall(fe_values.quadrature_point(q));
        const double f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
        const double Stilde = omegamag + nt * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
        const double Stilde_safe = std::max(Stilde, 1.0e-20);

        const double prod = c_b1 * Stilde_safe * nt;
        const double r_arg = nt / (Stilde_safe * kappa_sa * kappa_sa * d_wall * d_wall);
        const double r_sa = std::min(r_arg, 10.0);
        const double g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
        const double f_w = g_sa * std::pow((1.0 + std::pow(c_w3, 6.0)) / (std::pow(g_sa, 6.0) + std::pow(c_w3, 6.0)), 1.0/6.0);
        const double dest = c_w1 * f_w * (nt * nt) / (d_wall * d_wall);
        const double cross = (c_b2 / sigma_sa) * (dntdx * dntdx + dntdy * dntdy);
        
        const double source_sa = (prod - dest + cross) * r;

        // Clear sources
        for (int c = 0; c < 5; ++c) S[c] = 0.0;
        S[4] = source_sa;
        
        // Return scaling factors used for SUPG externally
        const double tau_sa = 1.0 / (2.0 * std::max(Vmag, 1.0e-12) / h_cell +
                       4.0 * diffcoeff / (h_cell * h_cell));
        const double r_sa_residual =
          u_vel * grad_U[4][0] + v_vel * grad_U[4][1] - source_sa;
        return std::make_pair(tau_sa, r_sa_residual);
      };

      // Storage for base and perturbed states
      std::vector<double> Fx_base(5), Fy_base(5), S_base(5);
      std::vector<double> Fx_pert(5), Fy_pert(5), S_pert(5);
      
      double tau_base, R_SA_base;
      auto base_res = computeLocalFluxes(sol_values[q], sol_gradients[q], Fx_base, Fy_base, S_base);
      tau_base = base_res.first;
      R_SA_base = base_res.second;

      // Compute directional derivatives wrt the 5 conservative variables using FD
      const double u_base = sol_values[q](1) / std::max(sol_values[q](0), 1.0e-12);
      const double v_base = sol_values[q](2) / std::max(sol_values[q](0), 1.0e-12);

      for (unsigned int k = 0; k < 5; ++k) {
        dealii::Vector<double> U_pert = sol_values[q];
        const double delta = fd_delta_for_component(k, U_pert(k));
        U_pert(k) += delta;

        double tau_pert, R_SA_pert;
        auto pert_res = computeLocalFluxes(U_pert, sol_gradients[q], Fx_pert, Fy_pert, S_pert);
        tau_pert = pert_res.first;
        R_SA_pert = pert_res.second;

        // Numerical derivatives: ∂F/∂U_k ≈ (F(U+Δ) - F(U))/Δ
        std::vector<double> dFx_dU(5), dFy_dU(5), dS_dU(5);
        for (unsigned int c = 0; c < 5; ++c) {
          dFx_dU[c] = (Fx_pert[c] - Fx_base[c]) / delta;
          dFy_dU[c] = (Fy_pert[c] - Fy_base[c]) / delta;
          dS_dU[c]  = (S_pert[c] - S_base[c]) / delta;
        }
        
        const double dTau_dU  = (tau_pert - tau_base) / delta;
        const double dRSA_dU  = (R_SA_pert - R_SA_base) / delta;
        
        // Distribute to the cell matrix block for variable k affecting equation component c
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int ci = m_fe.system_to_component_index(i).first;
          // The independent variable perturbed is k. We must map this to the j-th test function component
          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
            const unsigned int cj = m_fe.system_to_component_index(j).first;
            if (cj == k) {
              
              double val = 0.0;
              
              // Standard flux term: ∂F/∂U_k · ∇φ_i
              val += (fe_values.shape_grad(i, q)[0] * dFx_dU[ci] + 
                      fe_values.shape_grad(i, q)[1] * dFy_dU[ci]) * fe_values.shape_value(j, q);
              
              // Standard source term: R includes +φ·S, so Jacobian includes +∂S/∂U
              val += dS_dU[ci] * fe_values.shape_value(i, q) * fe_values.shape_value(j, q);
              
              // SUPG terms for component 4 (Spalart Allmaras)
              if (ci == 4) {
                 const double v_dot_grad_phi_i = u_base * fe_values.shape_grad(i, q)[0] + 
                                                 v_base * fe_values.shape_grad(i, q)[1];
                 // R includes -SUPG, so Jacobian includes -∂(SUPG)/∂U
                 val -= m_c_supg_sa * (dTau_dU * R_SA_base + tau_base * dRSA_dU) * 
                        v_dot_grad_phi_i * fe_values.shape_value(j, q);
              }
              
              // Approximate diagonal viscous Jacobian
              if (ci == cj) {
                  const double rho_val = std::max(sol_values[q](0), 1.0e-12);
                  const double nu_kin = m_mu_inf / rho_val;
                  const double nt_val = std::max(sol_values[q](4) / rho_val, 0.0);
                  const double chi_j = nt_val / std::max(nu_kin, 1.0e-20);
                  const double chi3_j = chi_j * chi_j * chi_j;
                  const double fv1_j = chi3_j / (chi3_j + c_v1 * c_v1 * c_v1);
                  const double mu_t_val = rho_val * nt_val * fv1_j;
                  const double mu_eff_val = m_mu_inf + mu_t_val;

                  if (ci == 1 || ci == 2) {
                      // Momentum: viscous diffusion ν_eff · ∇φ·∇φ
                      val += (mu_eff_val / rho_val) *
                             (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q));
                  } else if (ci == 3) {
                      // Energy: thermal diffusion  k_eff/(ρ·c_v) · ∇φ·∇φ
                      const double k_eff_val = c_p_air * (m_mu_inf / m_Pr + mu_t_val / m_Pr_t);
                      const double c_v = c_p_air / gamma_gas;
                      val += (k_eff_val / (rho_val * c_v)) *
                             (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q));
                  } else if (ci == 4) {
                      const double diffc = (nu_kin + nt_val) / sigma_sa;
                      val += diffc * (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q));
                  }
                  // Physical time stepping: add M/Δt diagonal mass term (implicit Euler)
                  val += (1.0 / m_dt) * fe_values.shape_value(i, q) * fe_values.shape_value(j, q);
              }
              
              cell_matrix(i, j) += val * JxW;
            }
          }
        }
      }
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
              const double delta = fd_delta_for_component(k, U_pert(k));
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
                      constexpr double penalty = 1.0e6;
                      val += penalty * fe_face_values.shape_value(i, q) * fe_face_values.shape_value(j, q);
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

            // Apply ramp factor to velocity components of the far-field state
            const double u_ext_r = m_ramp_factor * m_u_inf;
            const double v_ext_r = m_ramp_factor * m_v_inf;
            const double E_ext_r = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf)
                                   + 0.5 * (u_ext_r * u_ext_r + v_ext_r * v_ext_r);
            const double U_ext[5] = { m_rho_inf, m_rho_inf * u_ext_r, m_rho_inf * v_ext_r,
                                      m_rho_inf * E_ext_r, std::max(m_rho_inf * m_nu_tilde_inf, 0.0) };
            const double Vn_ext = u_ext_r * n[0] + v_ext_r * n[1];
            const double H_ext = (E_ext_r + m_p_inf / m_rho_inf);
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
              const double delta = fd_delta_for_component(k, U_pert(k));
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

  std::cout << "[LifeX] Linearized assembly complete ("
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

  // ------------------------------------------------------------------
  // Time-stepping parameters (can be overridden via parameters)
  // ------------------------------------------------------------------
  const std::string dt_str = getParameter("dt");
  if (!dt_str.empty()) m_dt = std::stod(dt_str);

  const std::string t_ramp_str = getParameter("t_ramp");
  if (!t_ramp_str.empty()) m_t_ramp = std::stod(t_ramp_str);

  const std::string t_end_str = getParameter("t_end");
  // If t_end not set, simulate until ramp is done + a small steady tail
  const double t_end = t_end_str.empty() ? m_t_ramp : std::stod(t_end_str);

  const std::string max_iter_str = getParameter("newton_max_iter");
  if (!max_iter_str.empty())
    m_max_newton_iterations = static_cast<unsigned int>(std::stoi(max_iter_str));

  const std::string tol_str = getParameter("newton_tol");
  if (!tol_str.empty()) m_newton_tolerance = std::stod(tol_str);

  const std::string fd_eps_str = getParameter("fd_eps");
  if (!fd_eps_str.empty()) m_fd_eps = std::stod(fd_eps_str);

  // Line-search and Newton stabilization knobs
  double ls_eta = 0.98;                  // require at least 2% reduction
  double growth_trigger = 1.02;          // residual growth threshold
  unsigned int growth_limit = 3;         // consecutive growths before dt cut
  double cap_rho_rel = 0.05;             // max |delta rho| / rho_inf
  double cap_mom_rel = 0.10;             // max |delta rho*u| / (rho_inf*V_inf)
  double cap_E_rel = 0.10;               // max |delta rhoE| / (rho_inf*E_inf)
  double cap_sa_rel = 0.20;              // max |delta rho*nu_tilde| / (rho_inf*nu_tilde_inf)

  const std::string ls_eta_str = getParameter("newton_ls_eta");
  if (!ls_eta_str.empty()) ls_eta = std::stod(ls_eta_str);
  const std::string growth_trigger_str = getParameter("newton_growth_trigger");
  if (!growth_trigger_str.empty()) growth_trigger = std::stod(growth_trigger_str);
  const std::string growth_limit_str = getParameter("newton_growth_limit");
  if (!growth_limit_str.empty()) growth_limit = static_cast<unsigned int>(std::stoi(growth_limit_str));
  const std::string cap_rho_rel_str = getParameter("newton_cap_rho_rel");
  if (!cap_rho_rel_str.empty()) cap_rho_rel = std::stod(cap_rho_rel_str);
  const std::string cap_mom_rel_str = getParameter("newton_cap_mom_rel");
  if (!cap_mom_rel_str.empty()) cap_mom_rel = std::stod(cap_mom_rel_str);
  const std::string cap_E_rel_str = getParameter("newton_cap_E_rel");
  if (!cap_E_rel_str.empty()) cap_E_rel = std::stod(cap_E_rel_str);
  const std::string cap_sa_rel_str = getParameter("newton_cap_sa_rel");
  if (!cap_sa_rel_str.empty()) cap_sa_rel = std::stod(cap_sa_rel_str);

  // How often to write VTU output (every N time steps)
  const std::string out_freq_str = getParameter("output_freq");
  const unsigned int output_freq = out_freq_str.empty() ? 10
                                   : static_cast<unsigned int>(std::stoi(out_freq_str));

  const std::string outputDir = getParameter("output_dir").empty()
                                ? "output" : getParameter("output_dir");

  if (!std::filesystem::exists(outputDir))
    std::filesystem::create_directories(outputDir);

  std::cout << "[LifeX] Starting unsteady simulation:" << std::endl
            << "        dt      = " << m_dt << " s" << std::endl
            << "        t_ramp  = " << m_t_ramp << " s" << std::endl
            << "        t_end   = " << t_end << " s" << std::endl
            << "        steps   = " << static_cast<unsigned int>(t_end / m_dt) << std::endl
            << "        fd_eps  = " << m_fd_eps << std::endl
            << "        ls_eta  = " << ls_eta << std::endl;

  unsigned int time_step = 0;
  double current_time = 0.0;

  // Allocate old-solution vector (used in assembleResidual for the mass term)
  m_solution_old.reinit(m_dof_handler.n_dofs());

  while (current_time < t_end - 1.0e-12 * m_dt) {
    current_time += m_dt;
    ++time_step;

    // ------------------------------------------------------------------
    // Update ramp factor: smooth C1 ramp  f(t) = 3s² − 2s³,  s = t/t_ramp
    // This is the smoothstep function: zero derivative at both endpoints.
    // ------------------------------------------------------------------
    if (m_t_ramp > 0.0 && current_time < m_t_ramp) {
      const double s = current_time / m_t_ramp;
      m_ramp_factor = s * s * (3.0 - 2.0 * s);   // smoothstep
    } else {
      m_ramp_factor = 1.0;
    }

    std::cout << "\n[LifeX] ── Time step " << time_step
              << "  t = " << current_time << " s"
              << "  ramp = " << m_ramp_factor << std::endl;

    // Save U^n as the previous solution for the mass term
    m_solution_old = m_solution;

    // ------------------------------------------------------------------
    // Newton loop at this time step (fixed dt, no adaptive retry)
    // ------------------------------------------------------------------
    assembleResidual();
    m_assembled = true;

    bool time_step_converged = false;
    bool force_time_step_retry = false;

    double residual_norm = m_system_rhs.l2_norm();
    if (!std::isfinite(residual_norm)) {
      std::cerr << "[LifeX]   WARNING: non-finite initial residual." << std::endl;
      force_time_step_retry = true;
      residual_norm = std::numeric_limits<double>::max();
    }
    const double initial_residual_norm = residual_norm;

    std::cout << "[LifeX]   Initial residual |R₀| = " << residual_norm << std::endl;

    for (unsigned int iteration = 0; iteration < m_max_newton_iterations; ++iteration) {

      // Guard against corrupted state before assembling a new Jacobian.
      {
        bool invalid_solution = false;
        for (unsigned int i = 0; i < m_solution.size(); ++i) {
          if (!std::isfinite(m_solution(i))) {
            invalid_solution = true;
            break;
          }
        }
        if (invalid_solution) {
          std::cerr << "[LifeX]   WARNING: non-finite state detected before Jacobian assembly"
                    << " at step " << time_step << " iteration " << (iteration + 1)
                    << ". Forcing time-step retry." << std::endl;
          force_time_step_retry = true;
          break;
        }
      }

      // 1. Assemble Jacobian J = ∂R/∂U (includes M/Δt term)
      assembleLinearized();

      // Jacobian sanity check: avoid calling direct solver on invalid matrix.
      {
        bool invalid_matrix = false;
        for (unsigned int row = 0; row < m_system_matrix.m() && !invalid_matrix; ++row) {
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(row);
               it != m_system_matrix.end(row); ++it) {
            const double val = it->value();
            if (!std::isfinite(val) || std::abs(val) > 1.0e30) {
              invalid_matrix = true;
              break;
            }
          }
        }

        if (invalid_matrix) {
          std::cerr << "[LifeX]   WARNING: invalid Jacobian entries detected at step "
                    << time_step << " iteration " << (iteration + 1)
                    << ". Forcing time-step retry." << std::endl;
          force_time_step_retry = true;
          break;
        }
      }

      // 2. Solve  J · δU = -R
      m_newton_update = m_system_rhs;
      m_newton_update *= -1.0;

      try {
        dealii::SparseDirectUMFPACK direct_solver;
        direct_solver.initialize(m_system_matrix);
        direct_solver.solve(m_newton_update);
      } catch (const std::exception &e) {
        std::cerr << "[LifeX]   WARNING: linear solve failed at step "
                  << time_step << " iteration " << (iteration + 1)
                  << ": " << e.what() << std::endl;
        force_time_step_retry = true;
        break;
      }

      // Guard: NaN check
      {
        bool has_nan = false;
        for (unsigned int i = 0; i < m_newton_update.size(); ++i) {
          if (!std::isfinite(m_newton_update(i))) { has_nan = true; break; }
        }
        if (has_nan) {
          std::cerr << "[LifeX]   WARNING: NaN in Newton update at step "
                    << time_step << " iteration " << (iteration + 1)
                    << ". Skipping." << std::endl;
          assembleResidual();
          continue;
        }
      }

      // 3. Backtracking line search
      const double update_norm  = m_newton_update.l2_norm();
      const double prev_residual_norm = residual_norm;

      // Diagnostic: directional derivative δU · R (should be negative for descent)
      if (iteration < 3) {
        const double dir_deriv = m_newton_update * m_system_rhs;
        std::cout << "[LifeX]   DIAG: δU·R = " << dir_deriv
                  << "  (should be < 0 for descent)" << std::endl;

        // Per-component update norms
        std::vector<double> comp_upd_l2(5, 0.0);
        std::vector<dealii::types::global_dof_index> diag_dof_indices(m_fe.dofs_per_cell);
        for (const auto &cell : m_dof_handler.active_cell_iterators()) {
          cell->get_dof_indices(diag_dof_indices);
          for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
            const unsigned int comp = m_fe.system_to_component_index(i).first;
            const double val = m_newton_update(diag_dof_indices[i]);
            comp_upd_l2[comp] += val * val;
          }
        }
        std::vector<std::string> cn = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu~"};
        for (int c = 0; c < 5; ++c)
          std::cout << "[LifeX]   DIAG: |δU|_" << cn[c] << " = " << std::sqrt(comp_upd_l2[c]) << std::endl;
      }

      double omega = 0.1;  // Conservative initial step

      dealii::Vector<double> solution_backup = m_solution;
      bool accepted = false;
      double best_omega = omega;
      double best_residual = prev_residual_norm;

      for (int bt = 0; bt < 10; ++bt) {
        m_solution = solution_backup;
        m_solution.add(omega, m_newton_update);

        // Clamp to physical realizability
        {
          std::vector<dealii::types::global_dof_index> local_dof_indices(m_fe.dofs_per_cell);
          const double rho_min = 1.0e-3 * m_rho_inf;
          const double p_min   = 1.0e-3 * m_p_inf;
          for (const auto &cell : m_dof_handler.active_cell_iterators()) {
            cell->get_dof_indices(local_dof_indices);
            for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
              const unsigned int comp = m_fe.system_to_component_index(i).first;
              const auto idx = local_dof_indices[i];
              if (comp == 0 && m_solution(idx) < rho_min) m_solution(idx) = rho_min;
              else if (comp == 4 && m_solution(idx) < 0.0) m_solution(idx) = 0.0;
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
                const double ke = 0.5 * (ru_node * ru_node + rv_node * rv_node) /
                                  std::max(rho_v_node, rho_min);
                const double rhoE_min = ke + p_min / (gamma_gas - 1.0);
                const auto idx = local_dof_indices[i];
                if (m_solution(idx) < rhoE_min) m_solution(idx) = rhoE_min;
              }
            }
          }
        }

        assembleResidual();
        residual_norm = m_system_rhs.l2_norm();

        if (!std::isfinite(residual_norm)) {
          omega *= 0.5;
          continue;
        }

        // Track the best omega seen so far
        if (residual_norm < best_residual) {
          best_residual = residual_norm;
          best_omega = omega;
        }

        // Simple Armijo: accept ANY reduction
        if (residual_norm < prev_residual_norm) {
          accepted = true;
          break;
        }
        omega *= 0.5;
      }

      // If no backtrack was accepted, use the best omega found
      if (!accepted) {
        if (best_residual < prev_residual_norm) {
          m_solution = solution_backup;
          m_solution.add(best_omega, m_newton_update);
          assembleResidual();
          residual_norm = m_system_rhs.l2_norm();
          accepted = true;
        } else {
          residual_norm = prev_residual_norm;
          m_solution = solution_backup;
          assembleResidual();
        }
      }

      const double relative_residual = residual_norm / std::max(initial_residual_norm, 1.0e-30);

      std::cout << "[LifeX]   Newton " << (iteration + 1)
                << ": |R| = " << residual_norm
                << "  |R|/|R₀| = " << relative_residual
                << "  |δU| = " << update_norm
                << "  ω = " << omega << std::endl;

      if (relative_residual < m_newton_tolerance || residual_norm < 1.0) {
        std::cout << "[LifeX]   Converged in " << (iteration + 1)
                  << " Newton iterations." << std::endl;
        time_step_converged = true;
        break;
      }

      m_assembled = true;
    }

    if (force_time_step_retry)
      time_step_converged = false;

    if (!time_step_converged) {
      std::cerr << "\n[LifeX] ╔══════════════════════════════════════════════════════╗" << std::endl;
      std::cerr << "[LifeX] ║  Newton did NOT converge at time step " << time_step
                << " (t = " << current_time << " s)" << std::endl;
      std::cerr << "[LifeX] ╠══════════════════════════════════════════════════════╣" << std::endl;
      std::cerr << "[LifeX] ║  Final |R| = " << residual_norm
                << "   |R|/|R₀| = " << residual_norm / std::max(initial_residual_norm, 1e-30) << std::endl;

      // ── Per-component residual breakdown ──
      {
        std::vector<std::string> comp_names = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu~"};
        std::vector<double> comp_l2(5, 0.0);
        std::vector<double> comp_linf(5, 0.0);
        std::vector<dealii::types::global_dof_index> local_dof_indices(m_fe.dofs_per_cell);

        for (const auto &cell : m_dof_handler.active_cell_iterators()) {
          cell->get_dof_indices(local_dof_indices);
          for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
            const unsigned int comp = m_fe.system_to_component_index(i).first;
            const double val = m_system_rhs(local_dof_indices[i]);
            comp_l2[comp] += val * val;
            comp_linf[comp] = std::max(comp_linf[comp], std::abs(val));
          }
        }

        std::cerr << "[LifeX] ║  Per-component residual:" << std::endl;
        for (int c = 0; c < 5; ++c) {
          std::cerr << "[LifeX] ║    " << comp_names[c]
                    << ": L2 = " << std::sqrt(comp_l2[c])
                    << "  Linf = " << comp_linf[c] << std::endl;
        }
      }

      // ── Jacobian diagonal statistics ──
      {
        double diag_min = std::numeric_limits<double>::max();
        double diag_max = 0.0;
        double diag_sum = 0.0;
        unsigned int n_zero_diag = 0;
        const unsigned int n = m_system_matrix.m();

        for (unsigned int row = 0; row < n; ++row) {
          const double d = m_system_matrix.diag_element(row);
          const double ad = std::abs(d);
          diag_sum += ad;
          if (ad < diag_min) diag_min = ad;
          if (ad > diag_max) diag_max = ad;
          if (ad < 1.0e-30) ++n_zero_diag;
        }

        std::cerr << "[LifeX] ║  Jacobian diagonal stats:" << std::endl;
        std::cerr << "[LifeX] ║    |diag|_min = " << diag_min
                  << "  |diag|_max = " << diag_max << std::endl;
        std::cerr << "[LifeX] ║    |diag|_avg = " << diag_sum / std::max(n, 1u)
                  << "  zero_diags = " << n_zero_diag << std::endl;
        std::cerr << "[LifeX] ║    cond_diag ≈ " << diag_max / std::max(diag_min, 1e-30) << std::endl;
      }

      std::cerr << "[LifeX] ╚══════════════════════════════════════════════════════╝\n" << std::endl;

      // Force advance with last computed solution (no rollback)
      std::cerr << "[LifeX] Advancing with non-converged solution.\n" << std::endl;
    }

    // ------------------------------------------------------------------
    // Output: write VTU every output_freq steps and at the final step
    // ------------------------------------------------------------------
    if (time_step % output_freq == 0 || current_time + m_dt > t_end) {
      // Write time-series VTU
      dealii::DataOut<2> data_out;
      data_out.attach_dof_handler(m_dof_handler);

      std::vector<std::string> solution_names = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu_tilde"};
      std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
          interpretation(5, dealii::DataComponentInterpretation::component_is_scalar);

      data_out.add_data_vector(m_solution, solution_names,
                               dealii::DataOut<2>::type_dof_data, interpretation);

      // Derived fields
      dealii::Vector<double> pressure_v(m_triangulation.n_active_cells());
      dealii::Vector<double> mach_v(m_triangulation.n_active_cells());
      dealii::Vector<double> vel_mag_v(m_triangulation.n_active_cells());

      dealii::QGauss<2> q_mid(1);
      dealii::FEValues<2> fev(m_fe, q_mid, dealii::update_values);
      std::vector<dealii::Vector<double>> csol(1, dealii::Vector<double>(5));
      unsigned int cidx = 0;
      for (const auto &cell : m_dof_handler.active_cell_iterators()) {
        fev.reinit(cell);
        fev.get_function_values(m_solution, csol);
        const double rho_c = std::max(csol[0](0), 1.0e-12);
        const double uc    = csol[0](1) / rho_c;
        const double vc    = csol[0](2) / rho_c;
        const double rhoEc = csol[0](3);
        const double pc    = (gamma_gas - 1.0) * (rhoEc - 0.5 * rho_c * (uc * uc + vc * vc));
        const double Vc    = std::sqrt(uc * uc + vc * vc);
        const double ac    = std::sqrt(gamma_gas * std::max(pc, 1.0e-12) / rho_c);
        pressure_v(cidx) = pc;
        vel_mag_v(cidx)  = Vc;
        mach_v(cidx)     = Vc / std::max(ac, 1.0e-12);
        ++cidx;
      }
      data_out.add_data_vector(pressure_v, "pressure");
      data_out.add_data_vector(mach_v,     "Mach");
      data_out.add_data_vector(vel_mag_v,  "velocity_magnitude");

      data_out.build_patches();

      // Filename: solution_XXXXX.vtu
      char buf[64];
      std::snprintf(buf, sizeof(buf), "/solution_%05u.vtu", time_step);
      const std::string vtu_path = outputDir + buf;
      std::ofstream vtu_out(vtu_path);
      data_out.write_vtu(vtu_out);
      std::cout << "[LifeX]   Written: " << vtu_path << std::endl;
    }
  }

  m_solved   = true;
  m_assembled = true;
  std::cout << "\n[LifeX] Unsteady simulation complete. "
            << time_step << " time steps, t_final = " << current_time << " s." << std::endl;
}

// -----------------------------------------------------------------
// Initialize solution to quiescent (zero-velocity) state
// Used as the t=0 initial condition for the unsteady ramp approach.
// Thermodynamic state is kept at freestream to avoid near-vacuum issues.
// -----------------------------------------------------------------

void CFD_LifeX::initializeSolutionToZero() {
  std::cout << "[LifeX] Initializing solution to quiescent state (u=v=0)..."
            << std::endl;

  // Zero-velocity freestream: keep ρ and p, set u=v=0
  const double E0 = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf); // kinetic = 0
  const double U0[5] = {
      m_rho_inf,            // ρ
      0.0,                  // ρu = 0
      0.0,                  // ρv = 0
      m_rho_inf * E0,       // ρE  (only internal energy)
      m_rho_inf * m_nu_tilde_inf  // ρν̃
  };

  std::vector<dealii::types::global_dof_index> local_dof_indices(
      m_fe.dofs_per_cell);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    cell->get_dof_indices(local_dof_indices);
    for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
      const unsigned int comp = m_fe.system_to_component_index(i).first;
      m_solution(local_dof_indices[i]) = U0[comp];
    }
  }

  std::cout << "[LifeX] Quiescent initialization done. L2 norm = "
            << m_solution.l2_norm() << std::endl;
}

// -----------------------------------------------------------------
// VTK output using deal.II DataOut
// -----------------------------------------------------------------

void CFD_LifeX::output(const std::string &outputDir) {
  if (!m_solved) {
    throw std::runtime_error(
        "[LifeX] No solution available. Call solve() first.");
  }

  std::cout << "[LifeX] Writing results to " << outputDir << std::endl;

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
  std::cout << "[LifeX] VTK output written to " << vtk_path << std::endl;

  // Also write VTU (ParaView native format)
  const std::string vtu_path = outputDir + "/solution.vtu";
  std::ofstream vtu_output(vtu_path);
  data_out.write_vtu(vtu_output);
  std::cout << "[LifeX] VTU output written to " << vtu_path << std::endl;

  std::cout << "[LifeX] Output complete." << std::endl;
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

  std::cout << "[LifeX] Computing lift coefficient..." << std::endl;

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

  std::cout << "[LifeX] Force: Fx = " << force_x << " N/m, Fy = " << force_y
            << " N/m" << std::endl;
  std::cout << "[LifeX] Lift = " << lift << " N/m → C_L = " << C_L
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

  std::cout << "[LifeX] Computing drag coefficient..." << std::endl;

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

  std::cout << "[LifeX] Force: Fx = " << force_x << " N/m, Fy = " << force_y
            << " N/m" << std::endl;
  std::cout << "[LifeX] Drag = " << drag << " N/m → C_D = " << C_D
            << std::endl;

  return C_D;
}
