#include "CFD_LifeX.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/lac/full_matrix.h>

// Physical constants & Spalart-Allmaras closure coefficients
namespace {
constexpr double gamma_gas = 1.4; // ratio of specific heats (air)
constexpr double c_p_air =
    1004.5; // specific heat at constant pressure [J/(kg·K)]

// --- Spalart-Allmaras model constants (standard SA-neg) ---
constexpr double c_b1 = 0.1355;
constexpr double c_b2 = 0.622;
constexpr double sigma_sa = 2.0 / 3.0; // σ in the SA model
constexpr double kappa_sa = 0.41;      // von Kàrmàn constant
constexpr double c_w2 = 0.3;
constexpr double c_w3 = 2.0;
constexpr double c_v1 = 7.1;
constexpr double c_t3 = 1.2;
constexpr double c_t4 = 0.5;

// Derived constant  c_w1 = c_b1/κ² + (1+c_b2)/σ
constexpr double c_w1 = c_b1 / (kappa_sa * kappa_sa) + (1.0 + c_b2) / sigma_sa;
} // namespace

// -----------------------------------------------------------------
// Construction
// -----------------------------------------------------------------

CFD_LifeX::CFD_LifeX()
    : CFD("LifeX"),
      m_fe(dealii::FE_Q<2>(1),
           5) // 5 components: [rho, rho*u, rho*v, rho*E, nu_tilde]
      ,
      m_dof_handler(m_triangulation) {}

// -----------------------------------------------------------------
// Pipeline stages
// -----------------------------------------------------------------

void CFD_LifeX::assemble() {
  validateSetup();
  computeFreestreamState();

  // ------------------------------------------------------------------
  // Step 1: Read the mesh into the deal.II Triangulation
  // ------------------------------------------------------------------
  dealii::GridIn<2> grid_in;
  grid_in.attach_triangulation(m_triangulation);

  std::string filepath = m_mesh->filepath();
  std::ifstream mesh_file(filepath);
  if (!mesh_file.is_open()) {
    throw std::runtime_error("[LifeX] Cannot open mesh file: " + filepath);
  }

  grid_in.read(mesh_file);
  mesh_file.close();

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
  // Step 3: Assemble the FEM residual (skeleton)
  // ------------------------------------------------------------------
  m_system_rhs = 0.0;

  dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
  dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

  dealii::FEValues<2> fe_values(m_fe, quadrature_formula,
                                dealii::update_values |
                                    dealii::update_gradients |
                                    dealii::update_JxW_values);

  dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature_formula,
      dealii::update_values | dealii::update_gradients |
          dealii::update_normal_vectors | dealii::update_JxW_values);

  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const unsigned int n_q_points = quadrature_formula.size();

  dealii::Vector<double> cell_rhs(dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

  std::cout << "[LifeX] Assembling FEM residual (" << dofs_per_cell
            << " DoFs/cell, " << n_q_points << " quadrature pts)..."
            << std::endl;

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

      // Pressure (ideal gas EOS)
      const double p =
          (gamma_gas - 1.0) * (rho_E - 0.5 * rho * (u * u + v * v));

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
      const dealii::Tensor<1, 2> &grad_rho = present_solution_gradients[q][0];
      const dealii::Tensor<1, 2> &grad_rho_u = present_solution_gradients[q][1];
      const dealii::Tensor<1, 2> &grad_rho_v = present_solution_gradients[q][2];
      const dealii::Tensor<1, 2> &grad_rho_E = present_solution_gradients[q][3];

      // Velocity gradients (from conservative → primitive)
      // u = rho_u/rho  →  ∂u/∂x = (∂(ρu)/∂x − u·∂ρ/∂x) / ρ
      const double du_dx = (grad_rho_u[0] - u * grad_rho[0]) / rho_safe;
      const double du_dy = (grad_rho_u[1] - u * grad_rho[1]) / rho_safe;
      const double dv_dx = (grad_rho_v[0] - v * grad_rho[0]) / rho_safe;
      const double dv_dy = (grad_rho_v[1] - v * grad_rho[1]) / rho_safe;

      // Divergence of velocity
      const double div_u = du_dx + dv_dy;

      // SA eddy viscosity ν_t = ν̃ · f_v1(χ)
      const double nu_tilde = present_solution_values[q](4) / rho_safe;
      const double nu_lam = m_mu_inf / rho_safe; // kinematic viscosity
      const double chi = nu_tilde / std::max(nu_lam, 1.0e-20);
      const double chi3 = chi * chi * chi;
      const double f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
      const double mu_t = rho * nu_tilde * f_v1;

      // Effective dynamic viscosity
      const double mu_eff = m_mu_inf + mu_t;

      // Viscous stress tensor  τ = μ_eff ( ∇u + ∇uᵀ − ⅔(∇·u)I )
      const double tau_xx = mu_eff * (2.0 * du_dx - (2.0 / 3.0) * div_u);
      const double tau_yy = mu_eff * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
      const double tau_xy = mu_eff * (du_dy + dv_dx);

      // Temperature gradient (for heat flux)
      // T = p / (ρ R) = p / (ρ (γ−1) c_v).  Using c_p: T = (γ p) / (ρ γ R) ...
      // Simpler: T = p / (ρ · R_air), with R_air = c_p (γ−1)/γ
      const double R_air = c_p_air * (gamma_gas - 1.0) / gamma_gas;
      const double T = p / (rho_safe * R_air);

      // ∂T/∂x_j  (from p = ρ R T)
      // p = (γ−1)(ρE − ½ρ(u²+v²))  →  T = p/(ρ R)
      // ∂T/∂x = (1/(ρ R)) ∂p/∂x − (T/ρ) ∂ρ/∂x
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

      // Viscous flux tensor  G_x, G_y  (only momentum + energy rows)
      //   comp 0 (continuity): no viscous flux
      //   comp 1 (x-mom):  G_x = τ_xx,  G_y = τ_xy
      //   comp 2 (y-mom):  G_x = τ_xy,  G_y = τ_yy
      //   comp 3 (energy): G_x = u·τ_xx + v·τ_xy + k·∂T/∂x
      //                    G_y = u·τ_xy + v·τ_yy + k·∂T/∂y
      const double visc_flux_x[4] = {0.0, tau_xx, tau_xy,
                                     u * tau_xx + v * tau_xy + k_eff * dT_dx};
      const double visc_flux_y[4] = {0.0, tau_xy, tau_yy,
                                     u * tau_xy + v * tau_yy + k_eff * dT_dy};

      // Weak form:  −∫ ∇φ_i · G  dΩ   (negative because viscous flux
      //              is subtracted from the inviscid residual)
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

      // Modified vorticity  S̃ = Ω + ν̃ f_v2 / (κ² d²)
      // TODO: PLACEHOLDER – wall distance d is set to a constant.
      //       A proper wall-distance solver must be implemented
      //       (e.g. solve ∇²d = −1, or geometric search) and wired
      //       in as a per-quadrature-point field.
      constexpr double d_wall = 1.0; // [m] – PLACEHOLDER

      const double f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
      const double S_tilde =
          omega_mag + nu_tilde * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
      const double S_tilde_safe = std::max(S_tilde, 1.0e-20);

      // --- Production term:  P = c_b1 · S̃ · ν̃ ---
      const double production = c_b1 * S_tilde_safe * nu_tilde;

      // --- Destruction term: D = c_w1 · f_w · (ν̃/d)² ---
      const double r_arg =
          nu_tilde / (S_tilde_safe * kappa_sa * kappa_sa * d_wall * d_wall);
      const double r_sa = std::min(r_arg, 10.0); // cap r
      const double g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
      const double g6 = std::pow(g_sa, 6.0);
      const double c_w3_6 = std::pow(c_w3, 6.0);
      const double f_w =
          g_sa * std::pow((1.0 + c_w3_6) / (g6 + c_w3_6), 1.0 / 6.0);
      const double destruction =
          c_w1 * f_w * (nu_tilde * nu_tilde) / (d_wall * d_wall);

      // --- Diffusion flux: (1/σ)(ν + ν̃)∇ν̃  (assembled weakly)
      //     plus the non-conservative term (c_b2/σ)(∇ν̃)²  (source) ---
      const double diff_coeff = (nu_lam + nu_tilde) / sigma_sa;
      const double grad_nt_sq = dnt_dx * dnt_dx + dnt_dy * dnt_dy;
      const double cb2_source = (c_b2 / sigma_sa) * grad_nt_sq;

      // Source contribution for comp 4:  (P − D + c_b2/σ (∇ν̃)²) · ρ
      const double sa_source = (production - destruction + cb2_source) * rho;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int c = m_fe.system_to_component_index(i).first;

        if (c == 4) {
          // Diffusion:  ∫ (1/σ)(ν+ν̃) ∇φ_i · ∇ν̃  dΩ
          cell_rhs(i) -= diff_coeff *
                         (fe_values.shape_grad(i, q)[0] * dnt_dx +
                          fe_values.shape_grad(i, q)[1] * dnt_dy) *
                         JxW;

          // Source (production − destruction + c_b2 term)
          cell_rhs(i) += fe_values.shape_value(i, q) * sa_source * JxW;
        }
      }
    }

    // ==============================================================
    // Boundary face integrals (weak BCs for Euler)
    // ==============================================================
    for (unsigned int f = 0; f < dealii::GeometryInfo<2>::faces_per_cell; ++f) {
      if (cell->face(f)->at_boundary()) {
        fe_face_values.reinit(cell, f);

        const dealii::types::boundary_id boundary_id =
            cell->face(f)->boundary_id();

        // Extract solution on this face
        fe_face_values.get_function_values(m_solution, face_solution_values);
        fe_face_values.get_function_gradients(m_solution,
                                              face_solution_gradients);

        if (boundary_id == 0) {
          // --------------------------------------------------
          // Wall (airfoil) – no-slip viscous wall
          //   Pressure flux + viscous stress flux on momentum
          //   SA: ν̃ = 0 enforced via penalty
          // --------------------------------------------------
          for (unsigned int q = 0; q < n_face_q_points; ++q) {
            const double rho_w = face_solution_values[q](0);
            const double rho_u_w = face_solution_values[q](1);
            const double rho_v_w = face_solution_values[q](2);
            const double rho_E_w = face_solution_values[q](3);

            const double rho_safe_w = std::max(rho_w, 1.0e-12);
            const double u_w = rho_u_w / rho_safe_w;
            const double v_w = rho_v_w / rho_safe_w;

            const double p_w =
                (gamma_gas - 1.0) *
                (rho_E_w - 0.5 * rho_w * (u_w * u_w + v_w * v_w));

            const dealii::Tensor<1, 2> normal = fe_face_values.normal_vector(q);
            const double face_JxW = fe_face_values.JxW(q);

            // --- Viscous stress at wall ---
            const dealii::Tensor<1, 2> &wg_rho_u =
                face_solution_gradients[q][1];
            const dealii::Tensor<1, 2> &wg_rho_v =
                face_solution_gradients[q][2];
            const dealii::Tensor<1, 2> &wg_rho = face_solution_gradients[q][0];

            const double uw_dx = (wg_rho_u[0] - u_w * wg_rho[0]) / rho_safe_w;
            const double uw_dy = (wg_rho_u[1] - u_w * wg_rho[1]) / rho_safe_w;
            const double vw_dx = (wg_rho_v[0] - v_w * wg_rho[0]) / rho_safe_w;
            const double vw_dy = (wg_rho_v[1] - v_w * wg_rho[1]) / rho_safe_w;
            const double div_uw = uw_dx + vw_dy;

            const double tw_xx =
                m_mu_inf * (2.0 * uw_dx - (2.0 / 3.0) * div_uw);
            const double tw_yy =
                m_mu_inf * (2.0 * vw_dy - (2.0 / 3.0) * div_uw);
            const double tw_xy = m_mu_inf * (uw_dy + vw_dx);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int c = m_fe.system_to_component_index(i).first;

              if (c == 1) // x-momentum
              {
                // Pressure flux − viscous stress flux
                cell_rhs(i) -=
                    fe_face_values.shape_value(i, q) *
                    (p_w * normal[0] - tw_xx * normal[0] - tw_xy * normal[1]) *
                    face_JxW;
              } else if (c == 2) // y-momentum
              {
                cell_rhs(i) -=
                    fe_face_values.shape_value(i, q) *
                    (p_w * normal[1] - tw_xy * normal[0] - tw_yy * normal[1]) *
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
        } else if (boundary_id == 1) {
          // --------------------------------------------------
          // Far-field: Lax-Friedrichs numerical flux
          //   H = ½(F_int·n + F_ext·n) - ½λ(U_ext - U_int)
          // --------------------------------------------------
          for (unsigned int q = 0; q < n_face_q_points; ++q) {
            // Normal vector
            const double nx = fe_face_values.normal_vector(q)[0];
            const double ny = fe_face_values.normal_vector(q)[1];

            // --- External (freestream) state ---
            const double U_ext[4] = {m_rho_inf, m_rho_inf * m_u_inf,
                                     m_rho_inf * m_v_inf, m_rho_inf * m_E_inf};
            const double p_ext = m_p_inf;
            const double Vn_ext = m_u_inf * nx + m_v_inf * ny;

            // --- Internal state ---
            const double rho_int = face_solution_values[q](0);
            const double rhou_int = face_solution_values[q](1);
            const double rhov_int = face_solution_values[q](2);
            const double rhoE_int = face_solution_values[q](3);

            const double rho_int_safe = std::max(rho_int, 1.0e-12);
            const double u_int = rhou_int / rho_int_safe;
            const double v_int = rhov_int / rho_int_safe;

            const double p_int =
                (gamma_gas - 1.0) *
                (rhoE_int - 0.5 * rho_int * (u_int * u_int + v_int * v_int));
            const double Vn_int = u_int * nx + v_int * ny;

            const double U_int[4] = {rho_int, rhou_int, rhov_int, rhoE_int};

            // --- Normal fluxes  F(U)·n ---
            const double F_ext_n[4] = {
                U_ext[0] * Vn_ext, U_ext[1] * Vn_ext + p_ext * nx,
                U_ext[2] * Vn_ext + p_ext * ny, (U_ext[3] + p_ext) * Vn_ext};

            const double F_int_n[4] = {
                U_int[0] * Vn_int, U_int[1] * Vn_int + p_int * nx,
                U_int[2] * Vn_int + p_int * ny, (U_int[3] + p_int) * Vn_int};

            // --- Maximum wave speed (dissipation) ---
            const double a_int =
                std::sqrt(gamma_gas * std::max(p_int, 1.0e-12) / rho_int_safe);
            const double lambda = std::abs(Vn_int) + a_int;

            // --- Lax-Friedrichs flux ---
            double H[4];
            for (int c = 0; c < 4; ++c)
              H[c] = 0.5 * (F_int_n[c] + F_ext_n[c]) -
                     0.5 * lambda * (U_ext[c] - U_int[c]);

            const double face_JxW = fe_face_values.JxW(q);

            // --- Assemble into cell_rhs ---
            // Lax-Friedrichs for component 4 (SA)
            const double nt_ext = m_nu_tilde_inf;
            const double nt_int =
                face_solution_values[q](4) / std::max(rho_int, 1.0e-12);
            const double F_nt_ext = nt_ext * Vn_ext;
            const double F_nt_int = nt_int * Vn_int;
            const double H_nt =
                0.5 * (F_nt_int + F_nt_ext) -
                0.5 * lambda * (m_rho_inf * nt_ext - rho_int * nt_int);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int comp = m_fe.system_to_component_index(i).first;

              if (comp < 4) {
                cell_rhs(i) -=
                    H[comp] * fe_face_values.shape_value(i, q) * face_JxW;
              } else if (comp == 4) {
                cell_rhs(i) -=
                    H_nt * fe_face_values.shape_value(i, q) * face_JxW;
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

void CFD_LifeX::computeFreestreamState() {
  // Base flight conditions (ISA 5000 m)
  m_p_inf = 54000.0; // [Pa]
  m_rho_inf = 0.74;  // [kg/m^3]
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
  m_E_inf = m_p_inf / ((gamma_gas - 1.0) * m_rho_inf) +
            0.5 * (m_u_inf * m_u_inf + m_v_inf * m_v_inf);

  std::cout << "[LifeX] Freestream state (ISA 5000 m):" << std::endl
            << "        alpha = " << m_alpha_deg << " deg" << std::endl
            << "        rho   = " << m_rho_inf << " kg/m^3" << std::endl
            << "        p     = " << m_p_inf << " Pa" << std::endl
            << "        V_inf = " << V_inf << " m/s  (Mach " << mach << ")"
            << std::endl
            << "        u_inf = " << m_u_inf << " m/s" << std::endl
            << "        v_inf = " << m_v_inf << " m/s" << std::endl
            << "        E_inf = " << m_E_inf << " J/kg" << std::endl;

  // SA freestream: ν̃_∞ ≈ 3 × ν_∞ (standard recommendation)
  const double nu_inf = m_mu_inf / m_rho_inf;
  m_nu_tilde_inf = 3.0 * nu_inf;

  std::cout << "        ν̃_inf = " << m_nu_tilde_inf << " m²/s" << std::endl;
}

void CFD_LifeX::assembleLinearized() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] Cannot linearize before assembly. Call assemble() first.");
  }

  std::cout << "[LifeX] Assembling linearized system (Newton)..." << std::endl;

  // ==================================================================
  // Newton Jacobian:  J = ∂R/∂U  →  m_system_matrix
  //
  // NOTE: This is a FIRST-ORDER Jacobian.
  //   - Euler flux:   exact analytical (A = ∂F_x/∂U, B = ∂F_y/∂U)
  //   - Viscous flux: simplified (frozen μ_eff, laplacian-like)
  //   - SA source:    linearized with frozen S̃ and f_w
  //   If Newton convergence is poor, look here first and consider
  //   making the viscous / SA Jacobian contributions exact.
  // ==================================================================

  m_system_matrix = 0.0;

  dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
  dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

  dealii::FEValues<2> fe_values(m_fe, quadrature_formula,
                                dealii::update_values |
                                    dealii::update_gradients |
                                    dealii::update_JxW_values);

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
      // --- Primitive variables from current state ---
      const double rho = sol_values[q](0);
      const double rho_u = sol_values[q](1);
      const double rho_v = sol_values[q](2);
      const double rho_E = sol_values[q](3);

      const double rho_s = std::max(rho, 1.0e-12);
      const double u = rho_u / rho_s;
      const double v = rho_v / rho_s;
      const double V2 = u * u + v * v;
      const double p = (gamma_gas - 1.0) * (rho_E - 0.5 * rho * V2);
      const double H = (rho_E + p) / rho_s; // total enthalpy per unit mass

      const double JxW = fe_values.JxW(q);

      // ==========================================================
      // (A) Euler flux Jacobian matrices  A = ∂F_x/∂U,  B = ∂F_y/∂U
      //     Standard 4×4 matrices for 2D compressible Euler
      // ==========================================================
      const double gm1 = gamma_gas - 1.0;

      // A[ci][cj] = ∂F_x[ci] / ∂U[cj]
      double A[4][4] = {};
      A[0][0] = 0.0;
      A[0][1] = 1.0;
      A[0][2] = 0.0;
      A[0][3] = 0.0;
      A[1][0] = 0.5 * gm1 * V2 - u * u;
      A[1][1] = (3.0 - gamma_gas) * u;
      A[1][2] = -gm1 * v;
      A[1][3] = gm1;
      A[2][0] = -u * v;
      A[2][1] = v;
      A[2][2] = u;
      A[2][3] = 0.0;
      A[3][0] = u * (0.5 * gm1 * V2 - H);
      A[3][1] = H - gm1 * u * u;
      A[3][2] = -gm1 * u * v;
      A[3][3] = gamma_gas * u;

      // B[ci][cj] = ∂F_y[ci] / ∂U[cj]
      double B[4][4] = {};
      B[0][0] = 0.0;
      B[0][1] = 0.0;
      B[0][2] = 1.0;
      B[0][3] = 0.0;
      B[1][0] = -u * v;
      B[1][1] = v;
      B[1][2] = u;
      B[1][3] = 0.0;
      B[2][0] = 0.5 * gm1 * V2 - v * v;
      B[2][1] = -gm1 * u;
      B[2][2] = (3.0 - gamma_gas) * v;
      B[2][3] = gm1;
      B[3][0] = v * (0.5 * gm1 * V2 - H);
      B[3][1] = -gm1 * u * v;
      B[3][2] = H - gm1 * v * v;
      B[3][3] = gamma_gas * v;

      // --- SA eddy viscosity (frozen for viscous Jacobian) ---
      const double nu_tilde = sol_values[q](4) / rho_s;
      const double nu_lam = m_mu_inf / rho_s;
      const double chi = nu_tilde / std::max(nu_lam, 1.0e-20);
      const double chi3 = chi * chi * chi;
      const double f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
      const double mu_t = rho * nu_tilde * f_v1;
      const double mu_eff = m_mu_inf + mu_t;

      // --- SA quantities for linearized source (frozen) ---
      const dealii::Tensor<1, 2> &grad_rho = sol_gradients[q][0];
      const dealii::Tensor<1, 2> &grad_rho_u = sol_gradients[q][1];
      const dealii::Tensor<1, 2> &grad_rho_v = sol_gradients[q][2];

      const double du_dx = (grad_rho_u[0] - u * grad_rho[0]) / rho_s;
      const double du_dy = (grad_rho_u[1] - u * grad_rho[1]) / rho_s;
      const double dv_dx = (grad_rho_v[0] - v * grad_rho[0]) / rho_s;
      const double dv_dy = (grad_rho_v[1] - v * grad_rho[1]) / rho_s;

      const double omega_mag = std::abs(dv_dx - du_dy);

      // TODO: PLACEHOLDER – wall distance (same as in assemble())
      constexpr double d_wall = 1.0;

      const double f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
      const double S_tilde =
          omega_mag + nu_tilde * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
      const double S_tilde_safe = std::max(S_tilde, 1.0e-20);

      // Linearized SA source:  ∂(P-D)/∂(ρν̃) ≈ (c_b1·S̃ − 2·c_w1·f_w·ν̃/d²) / ρ
      const double r_arg =
          nu_tilde / (S_tilde_safe * kappa_sa * kappa_sa * d_wall * d_wall);
      const double r_sa = std::min(r_arg, 10.0);
      const double g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
      const double g6 = std::pow(g_sa, 6.0);
      const double c_w3_6 = std::pow(c_w3, 6.0);
      const double f_w =
          g_sa * std::pow((1.0 + c_w3_6) / (g6 + c_w3_6), 1.0 / 6.0);

      const double dSource_dRhoNuTilde =
          c_b1 * S_tilde_safe / rho_s -
          2.0 * c_w1 * f_w * nu_tilde / (rho_s * d_wall * d_wall);

      // SA diffusion coefficient (frozen)
      const double diff_coeff = (nu_lam + nu_tilde) / sigma_sa;

      // ==========================================================
      // Assemble into cell_matrix:  J(i,j) = ∂R_i / ∂U_j
      // ==========================================================
      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int ci = m_fe.system_to_component_index(i).first;

        for (unsigned int j = 0; j < dofs_per_cell; ++j) {
          const unsigned int cj = m_fe.system_to_component_index(j).first;

          double val = 0.0;

          // --- (A) Euler flux Jacobian ---
          if (ci < 4 && cj < 4) {
            val += (fe_values.shape_grad(i, q)[0] * A[ci][cj] +
                    fe_values.shape_grad(i, q)[1] * B[ci][cj]) *
                   fe_values.shape_value(j, q);
          }

          // --- (B) Viscous Jacobian (frozen μ_eff, laplacian-like) ---
          //     −∫ μ_eff ∇φ_i · ∇φ_j  δ(ci,cj)   for ci ∈ {1,2,3}
          if (ci >= 1 && ci <= 3 && ci == cj) {
            val -= mu_eff *
                   (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q));
          }

          // --- (C) SA Jacobian (component 4) ---
          if (ci == 4 && cj == 4) {
            // Diffusion: −∫ (1/σ)(ν+ν̃)/ρ · ∇φ_i · ∇φ_j  dΩ
            val -= (diff_coeff / rho_s) *
                   (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q));

            // Linearized source: ∫ φ_i · ∂S/∂(ρν̃) · φ_j  dΩ
            val += fe_values.shape_value(i, q) * dSource_dRhoNuTilde *
                   fe_values.shape_value(j, q);
          }

          cell_matrix(i, j) += val * JxW;
        }
      }
    }

    // ==============================================================
    // Boundary face Jacobian
    // ==============================================================
    for (unsigned int f = 0; f < dealii::GeometryInfo<2>::faces_per_cell; ++f) {
      if (cell->face(f)->at_boundary()) {
        fe_face_values.reinit(cell, f);

        const dealii::types::boundary_id bid = cell->face(f)->boundary_id();

        fe_face_values.get_function_values(m_solution, face_sol_values);
        fe_face_values.get_function_gradients(m_solution, face_sol_gradients);

        if (bid == 0) {
          // --------------------------------------------------------
          // Wall: Jacobian of pressure flux + viscous stress + SA penalty
          // --------------------------------------------------------
          for (unsigned int q = 0; q < n_face_q; ++q) {
            const double rho_w = face_sol_values[q](0);
            const double rho_uw = face_sol_values[q](1);
            const double rho_vw = face_sol_values[q](2);
            const double rho_Ew = face_sol_values[q](3);

            const double rho_sw = std::max(rho_w, 1.0e-12);
            const double uw = rho_uw / rho_sw;
            const double vw = rho_vw / rho_sw;
            const double V2w = uw * uw + vw * vw;

            const dealii::Tensor<1, 2> n = fe_face_values.normal_vector(q);
            const double fJxW = fe_face_values.JxW(q);

            const double gm1 = gamma_gas - 1.0;

            // ∂p/∂U  (p = (γ-1)(ρE - ½ρV²))
            const double dp_dU[4] = {
                0.5 * gm1 * V2w, // ∂p/∂ρ   (at fixed conservative)
                -gm1 * uw,       // ∂p/∂(ρu)
                -gm1 * vw,       // ∂p/∂(ρv)
                gm1              // ∂p/∂(ρE)
            };

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int ci = m_fe.system_to_component_index(i).first;

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int cj = m_fe.system_to_component_index(j).first;

                double val = 0.0;

                // Pressure flux on momentum: −φ_i · ∂p/∂U[cj] · n[dir] · φ_j
                if ((ci == 1 || ci == 2) && cj < 4) {
                  const unsigned int dir = ci - 1;
                  val -= fe_face_values.shape_value(i, q) * dp_dU[cj] * n[dir] *
                         fe_face_values.shape_value(j, q);
                }

                // Viscous stress Jacobian on wall (simplified: frozen μ)
                // −φ_i · ∂(τ·n)/∂(∇U_j) · ∇φ_j  — approximated as
                //  +μ_inf · (∇φ_i · ∇φ_j projected onto normal) for ci==cj ∈
                //  {1,2}
                if (ci >= 1 && ci <= 2 && ci == cj) {
                  val += m_mu_inf *
                         (fe_face_values.shape_grad(i, q) *
                          fe_face_values.shape_grad(j, q)) *
                         fJxW;
                  // note: this contribution has its own fJxW → skip below
                  cell_matrix(i, j) += val;
                  continue;
                }

                // SA penalty: −penalty · φ_i · φ_j  (ci == cj == 4)
                if (ci == 4 && cj == 4) {
                  constexpr double penalty = 1.0e6;
                  val -= penalty * fe_face_values.shape_value(i, q) *
                         fe_face_values.shape_value(j, q);
                }

                cell_matrix(i, j) += val * fJxW;
              }
            }
          }
        } else if (bid == 1) {
          // --------------------------------------------------------
          // Far-field: Jacobian of Lax-Friedrichs flux
          //   ∂H/∂U_int = ½ ∂(F_int·n)/∂U + ½ λ I
          // --------------------------------------------------------
          for (unsigned int q = 0; q < n_face_q; ++q) {
            const double nx = fe_face_values.normal_vector(q)[0];
            const double ny = fe_face_values.normal_vector(q)[1];

            const double rho_i = face_sol_values[q](0);
            const double rho_ui = face_sol_values[q](1);
            const double rho_vi = face_sol_values[q](2);
            const double rho_Ei = face_sol_values[q](3);

            const double rho_si = std::max(rho_i, 1.0e-12);
            const double ui = rho_ui / rho_si;
            const double vi = rho_vi / rho_si;
            const double V2i = ui * ui + vi * vi;
            const double pi = (gamma_gas - 1.0) * (rho_Ei - 0.5 * rho_i * V2i);
            const double Hi = (rho_Ei + pi) / rho_si;
            const double Vni = ui * nx + vi * ny;

            const double ai =
                std::sqrt(gamma_gas * std::max(pi, 1.0e-12) / rho_si);
            const double lambda = std::abs(Vni) + ai;

            const double fJxW = fe_face_values.JxW(q);

            const double gm1 = gamma_gas - 1.0;

            // A_n = A·nx + B·ny  (normal flux Jacobian, 4×4)
            // Computed directly for efficiency
            double An[4][4] = {};
            // Row 0
            An[0][1] = nx;
            An[0][2] = ny;
            // Row 1
            An[1][0] = (0.5 * gm1 * V2i - ui * ui) * nx - ui * vi * ny;
            An[1][1] = (3.0 - gamma_gas) * ui * nx + vi * ny;
            An[1][2] = ui * ny - gm1 * vi * nx;
            An[1][3] = gm1 * nx;
            // Row 2
            An[2][0] = -ui * vi * nx + (0.5 * gm1 * V2i - vi * vi) * ny;
            An[2][1] = vi * nx - gm1 * ui * ny;
            An[2][2] = ui * nx + (3.0 - gamma_gas) * vi * ny;
            An[2][3] = gm1 * ny;
            // Row 3
            An[3][0] = (0.5 * gm1 * V2i - Hi) * Vni;
            An[3][1] = Hi * nx - gm1 * ui * Vni;
            An[3][2] = Hi * ny - gm1 * vi * Vni;
            An[3][3] = gamma_gas * Vni;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int ci = m_fe.system_to_component_index(i).first;

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int cj = m_fe.system_to_component_index(j).first;

                double val = 0.0;

                if (ci < 4 && cj < 4) {
                  // −φ_i · [½ An(ci,cj) + ½λ δ(ci,cj)] · φ_j
                  double dH = 0.5 * An[ci][cj];
                  if (ci == cj)
                    dH += 0.5 * lambda;
                  val -= dH * fe_face_values.shape_value(i, q) *
                         fe_face_values.shape_value(j, q);
                }

                // Component 4 (SA): ∂H_nt/∂(ρν̃)_int ≈ ½ Vn_int/ρ + ½λ
                if (ci == 4 && cj == 4) {
                  const double dH_nt = 0.5 * Vni / rho_si + 0.5 * lambda;
                  val -= dH_nt * fe_face_values.shape_value(i, q) *
                         fe_face_values.shape_value(j, q);
                }

                cell_matrix(i, j) += val * fJxW;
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
            << m_system_matrix.n_nonzero_elements() << " non-zero entries)."
            << std::endl;
}

void CFD_LifeX::solve() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] System not assembled. Call assemble() first.");
  }

  std::cout << "[LifeX] Launching FEM solver..." << std::endl;

  // TODO: Invoke LifeX linear/non-linear solver.

  m_solved = true;
  std::cout << "[LifeX] Solver finished." << std::endl;
}

void CFD_LifeX::output(const std::string &outputDir) {
  if (!m_solved) {
    throw std::runtime_error(
        "[LifeX] No solution available. Call solve() first.");
  }

  std::cout << "[LifeX] Writing results to " << outputDir << std::endl;

  if (!std::filesystem::exists(outputDir)) {
    std::filesystem::create_directories(outputDir);
  }

  // TODO: Export solution in VTK / HDF5 format via LifeX.

  std::cout << "[LifeX] Output complete." << std::endl;
}

// -----------------------------------------------------------------
// Post-processing
// -----------------------------------------------------------------

double CFD_LifeX::computeLiftCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  // TODO: Integrate pressure and viscous forces on the airfoil boundary.
  std::cout << "[LifeX] Computing lift coefficient (stub)." << std::endl;
  return 0.0;
}

double CFD_LifeX::computeDragCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  // TODO: Integrate pressure and viscous forces on the airfoil boundary.
  std::cout << "[LifeX] Computing drag coefficient (stub)." << std::endl;
  return 0.0;
}
