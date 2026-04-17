#include "CFD_LifeX.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <random>
#include <stdexcept>

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

namespace {
constexpr double gamma_gas = 1.4; // ratio of specific heats (air)
constexpr double c_p_air = 1004.5; // specific heat at constant pressure [J/(kg·K)]

bool isEnabled(const std::string &value, const bool default_if_empty = false) {
  if (value.empty()) {
    return default_if_empty;
  }
  return value == "1" || value == "true" || value == "TRUE" ||
         value == "on" || value == "ON" || value == "yes" ||
         value == "YES";
}

// Spalart-Allmaras model constants (SA-neg)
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

CFD_LifeX::CFD_LifeX()
    : CFD("LifeX"),
      m_fe(dealii::FE_Q<2>(1),
           5) // 5 components: [rho, rho*u, rho*v, rho*E, rho*nu_tilde]
      ,
      m_dof_handler(m_triangulation),
      m_unsteady_mode(false),
      m_dt(0.001),       // 1 ms time step
      m_t_ramp(40.0),    // 40-second smooth ramp
      m_t_end(40.0),     // simulate until ramp completes (extend if needed)
      m_ramp_factor(1.0) // 1.0 = full freestream (steady default)
{}

void CFD_LifeX::assemble() {
  validateSetup();
  computeFreestreamState();

  const std::string fd_scheme_str = getParameter("fd_scheme");
  if (!fd_scheme_str.empty()) {
    if (fd_scheme_str == "forward" || fd_scheme_str == "centered" ||
        fd_scheme_str == "analytic" || fd_scheme_str == "analytic_ad") {
      m_fd_scheme = fd_scheme_str;
    } else {
      throw std::runtime_error("[LifeX] Unsupported fd_scheme: " + fd_scheme_str +
                               " (allowed: forward|centered|analytic|analytic_ad)");
    }
  }

  const std::string fallback_str = getParameter("analytic_viscous_fallback_fd");
  const bool analytic_viscous_fallback_enabled =
      fallback_str.empty() || fallback_str == "1" || fallback_str == "true" ||
      fallback_str == "TRUE" || fallback_str == "on" ||
      fallback_str == "ON" || fallback_str == "yes" || fallback_str == "YES";

  if (m_fd_scheme == "analytic" && !analytic_viscous_fallback_enabled) {
    if (m_c_art_visc != 0.0) {
      std::cout << "[LifeX] Strict analytic mode: forcing c_art_visc = 0 for inviscid consistency."
                << std::endl;
      m_c_art_visc = 0.0;
    }
  }

  if (!m_mesh_loaded) {
    dealii::GridIn<2> grid_in;
    grid_in.attach_triangulation(m_triangulation);

    std::string filepath = m_mesh->filepath();
    std::cout << "[LifeX] Loading mesh from: " << filepath << std::endl;

    if (!std::filesystem::exists(filepath)) {
      throw std::runtime_error("[LifeX] Cannot find mesh file: " + filepath);
    }

    std::ifstream mesh_file(filepath);
    if (!mesh_file.is_open()) {
        throw std::runtime_error("[LifeX] Failed to open mesh file: " + filepath);
    }

    grid_in.read_msh(mesh_file);
    mesh_file.close();

    initializeWallPoints();

    m_dof_handler.distribute_dofs(m_fe);

    std::cout << "[LifeX] Mesh loaded: " << m_triangulation.n_active_cells()
              << " active cells, " << m_dof_handler.n_dofs() << " DoFs."
              << std::endl;

    dealii::DynamicSparsityPattern dsp(m_dof_handler.n_dofs(),
                                       m_dof_handler.n_dofs());
    dealii::DoFTools::make_sparsity_pattern(m_dof_handler, dsp);
    m_sparsity_pattern.copy_from(dsp);

    m_system_matrix.reinit(m_sparsity_pattern);

    m_solution.reinit(m_dof_handler.n_dofs());
    m_newton_update.reinit(m_dof_handler.n_dofs());
    m_system_rhs.reinit(m_dof_handler.n_dofs());
    m_solution_old.reinit(m_dof_handler.n_dofs());
    m_mass_diag.reinit(m_dof_handler.n_dofs());

    m_dof_block.assign(m_dof_handler.n_dofs(), 0);
    m_dof_block_comp.resize(m_dof_handler.n_dofs(), 0);
    std::vector<dealii::types::global_dof_index> block_dofs(m_fe.dofs_per_cell);
    for (const auto &cell : m_dof_handler.active_cell_iterators()) {
      cell->get_dof_indices(block_dofs);
      for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
        const unsigned int comp = m_fe.system_to_component_index(i).first;
        m_dof_block[block_dofs[i]] = (comp == 4) ? 1 : 0;
        m_dof_block_comp[block_dofs[i]] = comp;
      }
    }

    // Build a one-time lumped-mass diagonal approximation for PTC.
    // We use average cell area per DoF as robust O(1) scaling.
    double total_area = 0.0;
    for (const auto &cell : m_dof_handler.active_cell_iterators()) {
      total_area += cell->measure();
    }
    const double dofs_count = std::max(1.0, static_cast<double>(m_dof_handler.n_dofs()));
    const double mass_diag_value = std::max(total_area / dofs_count, 1.0e-12);
    for (unsigned int i = 0; i < m_mass_diag.size(); ++i) {
      m_mass_diag(i) = mass_diag_value;
    }

    std::cout << "[LifeX] Linear algebra allocated: "
              << m_sparsity_pattern.n_nonzero_elements()
              << " non-zero entries in system matrix." << std::endl;
    std::cout << "[LifeX] PTC mass diagonal initialized (avg lumped mass = "
              << mass_diag_value << ")." << std::endl;

    const std::string initial_solution_file = getParameter("initial_solution_file");
    if (!initial_solution_file.empty()) {
      std::ifstream init_in(initial_solution_file, std::ios::binary);
      if (!init_in.is_open()) {
        throw std::runtime_error("[LifeX] Failed to open initial_solution_file: " +
                                 initial_solution_file);
      }
      m_solution.block_read(init_in);
      std::cout << "[LifeX] Loaded warm-start solution from: "
                << initial_solution_file
                << "  (L2 norm = " << m_solution.l2_norm() << ")" << std::endl;
    } else {
      // In steady mode, always start from freestream — quiescent state is too
      // far from the asymptotic regime and Newton cannot bridge that gap in
      // one step.
      const bool init_freestream_velocity =
          isEnabled(getParameter("init_freestream_velocity"), false) ||
          isEnabled(getParameter("steady"), false);
      if (init_freestream_velocity) {
        initializeSolutionToFreestream();
      } else {
        initializeSolutionToZero();
      }
    }

    // Option B (alternative): enforce rho*nu_tilde = 0 on wall SA DoFs at init.
    // Keep enabled by default to avoid any non-zero wall SA seed before ramp ends.
    const std::string sa_wall_zero_str = getParameter("sa_init_enforce_wall_zero");
    const bool enforce_sa_wall_zero = sa_wall_zero_str.empty() ||
                                      sa_wall_zero_str == "1" ||
                                      sa_wall_zero_str == "true" ||
                                      sa_wall_zero_str == "TRUE" ||
                                      sa_wall_zero_str == "on" ||
                                      sa_wall_zero_str == "ON" ||
                                      sa_wall_zero_str == "yes" ||
                                      sa_wall_zero_str == "YES";
    if (enforce_sa_wall_zero) {
      const dealii::ComponentMask sa_mask =
          m_fe.component_mask(dealii::FEValuesExtractors::Scalar(4));
      std::set<dealii::types::boundary_id> wall_ids = {m_wall_boundary_id};
      const dealii::IndexSet wall_sa_dofs =
          dealii::DoFTools::extract_boundary_dofs(
              m_dof_handler, sa_mask, wall_ids);

      unsigned int n_zeroed = 0;
      for (const auto i : wall_sa_dofs) {
        m_solution(i) = 0.0;
        ++n_zeroed;
      }
      std::cout << "[LifeX] Init check: enforced rho_nu~=0 on wall SA DoFs = "
                << n_zeroed << std::endl;
    }

    double sa_sq = 0.0;
    for (unsigned int i = 0; i < m_solution.size(); ++i) {
      if (m_dof_block_comp[i] == 4) {
        const double v = m_solution(i);
        sa_sq += v * v;
      }
    }
    std::cout << "[LifeX] Init check: ||rho_nu~||_L2 = " << std::sqrt(sa_sq)
              << std::endl;

    // Keep the previous-time solution consistent before the first residual
    // assembly; otherwise FEValues sees a 0-sized vector and aborts.
    m_solution_old.reinit(m_dof_handler.n_dofs());
    m_solution_old = m_solution;

    m_mesh_loaded = true;
  }

  assembleResidual();

  m_assembled = true;
  std::cout << "[LifeX] Assembly complete." << std::endl;
}

void CFD_LifeX::initializeSolutionToFreestream() {
  std::cout << "[LifeX] Initializing solution to freestream state "
               "(u_inf, v_inf)..." << std::endl;

  // True freestream initialization: include momentum and total energy.
  const double U_inf[5] = {
      m_rho_inf,               // ρ     (freestream density)
      m_rho_inf * m_u_inf,     // ρu
      m_rho_inf * m_v_inf,     // ρv
      m_rho_inf * m_E_inf,     // ρE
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

void CFD_LifeX::assembleResidual() {
  m_system_rhs = 0.0;

  m_collect_farfield_rhoe_probe =
      (m_debug_probes && m_current_newton_iteration == 0);
  if (m_debug_probes && m_current_newton_iteration == 0) {
    m_farfield_inflow_q_count = 0;
    m_farfield_outflow_q_count = 0;
  }
  if (m_collect_farfield_rhoe_probe) {
    m_farfield_rhoe_max_contrib = 0.0;
    m_farfield_rhoe_probe_p_int = 0.0;
    m_farfield_rhoe_probe_rhoE_int = 0.0;
    m_farfield_rhoe_probe_Vn_int = 0.0;
    m_farfield_rhoe_probe_lam = 0.0;
    m_farfield_rhoe_probe_point = dealii::Point<2>();
  }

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
        dealii::update_normal_vectors | dealii::update_JxW_values |
        dealii::update_quadrature_points);
  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  dealii::Vector<double> cell_rhs(dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    cell_rhs = 0;

    assembleResidualOnCell(cell, fe_values, fe_face_values, cell_rhs);

    cell->get_dof_indices(local_dof_indices);
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      m_system_rhs(local_dof_indices[i]) += cell_rhs(i);
  }

  if (m_collect_farfield_rhoe_probe && m_farfield_rhoe_max_contrib > 0.0) {
    std::cout << "[LifeX]   DIAG: Max farfield rhoE contrib: "
              << "step=" << m_current_time_step
              << " newton_iter=" << (m_current_newton_iteration + 1)
              << " x=" << m_farfield_rhoe_probe_point[0]
              << " y=" << m_farfield_rhoe_probe_point[1]
              << " p_int=" << m_farfield_rhoe_probe_p_int
              << " rhoE_int=" << m_farfield_rhoe_probe_rhoE_int
              << " Vn_int=" << m_farfield_rhoe_probe_Vn_int
              << " lam=" << m_farfield_rhoe_probe_lam
              << " contrib=" << m_farfield_rhoe_max_contrib
              << std::endl;
  }

  if (m_debug_probes && m_current_newton_iteration == 0) {
    const unsigned int total_q =
        m_farfield_inflow_q_count + m_farfield_outflow_q_count;
    std::cout << "[LifeX]   DIAG: Farfield q-points: inflow="
              << m_farfield_inflow_q_count
              << " outflow=" << m_farfield_outflow_q_count
              << " total=" << total_q << std::endl;
  }
}

void CFD_LifeX::assembleResidualOnCell(
    const dealii::DoFHandler<2>::active_cell_iterator& cell,
    dealii::FEValues<2>& fe_values,
    dealii::FEFaceValues<2>& fe_face_values,
    dealii::Vector<double>& cell_rhs) {

  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const bool freeze_sa_residual =
      m_steady_mode
          ? (m_current_newton_iteration < m_steady_sa_warmup)
          : (m_ramp_factor < 1.0);
  const unsigned int n_q_points = fe_values.get_quadrature().size();

  std::vector<dealii::Vector<double>> sol_v(
      n_q_points, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> sol_g(
      n_q_points, std::vector<dealii::Tensor<1, 2>>(5));
  std::vector<dealii::Vector<double>> old_v(
      n_q_points, dealii::Vector<double>(5));

  fe_values.get_function_values(m_solution, sol_v);
  fe_values.get_function_gradients(m_solution, sol_g);
  fe_values.get_function_values(m_solution_old, old_v);

  cell_rhs = 0;

  for (unsigned int q = 0; q < n_q_points; ++q) {
    const double rho   = sol_v[q](0);
    const double rho_u = sol_v[q](1);
    const double rho_v = sol_v[q](2);
    const double rho_E = sol_v[q](3);
    const double rho_safe = std::max(rho, 1.0e-12);
    const double u = rho_u / rho_safe;
    const double v = rho_v / rho_safe;
    const double p = std::max(
        (gamma_gas - 1.0) * (rho_E - 0.5 * rho * (u * u + v * v)),
        1.0e-6 * m_p_inf);
    const double JxW = fe_values.JxW(q);

    // Mass term — skipped in steady mode (STEP A)
    if (!m_steady_mode && m_dt > 0.0) {
      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int c = m_fe.system_to_component_index(i).first;
        cell_rhs(i) += fe_values.shape_value(i, q)
                       * (sol_v[q](c) - old_v[q](c)) / m_dt * JxW;
      }
    }

    // Euler fluxes
    const double fx[4] = {rho_u, rho_u*u + p, rho_v*u, u*(rho_E+p)};
    const double fy[4] = {rho_v, rho_u*v, rho_v*v + p, v*(rho_E+p)};
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c < 4)
        cell_rhs(i) += (fe_values.shape_grad(i,q)[0]*fx[c] +
                        fe_values.shape_grad(i,q)[1]*fy[c]) * JxW;
    }

    // Viscous flux
    const auto &gr  = sol_g[q][0];
    const auto &gru = sol_g[q][1];
    const auto &grv = sol_g[q][2];
    const auto &grE = sol_g[q][3];
    const double du_dx = (gru[0] - u*gr[0]) / rho_safe;
    const double du_dy = (gru[1] - u*gr[1]) / rho_safe;
    const double dv_dx = (grv[0] - v*gr[0]) / rho_safe;
    const double dv_dy = (grv[1] - v*gr[1]) / rho_safe;
    const double div_u = du_dx + dv_dy;

    const double nu_tilde = std::max(sol_v[q](4)/rho_safe, 0.0);
    const double nu_lam = m_mu_inf / rho_safe;
    const double chi = nu_tilde / std::max(nu_lam, 1.0e-20);
    const double chi3 = chi*chi*chi;
    const double f_v1 = chi3 / (chi3 + c_v1*c_v1*c_v1);
    const double mu_t = rho * nu_tilde * f_v1;
    const double h_cell = cell->diameter();
    const double V_mag = std::sqrt(u*u + v*v);
    const double c_sound = std::sqrt(std::max(gamma_gas * p / rho_safe, 1.0e-12));
    const double u_ref = std::max(V_mag, m_c_art_floor * c_sound);
    const double mu_num = m_c_art_visc * rho * u_ref * h_cell;
    const double mu_eff = m_mu_inf + mu_t + mu_num;

    const double tau_xx = mu_eff*(2.0*du_dx - (2.0/3.0)*div_u);
    const double tau_yy = mu_eff*(2.0*dv_dy - (2.0/3.0)*div_u);
    const double tau_xy = mu_eff*(du_dy + dv_dx);

    const double R_air = c_p_air*(gamma_gas-1.0)/gamma_gas;
    const double T = p / (rho_safe*R_air);
    const double dp_dx = (gamma_gas-1.0)*(grE[0] - 0.5*(u*u+v*v)*gr[0] - rho*(u*du_dx + v*dv_dx));
    const double dp_dy = (gamma_gas-1.0)*(grE[1] - 0.5*(u*u+v*v)*gr[1] - rho*(u*du_dy + v*dv_dy));
    const double dT_dx = (dp_dx - T*R_air*gr[0]) / (rho_safe*R_air);
    const double dT_dy = (dp_dy - T*R_air*gr[1]) / (rho_safe*R_air);
    const double k_eff = c_p_air*(m_mu_inf/m_Pr + mu_t/m_Pr_t);

    const double vfx[4] = {0.0, tau_xx, tau_xy, u*tau_xx + v*tau_xy + k_eff*dT_dx};
    const double vfy[4] = {0.0, tau_xy, tau_yy, u*tau_xy + v*tau_yy + k_eff*dT_dy};
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c >= 1 && c <= 3)
        cell_rhs(i) -= (fe_values.shape_grad(i,q)[0]*vfx[c] +
                        fe_values.shape_grad(i,q)[1]*vfy[c]) * JxW;
    }

    // SA equation
    const auto &grnt = sol_g[q][4];
    const double dnt_dx = (grnt[0] - nu_tilde*gr[0]) / rho_safe;
    const double dnt_dy = (grnt[1] - nu_tilde*gr[1]) / rho_safe;
    const double omega_mag = std::abs(dv_dx - du_dy);
    const double d_wall = computeDistanceToWall(fe_values.quadrature_point(q));
    const double f_v2 = 1.0 - chi/(1.0 + chi*f_v1);
    const double S_tilde = omega_mag + nu_tilde*f_v2/(kappa_sa*kappa_sa*d_wall*d_wall);
    const double S_safe = std::max(S_tilde, 1.0e-20);
    const double prod = c_b1*S_safe*nu_tilde;
    const double r_arg = nu_tilde/(S_safe*kappa_sa*kappa_sa*d_wall*d_wall);
    const double r_sa = std::min(r_arg, 10.0);
    const double g_sa = r_sa + c_w2*(std::pow(r_sa,6.0) - r_sa);
    const double g6 = std::pow(g_sa,6.0);
    const double cw36 = std::pow(c_w3,6.0);
    const double f_w = g_sa*std::pow((1.0+cw36)/(g6+cw36), 1.0/6.0);
    const double dest = c_w1*f_w*(nu_tilde*nu_tilde)/(d_wall*d_wall);
    const double diff_coeff = (nu_lam + nu_tilde)/sigma_sa;
    const double gntsq = dnt_dx*dnt_dx + dnt_dy*dnt_dy;
    const double cb2s = (c_b2/sigma_sa)*gntsq;
    const double sa_source = (prod - dest + cb2s)*rho;
    const double Vs = std::max(V_mag, 1.0e-12);
    const double tau_SA = 1.0/(2.0*Vs/h_cell + 4.0*diff_coeff/(h_cell*h_cell));
    const double R_SA = u*grnt[0] + v*grnt[1] - sa_source;

    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c == 4) {
        const double rnt_q = sol_v[q](4);
        cell_rhs(i) += (fe_values.shape_grad(i,q)[0]*u*rnt_q +
                        fe_values.shape_grad(i,q)[1]*v*rnt_q) * JxW;
        cell_rhs(i) -= diff_coeff*(fe_values.shape_grad(i,q)[0]*dnt_dx +
                                   fe_values.shape_grad(i,q)[1]*dnt_dy) * JxW;
        cell_rhs(i) += fe_values.shape_value(i,q)*sa_source * JxW;
        const double vgp = u*fe_values.shape_grad(i,q)[0] + v*fe_values.shape_grad(i,q)[1];
        cell_rhs(i) -= m_c_supg_sa*tau_SA*vgp*R_SA * JxW;
      }
    }
  }

  // Brezzi-Pitkaranta pressure stabilization (continuity component only).
  {
    bool near_farfield = false;
    for (unsigned int f = 0; f < cell->n_faces(); ++f) {
      if (cell->face(f)->at_boundary() &&
          cell->face(f)->boundary_id() == m_farfield_boundary_id) {
        near_farfield = true;
        break;
      }
    }

    if (!near_farfield && m_bp_coeff > 0.0) {
      const double h_cell = cell->diameter();
      const double c_sound_ref = std::sqrt(1.4 * m_p_inf / m_rho_inf);
      const double tau_bp = m_bp_coeff * h_cell / c_sound_ref;
      const double gm1 = gamma_gas - 1.0;

      for (unsigned int q = 0; q < n_q_points; ++q) {
        const double rho_q = std::max(sol_v[q](0), 1.0e-12);
        const double u_q = sol_v[q](1) / rho_q;
        const double v_q = sol_v[q](2) / rho_q;

        const double dp_drho = -0.5 * gm1 * (u_q * u_q + v_q * v_q);
        const double dp_drhou = -gm1 * u_q;
        const double dp_drhov = -gm1 * v_q;
        const double dp_drhoE = gm1;

        const dealii::Tensor<1, 2> grad_p =
            dp_drho * sol_g[q][0] + dp_drhou * sol_g[q][1] +
            dp_drhov * sol_g[q][2] + dp_drhoE * sol_g[q][3];

        const double JxW = fe_values.JxW(q);
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          if (m_fe.system_to_component_index(i).first != 0) {
            continue;
          }
          cell_rhs(i) += tau_bp * (grad_p * fe_values.shape_grad(i, q)) * JxW;
        }
      }
    }
  }

  // Boundary faces
  const unsigned int n_fq = fe_face_values.get_quadrature().size();
  std::vector<dealii::Vector<double>> fv(n_fq, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1,2>>> fg(n_fq, std::vector<dealii::Tensor<1,2>>(5));

  for (unsigned int f = 0; f < cell->n_faces(); ++f) {
    if (!cell->face(f)->at_boundary()) continue;
    fe_face_values.reinit(cell, f);
    const auto bid = cell->face(f)->boundary_id();
    fe_face_values.get_function_values(m_solution, fv);
    fe_face_values.get_function_gradients(m_solution, fg);

    if (bid == m_wall_boundary_id) { // Wall
      for (unsigned int q = 0; q < n_fq; ++q) {
        const double rw = std::max(fv[q](0), 1.0e-12);
        const double uw = fv[q](1)/rw, vw = fv[q](2)/rw;
        const double pw = std::max((gamma_gas-1.0)*(fv[q](3) - 0.5*fv[q](0)*(uw*uw+vw*vw)), 1.0e-6*m_p_inf);
        const auto n = fe_face_values.normal_vector(q);
        const double fjw = fe_face_values.JxW(q);
        const double udx = (fg[q][1][0]-uw*fg[q][0][0])/rw;
        const double udy = (fg[q][1][1]-uw*fg[q][0][1])/rw;
        const double vdx = (fg[q][2][0]-vw*fg[q][0][0])/rw;
        const double vdy = (fg[q][2][1]-vw*fg[q][0][1])/rw;
        const double dvu = udx + vdy;
        const double txx = m_mu_inf*(2.0*udx - (2.0/3.0)*dvu);
        const double tyy = m_mu_inf*(2.0*vdy - (2.0/3.0)*dvu);
        const double txy = m_mu_inf*(udy + vdx);
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int c = m_fe.system_to_component_index(i).first;
          if (c == 1)
            cell_rhs(i) -= fe_face_values.shape_value(i,q)*(pw*n[0]-txx*n[0]-txy*n[1])*fjw;
          else if (c == 2)
            cell_rhs(i) -= fe_face_values.shape_value(i,q)*(pw*n[1]-txy*n[0]-tyy*n[1])*fjw;
          else if (c == 4) {
            const double ntw = fv[q](4)/rw;
            cell_rhs(i) -= 1.0e6*fe_face_values.shape_value(i,q)*fv[q](0)*ntw*fjw;
          }
        }
      }
    } else if (bid == m_farfield_boundary_id) { // Far-field
      for (unsigned int q = 0; q < n_fq; ++q) {
        const auto n = fe_face_values.normal_vector(q);
        const double nx = n[0];
        const double ny = n[1];
        if (m_debug_probes && m_current_time_step == 1 &&
            m_current_newton_iteration == 0) {
          const auto xq = fe_face_values.quadrature_point(q);
          const double rx = xq[0] - 0.25;
          const double ry = xq[1] - 0.0;
          const double dot = nx * rx + ny * ry;
          if (dot < 0.0) {
            std::cout << "NORMAL BUG at farfield face: "
                      << "x=" << xq[0] << " y=" << xq[1]
                      << " nx=" << nx << " ny=" << ny
                      << " dot=" << dot << std::endl;
          }
        }
        double ue = (m_farfield_vx > 0.0) ? m_farfield_vx : (m_ramp_factor * m_u_inf);
        double ve = (m_farfield_vx > 0.0) ? 0.0 : (m_ramp_factor * m_v_inf);
        if (m_use_nrbc_kj) {
          const auto xq = fe_face_values.quadrature_point(q);
          const double dx = xq[0] - 0.25;
          const double dy = xq[1] - 0.0;
          const double r2 = std::max(dx * dx + dy * dy, 1.0e-2);
          const double gamma_lag = m_cl_prev * 0.5 * m_V_inf * m_c_ref;
          const double kappa = gamma_lag / (2.0 * std::acos(-1.0));
          ue += -kappa * dy / r2;
          ve +=  kappa * dx / r2;
        }
        const double Ee = m_p_inf/((gamma_gas-1.0)*m_rho_inf) + 0.5*(ue*ue+ve*ve);
        const double Ue[4] = {m_rho_inf, m_rho_inf*ue, m_rho_inf*ve, m_rho_inf*Ee};
        const double Vne = ue*nx + ve*ny;
        const double ri = std::max(fv[q](0), 1.0e-12);
        const double ui = fv[q](1)/ri, vi = fv[q](2)/ri;
        const double pi = std::max((gamma_gas-1.0)*(fv[q](3)-0.5*ri*(ui*ui+vi*vi)), 1.0e-6*m_p_inf);
        const double Vni = ui*nx + vi*ny;
        const double Vn_avg = 0.5 * (Vni + Vne);
        const bool is_inflow = (!m_inflow_outflow_split) || (Vn_avg < 0.0);
        if (m_debug_probes && m_current_newton_iteration == 0) {
          if (is_inflow) {
            ++m_farfield_inflow_q_count;
          } else {
            ++m_farfield_outflow_q_count;
          }
        }
        const double Ui[4] = {fv[q](0), fv[q](1), fv[q](2), fv[q](3)};
        double H[4] = {0.0, 0.0, 0.0, 0.0};
        double lam = 0.0;
        double Vn_bc = Vni;
        bool outflow_internal_flux = false;

        if (!is_inflow) {
          outflow_internal_flux = true;
          H[0] = Ui[0] * Vni;
          H[1] = Ui[1] * Vni + pi * nx;
          H[2] = Ui[2] * Vni + pi * ny;
          H[3] = (Ui[3] + pi) * Vni;
        } else if (m_use_nrbc) {
          const double p_e = m_p_inf;
          const double rho_e = m_rho_inf;
          const double c_e = std::sqrt(std::max(gamma_gas * p_e / rho_e, 1.0e-12));
          const double c_i = std::sqrt(gamma_gas * pi / ri);

          const double Rp = Vni + 2.0 * c_i / (gamma_gas - 1.0);
          const double Rm = Vne - 2.0 * c_e / (gamma_gas - 1.0);

          Vn_bc = 0.5 * (Rp + Rm);
          const double c_bc = 0.25 * (gamma_gas - 1.0) * (Rp - Rm);
          const double c_bc_safe = std::max(c_bc, 1.0e-6 * c_e);

          const double s_e = p_e / std::pow(rho_e, gamma_gas);
          double s_bc = s_e;
          if (m_nrbc_adaptive_entropy) {
            const double s_i = pi / std::pow(ri, gamma_gas);
            const double w_ext = std::min(1.0, std::abs(Vn_bc) / (c_bc_safe + 1.0e-10));
            s_bc = (1.0 - w_ext) * s_i + w_ext * s_e;
            s_bc = std::max(s_bc, 1.0e-18);
          }
          const double arg = (c_bc_safe * c_bc_safe) / (gamma_gas * s_bc);
          const double p_bc = s_bc * std::pow(std::max(arg, 1.0e-18),
                                              gamma_gas / (gamma_gas - 1.0));
          const double rho_bc = gamma_gas * p_bc / (c_bc_safe * c_bc_safe);

          const double u_bc = ui + (Vn_bc - Vni) * nx;
          const double v_bc = vi + (Vn_bc - Vni) * ny;
          const double rhoE_bc = p_bc / (gamma_gas - 1.0) +
                                 0.5 * rho_bc * (u_bc * u_bc + v_bc * v_bc);

          H[0] = rho_bc * Vn_bc;
          H[1] = rho_bc * u_bc * Vn_bc + p_bc * nx;
          H[2] = rho_bc * v_bc * Vn_bc + p_bc * ny;
          H[3] = (rhoE_bc + p_bc) * Vn_bc;

          // NRBC v2: damp only incoming energy waves to limit residual
          // tangential/circulatory contamination without damping outgoing waves.
          if (Vn_bc < 0.0 && m_nrbc_damp_coeff > 0.0) {
            const double lam_ent = std::abs(Vn_bc) + c_bc_safe;
            const double rhoE_target =
                p_e / (gamma_gas - 1.0) +
                0.5 * rho_bc * (ue * ue + ve * ve);
            H[3] -= 0.5 * m_nrbc_damp_coeff * lam_ent * (rhoE_bc - rhoE_target);
          }
        } else {
          const double Fe[4] = {Ue[0]*Vne, Ue[1]*Vne+m_p_inf*nx, Ue[2]*Vne+m_p_inf*ny, (Ue[3]+m_p_inf)*Vne};
          const double Fi[4] = {Ui[0]*Vni, Ui[1]*Vni+pi*nx, Ui[2]*Vni+pi*ny, (Ui[3]+pi)*Vni};
          const double ai = std::sqrt(std::max(gamma_gas*pi/ri, 1.0e-12));
          const double lam_base = std::abs(Vni) + ai;
          const double extra_damp = 2.0;
          const double lam_boost = (m_ramp_factor < 1.0)
                                       ? extra_damp * std::abs(pi - m_p_inf) /
                                             std::max(ri * ai, 1.0e-12)
                                       : 0.0;
          lam = lam_base + lam_boost;
          for (int c = 0; c < 4; ++c) {
            H[c] = 0.5 * (Fi[c] + Fe[c]) - 0.5 * lam * (Ue[c] - Ui[c]);
          }
        }

        const double fjw = fe_face_values.JxW(q);

        if (m_collect_farfield_rhoe_probe) {
          const double contrib = std::abs(H[3]) * fjw;
          if (contrib > m_farfield_rhoe_max_contrib) {
            m_farfield_rhoe_max_contrib = contrib;
            m_farfield_rhoe_probe_p_int = pi;
            m_farfield_rhoe_probe_rhoE_int = Ui[3];
            m_farfield_rhoe_probe_Vn_int = Vni;
            m_farfield_rhoe_probe_lam = lam;
            m_farfield_rhoe_probe_point = fe_face_values.quadrature_point(q);
          }
        }

        double Hnt = 0.0;
        if (outflow_internal_flux) {
          Hnt = fv[q](4) * Vni;
        } else if (m_use_nrbc) {
          const double rhonu_i = std::max(fv[q](4), 0.0);
          const double rhonu_bc = (Vn_bc < 0.0) ? 0.0 : rhonu_i;
          Hnt = rhonu_bc * Vn_bc;
        } else {
          const double nte = std::max(m_ramp_factor*m_nu_tilde_inf, 0.0);
          const double nti = std::max(fv[q](4)/ri, 0.0);
          Hnt = 0.5*(nti*Vni + nte*Vne) - 0.5*lam*(m_rho_inf*nte - ri*nti);
        }

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int c = m_fe.system_to_component_index(i).first;
          if (c < 4)
            cell_rhs(i) -= H[c]*fe_face_values.shape_value(i,q)*fjw;
          else if (c == 4)
            cell_rhs(i) -= Hnt*fe_face_values.shape_value(i,q)*fjw;
        }
      }
    }
  }

  if (freeze_sa_residual) {
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      if (m_fe.system_to_component_index(i).first == 4) {
        cell_rhs(i) = 0.0;
      }
    }
  }
}

void CFD_LifeX::assembleRemainderResidualOnCell(
    const dealii::DoFHandler<2>::active_cell_iterator &cell,
    dealii::FEValues<2> &fe_values,
    dealii::FEFaceValues<2> &fe_face_values,
    const dealii::Vector<double> &state,
    dealii::Vector<double> &cell_rhs) const {
  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const bool freeze_sa_residual =
      m_steady_mode
          ? (m_current_newton_iteration < m_steady_sa_warmup)
          : (m_ramp_factor < 1.0);
  const unsigned int n_q_points = fe_values.get_quadrature().size();

  std::vector<dealii::Vector<double>> sol_v(n_q_points, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> sol_g(
      n_q_points, std::vector<dealii::Tensor<1, 2>>(5));

  fe_values.get_function_values(state, sol_v);
  fe_values.get_function_gradients(state, sol_g);

  // Volume remainder: viscous Navier-Stokes terms + full SA equation terms
  // (SA has no analytic Jacobian block yet, so it stays in FD remainder).
  for (unsigned int q = 0; q < n_q_points; ++q) {
    const double rho = sol_v[q](0);
    const double rho_safe = std::max(rho, 1.0e-12);
    const double rho_u = sol_v[q](1);
    const double rho_v = sol_v[q](2);
    const double rho_E = sol_v[q](3);
    const double u = rho_u / rho_safe;
    const double v = rho_v / rho_safe;

    const auto &gr = sol_g[q][0];
    const auto &gru = sol_g[q][1];
    const auto &grv = sol_g[q][2];
    const auto &grE = sol_g[q][3];

    const double du_dx = (gru[0] - u * gr[0]) / rho_safe;
    const double du_dy = (gru[1] - u * gr[1]) / rho_safe;
    const double dv_dx = (grv[0] - v * gr[0]) / rho_safe;
    const double dv_dy = (grv[1] - v * gr[1]) / rho_safe;
    const double div_u = du_dx + dv_dy;

    const double nu_tilde = std::max(sol_v[q](4) / rho_safe, 0.0);
    const double nu_lam = (rho_safe > 0.0) ? (m_mu_inf / rho_safe) : 0.0;
    const double chi = nu_tilde / std::max(nu_lam, 1.0e-20);
    const double chi3 = chi * chi * chi;
    const double f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
    const double mu_t = rho * nu_tilde * f_v1;
    const double h_cell = cell->diameter();
    const double V_mag = std::sqrt(u * u + v * v);
    const double p = std::max(
        (gamma_gas - 1.0) * (rho_E - 0.5 * rho * (u * u + v * v)),
        1.0e-6 * m_p_inf);
    const double c_sound =
      std::sqrt(std::max(gamma_gas * p / rho_safe, 1.0e-12));
    const double u_ref = std::max(V_mag, m_c_art_floor * c_sound);
    const double mu_num = m_c_art_visc * rho * u_ref * h_cell;
    const double mu_eff = m_mu_inf + mu_t + mu_num;

    const double tau_xx = mu_eff * (2.0 * du_dx - (2.0 / 3.0) * div_u);
    const double tau_yy = mu_eff * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
    const double tau_xy = mu_eff * (du_dy + dv_dx);

    const double R_air = c_p_air * (gamma_gas - 1.0) / gamma_gas;
    const double T = p / (rho_safe * R_air);
    const double dp_dx = (gamma_gas - 1.0) *
                         (grE[0] - 0.5 * (u * u + v * v) * gr[0] -
                          rho * (u * du_dx + v * dv_dx));
    const double dp_dy = (gamma_gas - 1.0) *
                         (grE[1] - 0.5 * (u * u + v * v) * gr[1] -
                          rho * (u * du_dy + v * dv_dy));
    const double dT_dx = (dp_dx - T * R_air * gr[0]) / (rho_safe * R_air);
    const double dT_dy = (dp_dy - T * R_air * gr[1]) / (rho_safe * R_air);
    const double k_eff = c_p_air * (m_mu_inf / m_Pr + mu_t / m_Pr_t);

    const double vfx[4] = {0.0, tau_xx, tau_xy,
                           u * tau_xx + v * tau_xy + k_eff * dT_dx};
    const double vfy[4] = {0.0, tau_xy, tau_yy,
                           u * tau_xy + v * tau_yy + k_eff * dT_dy};

    const double JxW = fe_values.JxW(q);
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c >= 1 && c <= 3) {
        cell_rhs(i) -= (fe_values.shape_grad(i, q)[0] * vfx[c] +
                        fe_values.shape_grad(i, q)[1] * vfy[c]) *
                       JxW;
      }
    }

    // SA equation terms are kept entirely in the FD remainder.
    const auto &grnt = sol_g[q][4];
    const double dnt_dx = (grnt[0] - nu_tilde * gr[0]) / rho_safe;
    const double dnt_dy = (grnt[1] - nu_tilde * gr[1]) / rho_safe;
    const double omega_mag = std::abs(dv_dx - du_dy);
    const double d_wall = computeDistanceToWall(fe_values.quadrature_point(q));
    const double f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
    const double S_tilde = omega_mag + nu_tilde * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
    const double S_safe = std::max(S_tilde, 1.0e-20);
    const double prod = c_b1 * S_safe * nu_tilde;
    const double r_arg = nu_tilde / (S_safe * kappa_sa * kappa_sa * d_wall * d_wall);
    const double r_sa = std::min(r_arg, 10.0);
    const double g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
    const double g6 = std::pow(g_sa, 6.0);
    const double cw36 = std::pow(c_w3, 6.0);
    const double f_w = g_sa * std::pow((1.0 + cw36) / (g6 + cw36), 1.0 / 6.0);
    const double dest = c_w1 * f_w * (nu_tilde * nu_tilde) / (d_wall * d_wall);
    const double diff_coeff = (nu_lam + nu_tilde) / sigma_sa;
    const double gntsq = dnt_dx * dnt_dx + dnt_dy * dnt_dy;
    const double cb2s = (c_b2 / sigma_sa) * gntsq;
    const double sa_source = (prod - dest + cb2s) * rho;
    const double Vs = std::max(V_mag, 1.0e-12);
    const double tau_SA = 1.0 / (2.0 * Vs / h_cell + 4.0 * diff_coeff / (h_cell * h_cell));
    const double R_SA = u * grnt[0] + v * grnt[1] - sa_source;

    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c == 4) {
        const double rnt_q = sol_v[q](4);
        cell_rhs(i) += (fe_values.shape_grad(i, q)[0] * u * rnt_q +
                        fe_values.shape_grad(i, q)[1] * v * rnt_q) *
                       JxW;
        cell_rhs(i) -= diff_coeff *
                       (fe_values.shape_grad(i, q)[0] * dnt_dx +
                        fe_values.shape_grad(i, q)[1] * dnt_dy) *
                       JxW;
        cell_rhs(i) += fe_values.shape_value(i, q) * sa_source * JxW;
        const double vgp = u * fe_values.shape_grad(i, q)[0] + v * fe_values.shape_grad(i, q)[1];
        cell_rhs(i) -= m_c_supg_sa * tau_SA * vgp * R_SA * JxW;
      }
    }
  }

  // Brezzi-Pitkaranta pressure stabilization (continuity component only).
  {
    bool near_farfield = false;
    for (unsigned int f = 0; f < cell->n_faces(); ++f) {
      if (cell->face(f)->at_boundary() &&
          cell->face(f)->boundary_id() == m_farfield_boundary_id) {
        near_farfield = true;
        break;
      }
    }

    if (!near_farfield && m_bp_coeff > 0.0) {
      const double h_cell = cell->diameter();
      const double c_sound_ref = std::sqrt(1.4 * m_p_inf / m_rho_inf);
      const double tau_bp = m_bp_coeff * h_cell / c_sound_ref;
      const double gm1 = gamma_gas - 1.0;

      for (unsigned int q = 0; q < n_q_points; ++q) {
        const double rho_q = std::max(sol_v[q](0), 1.0e-12);
        const double u_q = sol_v[q](1) / rho_q;
        const double v_q = sol_v[q](2) / rho_q;

        const double dp_drho = -0.5 * gm1 * (u_q * u_q + v_q * v_q);
        const double dp_drhou = -gm1 * u_q;
        const double dp_drhov = -gm1 * v_q;
        const double dp_drhoE = gm1;

        const dealii::Tensor<1, 2> grad_p =
            dp_drho * sol_g[q][0] + dp_drhou * sol_g[q][1] +
            dp_drhov * sol_g[q][2] + dp_drhoE * sol_g[q][3];

        const double JxW = fe_values.JxW(q);
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          if (m_fe.system_to_component_index(i).first != 0) {
            continue;
          }
          cell_rhs(i) += tau_bp * (grad_p * fe_values.shape_grad(i, q)) * JxW;
        }
      }
    }
  }

  // Boundary remainder terms: viscous wall stress + SA boundary terms.
  const unsigned int n_fq = fe_face_values.get_quadrature().size();
  std::vector<dealii::Vector<double>> fv(n_fq, dealii::Vector<double>(5));
  std::vector<std::vector<dealii::Tensor<1, 2>>> fg(
      n_fq, std::vector<dealii::Tensor<1, 2>>(5));

  for (unsigned int f = 0; f < cell->n_faces(); ++f) {
    if (!cell->face(f)->at_boundary()) {
      continue;
    }
    fe_face_values.reinit(cell, f);
    const auto bid = cell->face(f)->boundary_id();
    fe_face_values.get_function_values(state, fv);
    fe_face_values.get_function_gradients(state, fg);

    if (bid == m_wall_boundary_id) {
      for (unsigned int q = 0; q < n_fq; ++q) {
        const double rw = std::max(fv[q](0), 1.0e-12);
        const double uw = fv[q](1) / rw;
        const double vw = fv[q](2) / rw;
        const auto n = fe_face_values.normal_vector(q);
        const double fjw = fe_face_values.JxW(q);
        const double udx = (fg[q][1][0] - uw * fg[q][0][0]) / rw;
        const double udy = (fg[q][1][1] - uw * fg[q][0][1]) / rw;
        const double vdx = (fg[q][2][0] - vw * fg[q][0][0]) / rw;
        const double vdy = (fg[q][2][1] - vw * fg[q][0][1]) / rw;
        const double dvu = udx + vdy;
        const double txx = m_mu_inf * (2.0 * udx - (2.0 / 3.0) * dvu);
        const double tyy = m_mu_inf * (2.0 * vdy - (2.0 / 3.0) * dvu);
        const double txy = m_mu_inf * (udy + vdx);

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int c = m_fe.system_to_component_index(i).first;
          if (c == 1) {
            cell_rhs(i) += fe_face_values.shape_value(i, q) *
                           (txx * n[0] + txy * n[1]) * fjw;
          } else if (c == 2) {
            cell_rhs(i) += fe_face_values.shape_value(i, q) *
                           (txy * n[0] + tyy * n[1]) * fjw;
          } else if (c == 4) {
            const double ntw = fv[q](4) / rw;
            cell_rhs(i) -= 1.0e6 * fe_face_values.shape_value(i, q) *
                           fv[q](0) * ntw * fjw;
          }
        }
      }
    } else if (bid == m_farfield_boundary_id) {
      // Keep SA farfield flux in remainder (no analytic SA block yet).
      for (unsigned int q = 0; q < n_fq; ++q) {
        const double nx = fe_face_values.normal_vector(q)[0];
        const double ny = fe_face_values.normal_vector(q)[1];
        const double ue =
          (m_farfield_vx > 0.0) ? m_farfield_vx : (m_ramp_factor * m_u_inf);
        const double ve =
          (m_farfield_vx > 0.0) ? 0.0 : (m_ramp_factor * m_v_inf);
        const double Vne = ue * nx + ve * ny;
        const double ri = std::max(fv[q](0), 1.0e-12);
        const double ui = fv[q](1) / ri;
        const double vi = fv[q](2) / ri;
        const double pi = std::max(
            (gamma_gas - 1.0) * (fv[q](3) - 0.5 * ri * (ui * ui + vi * vi)),
            1.0e-6 * m_p_inf);
        const double Vni = ui * nx + vi * ny;
        const double Vn_avg = 0.5 * (Vni + Vne);
        const bool is_inflow = (!m_inflow_outflow_split) || (Vn_avg < 0.0);
        const double ai = std::sqrt(std::max(gamma_gas * pi / ri, 1.0e-12));
        const double lam = std::abs(Vni) + ai;
        const double nte = std::max(m_ramp_factor * m_nu_tilde_inf, 0.0);
        const double nti = std::max(fv[q](4) / ri, 0.0);
        double Hnt = 0.0;
        if (is_inflow) {
          Hnt = 0.5 * (nti * Vni + nte * Vne) -
                0.5 * lam * (m_rho_inf * nte - ri * nti);
        } else {
          Hnt = fv[q](4) * Vni;
        }
        const double fjw = fe_face_values.JxW(q);

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int c = m_fe.system_to_component_index(i).first;
          if (c == 4) {
            cell_rhs(i) -= Hnt * fe_face_values.shape_value(i, q) * fjw;
          }
        }
      }
    }
  }

  if (freeze_sa_residual) {
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      if (m_fe.system_to_component_index(i).first == 4) {
        cell_rhs(i) = 0.0;
      }
    }
  }
}

void CFD_LifeX::computeFreestreamState() {
  // Base flight conditions (ISA 5000 m), overridable at runtime.
  auto get_double_parameter = [this](const std::string &key,
                                     const double default_value) {
    const std::string value = getParameter(key);
    return value.empty() ? default_value : std::stod(value);
  };

  m_p_inf = get_double_parameter("p_inf", 54000.0);   // [Pa]
  m_rho_inf = get_double_parameter("rho_inf", 0.74);  // [kg/m^3]
  m_c_ref = get_double_parameter("c_ref", 1.0);       // [m]
  const double mach = get_double_parameter("mach", 0.35);

  // Angle of attack
  const std::string alpha_str = getParameter("alpha");
  m_alpha_deg = alpha_str.empty() ? 0.0 : std::stod(alpha_str);
  const double alpha_rad = m_alpha_deg * M_PI / 180.0;

  // Speed of sound and velocity magnitude
  const double a_inf = std::sqrt(gamma_gas * m_p_inf / m_rho_inf);
  m_V_inf = mach * a_inf;

  // Either set viscosity directly, or derive it from target Reynolds.
  const std::string mu_inf_str = getParameter("mu_inf");
  const std::string re_target_str = getParameter("reynolds_target");
  if (!mu_inf_str.empty()) {
    m_mu_inf = std::stod(mu_inf_str);
  } else if (!re_target_str.empty()) {
    const double re_target = std::stod(re_target_str);
    if (re_target <= 0.0) {
      throw std::runtime_error("[LifeX] Invalid reynolds_target: must be > 0.");
    }
    m_mu_inf = (m_rho_inf * m_V_inf * m_c_ref) / re_target;
  }

  if (m_mu_inf < 0.0) {
    throw std::runtime_error("[LifeX] Invalid mu_inf: must be >= 0.");
  }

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
            << "        c_ref = " << m_c_ref << " m" << std::endl
            << "        V_inf = " << m_V_inf << " m/s  (Mach " << mach << ")"
            << std::endl
            << "        u_inf = " << m_u_inf << " m/s" << std::endl
            << "        v_inf = " << m_v_inf << " m/s" << std::endl
            << "        E_inf = " << m_E_inf << " J/kg" << std::endl
            << "        mu_inf= " << m_mu_inf << " Pa·s" << std::endl;

  // Calculate and display the actual Reynolds number
  const double reynolds_num =
      (m_mu_inf > 0.0) ? (m_rho_inf * m_V_inf * m_c_ref) / m_mu_inf
                       : std::numeric_limits<double>::infinity();
  std::cout << "        Re    = " << reynolds_num << std::endl;

  // SA freestream default policy:
  // - Re <= 1000: ν̃_inf = 0 (laminar/low-Re startup policy)
  // - otherwise: ν̃_inf = 3·ν_lam (standard SA practice)
  // CLI override via --nu_tilde_inf=<value> always takes precedence.
  const double nu_inf = m_mu_inf / m_rho_inf;
  const std::string nu_tilde_str = getParameter("nu_tilde_inf");
  if (!nu_tilde_str.empty()) {
      m_nu_tilde_inf = std::stod(nu_tilde_str);
  } else {
      double re_for_sa_policy = std::numeric_limits<double>::infinity();
      if (!re_target_str.empty()) {
        re_for_sa_policy = std::stod(re_target_str);
      } else if (m_mu_inf > 0.0) {
        re_for_sa_policy = (m_rho_inf * m_V_inf * m_c_ref) / m_mu_inf;
      }

      if (re_for_sa_policy <= 1000.0) {
        m_nu_tilde_inf = 0.0;
      } else {
        m_nu_tilde_inf = 3.0 * nu_inf;
      }
  }

  std::cout << "        ν̃_inf = " << m_nu_tilde_inf << " m²/s" << std::endl;
}

void CFD_LifeX::initializeWallPoints() {
  m_wall_points.clear();
  auto point_cmp = [](const dealii::Point<2> &a, const dealii::Point<2> &b) {
    return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
  };
  std::set<dealii::Point<2>, decltype(point_cmp)> unique_points(point_cmp);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    for (unsigned int f = 0; f < cell->n_faces(); ++f) {
        if (cell->face(f)->at_boundary() &&
          cell->face(f)->boundary_id() == m_wall_boundary_id) {
        for (unsigned int v = 0; v < dealii::GeometryInfo<2>::vertices_per_face; ++v) {
          unique_points.insert(cell->face(f)->vertex(v));
        }
      }
    }
  }

  m_wall_points.assign(unique_points.begin(), unique_points.end());
  std::cout << "[LifeX] Cached " << m_wall_points.size() << " wall points for SA distance." << std::endl;
}

double CFD_LifeX::computeMaxCfl() const {
  if (m_dof_handler.n_dofs() == 0) {
    return 0.0;
  }

  dealii::QGauss<2> q_mid(1);
  dealii::FEValues<2> fe_values(m_fe, q_mid, dealii::update_values);
  std::vector<dealii::Vector<double>> cell_sol(1, dealii::Vector<double>(5));

  double max_cfl = 0.0;
  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    fe_values.get_function_values(m_solution, cell_sol);

    const double rho = std::max(cell_sol[0](0), 1.0e-12);
    const double u = cell_sol[0](1) / rho;
    const double v = cell_sol[0](2) / rho;
    const double vel = std::sqrt(u * u + v * v);
    const double h = std::max(cell->diameter(), 1.0e-12);

    const double cfl = vel * m_dt / h;
    if (cfl > max_cfl) {
      max_cfl = cfl;
    }
  }
  return max_cfl;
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

void CFD_LifeX::assembleLinearized() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] Cannot linearize before assembly. Call assemble() first.");
  }

  if (m_fd_scheme == "analytic" || m_fd_scheme == "analytic_ad") {
    assembleAnalyticConvectiveJacobian();
    return;
  }

  const double frozen_ramp = m_ramp_factor;

  const bool use_forward_fd = (m_fd_scheme == "forward");
  std::cout << "[LifeX] Assembling linearized system ("
            << (use_forward_fd ? "Forward FD" : "Centered FD")
            << ")..." << std::endl;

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

  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

  // FD perturbation scaling (component-aware)
  const double fd_component_floor[5] = {
      std::max(m_rho_inf, 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_u_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_v_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_E_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_nu_tilde_inf), 1.0e-6), 1.0e-12)};

  auto fd_delta = [&](const unsigned int comp, const double value) {
    const double magnitude = std::max(std::abs(value), fd_component_floor[comp]);
    return std::max(m_fd_eps * magnitude, 1.0e-14);
  };

  dealii::Vector<double> cell_rhs_plus(dofs_per_cell);
  dealii::Vector<double> cell_rhs_minus(dofs_per_cell);
  dealii::Vector<double> cell_rhs_base(dofs_per_cell);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    cell->get_dof_indices(local_dof_indices);
    cell_matrix = 0;

    // Compute base residual once per cell for forward-FD mode.
    if (use_forward_fd) {
      cell_rhs_base = 0;
      assembleResidualOnCell(cell, fe_values, fe_face_values, cell_rhs_base);
    }

    // Column-wise FD: perturb each local DoF in the global vector.
    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
      const auto gj = local_dof_indices[j];
      const unsigned int cj = m_fe.system_to_component_index(j).first;
      const double eps = fd_delta(cj, m_solution(gj));

      if (use_forward_fd) {
        // Forward FD: J_ij = (R_i(u + eps e_j) - R_i(u)) / eps
        m_ramp_factor = frozen_ramp;
        m_solution(gj) += eps;
        cell_rhs_plus = 0;
        assembleResidualOnCell(cell, fe_values, fe_face_values, cell_rhs_plus);
        m_solution(gj) -= eps;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          cell_matrix(i, j) = (cell_rhs_plus(i) - cell_rhs_base(i)) / eps;
        }
      } else {
        // Centered FD: J_ij = (R_i(u + eps e_j) - R_i(u - eps e_j)) / (2 eps)
        m_ramp_factor = frozen_ramp;
        m_solution(gj) += eps;
        cell_rhs_plus = 0;
        assembleResidualOnCell(cell, fe_values, fe_face_values, cell_rhs_plus);

        m_ramp_factor = frozen_ramp;
        m_solution(gj) -= 2.0 * eps;
        cell_rhs_minus = 0;
        assembleResidualOnCell(cell, fe_values, fe_face_values, cell_rhs_minus);

        m_solution(gj) += eps;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          cell_matrix(i, j) = (cell_rhs_plus(i) - cell_rhs_minus(i)) / (2.0 * eps);
        }
      }
    }

    // Scatter local → global
    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      for (unsigned int j = 0; j < dofs_per_cell; ++j)
        m_system_matrix.add(local_dof_indices[i], local_dof_indices[j],
                            cell_matrix(i, j));
  }

  m_ramp_factor = frozen_ramp;

  std::cout << "[LifeX] Linearized assembly complete ("
            << m_system_matrix.n_nonzero_elements()
            << " non-zero entries)." << std::endl;
}

void CFD_LifeX::assembleAnalyticConvectiveJacobian() {
  std::cout << "[LifeX] Assembling linearized system (Analytic convective skeleton)..."
            << std::endl;

  const double frozen_ramp = m_ramp_factor;

  const std::string fallback_str = getParameter("analytic_viscous_fallback_fd");
  const bool enable_viscous_fd_fallback =
      fallback_str.empty() || fallback_str == "1" || fallback_str == "true" ||
      fallback_str == "TRUE" || fallback_str == "on" ||
      fallback_str == "ON" || fallback_str == "yes" || fallback_str == "YES";

  // Keep fail-fast behavior explicit while documenting intended split:
  // convective terms analytic (all conservative variables including rho_E),
  // viscous terms optionally handled by a temporary FD fallback.
  std::cout << "[LifeX]   analytic_viscous_fallback_fd = "
            << (enable_viscous_fd_fallback ? "on" : "off") << std::endl;

  if (enable_viscous_fd_fallback) {
    std::cout << "[LifeX]   Temporary fallback active: assembling mixed Jacobian "
                 "J = J_conv_analytic + J_remainder_FD."
              << std::endl;
  }

  if (!enable_viscous_fd_fallback && m_mu_inf > 1.0e-14) {
    throw std::runtime_error(
        "[LifeX] fd_scheme=analytic (without fallback) currently supports inviscid smoke tests only. "
        "Set mu_inf=0 (Euler-mode) or enable analytic_viscous_fallback_fd=1.");
  }

  // First tranche: analytic Jacobian for conservative convective terms (rho, rho_u, rho_v, rho_E)
  // plus implicit mass term. Viscous/source Jacobian terms are intentionally excluded.
  m_system_matrix = 0.0;

  dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
    dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);
  dealii::FEValues<2> fe_values(m_fe, quadrature_formula,
                                dealii::update_values |
                                    dealii::update_gradients |
                                    dealii::update_JxW_values);
    dealii::FEFaceValues<2> fe_face_values(
      m_fe, face_quadrature_formula,
      dealii::update_values | dealii::update_normal_vectors |
        dealii::update_JxW_values |
        dealii::update_quadrature_points);

  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const unsigned int n_q_points = quadrature_formula.size();
  const unsigned int n_fq_points = face_quadrature_formula.size();

  dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);
  std::vector<dealii::Vector<double>> sol_v(n_q_points, dealii::Vector<double>(5));
  std::vector<dealii::Vector<double>> face_v(n_fq_points, dealii::Vector<double>(5));

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    fe_values.reinit(cell);
    fe_values.get_function_values(m_solution, sol_v);
    cell->get_dof_indices(local_dof_indices);
    cell_matrix = 0.0;

    for (unsigned int q = 0; q < n_q_points; ++q) {
      const double rho = std::max(sol_v[q](0), 1.0e-12);
      const double mx = sol_v[q](1);
      const double my = sol_v[q](2);
      const double E = sol_v[q](3);
      const double u = mx / rho;
      const double v = my / rho;
      const double q2 = u * u + v * v;

      const double p_floor = 1.0e-6 * m_p_inf;
      const double p_raw = (gamma_gas - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho);
      const bool pressure_active = (p_raw > p_floor);
      const double p = pressure_active ? p_raw : p_floor;

      double dp_drho = 0.0;
      double dp_dmx = 0.0;
      double dp_dmy = 0.0;
      double dp_dE = 0.0;
      if (pressure_active) {
        dp_drho = 0.5 * (gamma_gas - 1.0) * q2;
        dp_dmx = -(gamma_gas - 1.0) * u;
        dp_dmy = -(gamma_gas - 1.0) * v;
        dp_dE = (gamma_gas - 1.0);
      }

      double A[4][4] = {{0.0}};
      double B[4][4] = {{0.0}};

      // dF/dU (x-direction convective Jacobian)
      A[0][0] = 0.0;               A[0][1] = 1.0;          A[0][2] = 0.0;          A[0][3] = 0.0;
      A[1][0] = -u * u + dp_drho;  A[1][1] = 2.0 * u + dp_dmx; A[1][2] = dp_dmy;    A[1][3] = dp_dE;
      A[2][0] = -u * v;            A[2][1] = v;            A[2][2] = u;            A[2][3] = 0.0;
      const double H = E + p;
      A[3][0] = -(u / rho) * H + u * dp_drho;
      A[3][1] = (H / rho) + u * dp_dmx;
      A[3][2] = u * dp_dmy;
      A[3][3] = u * (1.0 + dp_dE);

      // dG/dU (y-direction convective Jacobian)
      B[0][0] = 0.0;               B[0][1] = 0.0;          B[0][2] = 1.0;          B[0][3] = 0.0;
      B[1][0] = -u * v;            B[1][1] = v;            B[1][2] = u;            B[1][3] = 0.0;
      B[2][0] = -v * v + dp_drho;  B[2][1] = dp_dmx;       B[2][2] = 2.0 * v + dp_dmy; B[2][3] = dp_dE;
      B[3][0] = -(v / rho) * H + v * dp_drho;
      B[3][1] = v * dp_dmx;
      B[3][2] = (H / rho) + v * dp_dmy;
      B[3][3] = v * (1.0 + dp_dE);

      const double JxW = fe_values.JxW(q);

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        const unsigned int ci = m_fe.system_to_component_index(i).first;
        const double phi_i = fe_values.shape_value(i, q);
        const auto grad_i = fe_values.shape_grad(i, q);

        for (unsigned int j = 0; j < dofs_per_cell; ++j) {
          const unsigned int cj = m_fe.system_to_component_index(j).first;
          const double phi_j = fe_values.shape_value(j, q);

          // Implicit mass term: d/dU [(U - U_old)/dt]
          if (m_dt > 0.0 && ci == cj) {
            cell_matrix(i, j) += (phi_i * phi_j / m_dt) * JxW;
          }

          // Convective analytic contribution for conservative block only.
          if (ci < 4 && cj < 4) {
            cell_matrix(i, j) +=
                (grad_i[0] * A[ci][cj] + grad_i[1] * B[ci][cj]) * phi_j * JxW;
          }
        }
      }
    }

      // Conservative convective boundary Jacobian contributions (Euler-mode strict analytic).
      for (unsigned int f = 0; f < cell->n_faces(); ++f) {
        if (!cell->face(f)->at_boundary()) {
          continue;
        }

        fe_face_values.reinit(cell, f);
        fe_face_values.get_function_values(m_solution, face_v);
        const auto bid = cell->face(f)->boundary_id();

        if (bid == m_wall_boundary_id) {
          // Slip-wall Euler contribution: momentum receives pressure traction only.
          for (unsigned int q = 0; q < n_fq_points; ++q) {
            const double rho = std::max(face_v[q](0), 1.0e-12);
            const double mx = face_v[q](1);
            const double my = face_v[q](2);
            const double E = face_v[q](3);
            const double u = mx / rho;
            const double v = my / rho;
            const double q2 = u * u + v * v;

            const double p_floor = 1.0e-6 * m_p_inf;
            const double p_raw =
                (gamma_gas - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho);
            const bool pressure_active = (p_raw > p_floor);

            double dp[4] = {0.0, 0.0, 0.0, 0.0};
            if (pressure_active) {
              dp[0] = 0.5 * (gamma_gas - 1.0) * q2;
              dp[1] = -(gamma_gas - 1.0) * u;
              dp[2] = -(gamma_gas - 1.0) * v;
              dp[3] = (gamma_gas - 1.0);
            }

            const auto n = fe_face_values.normal_vector(q);
            const double JxW = fe_face_values.JxW(q);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int ci = m_fe.system_to_component_index(i).first;
              if (ci != 1 && ci != 2) {
                continue;
              }
              const double phi_i = fe_face_values.shape_value(i, q);
              const double normal_comp = (ci == 1) ? n[0] : n[1];

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int cj = m_fe.system_to_component_index(j).first;
                if (cj >= 4) {
                  continue;
                }
                const double phi_j = fe_face_values.shape_value(j, q);
                cell_matrix(i, j) += -phi_i * normal_comp * dp[cj] * phi_j * JxW;
              }
            }
          }
        } else if (bid == m_farfield_boundary_id) {
          // Farfield flux Jacobian:
          // - LLF mode: analytic linearization with frozen LLF speed.
          // - NRBC mode: centered FD only on boundary flux (interior remains analytic).
          for (unsigned int q = 0; q < n_fq_points; ++q) {
            const double rho = std::max(face_v[q](0), 1.0e-12);
            const double mx = face_v[q](1);
            const double my = face_v[q](2);
            const double E = face_v[q](3);
            const double u = mx / rho;
            const double v = my / rho;
            const double q2 = u * u + v * v;

            const double p_floor = 1.0e-6 * m_p_inf;
            const double p_raw =
                (gamma_gas - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho);
            const bool pressure_active = (p_raw > p_floor);
            const double p = pressure_active ? p_raw : p_floor;

            double dp_drho = 0.0;
            double dp_dmx = 0.0;
            double dp_dmy = 0.0;
            double dp_dE = 0.0;
            if (pressure_active) {
              dp_drho = 0.5 * (gamma_gas - 1.0) * q2;
              dp_dmx = -(gamma_gas - 1.0) * u;
              dp_dmy = -(gamma_gas - 1.0) * v;
              dp_dE = (gamma_gas - 1.0);
            }

            double A[4][4] = {{0.0}};
            double B[4][4] = {{0.0}};
            const double Htot = E + p;

            A[0][1] = 1.0;
            A[1][0] = -u * u + dp_drho;
            A[1][1] = 2.0 * u + dp_dmx;
            A[1][2] = dp_dmy;
            A[1][3] = dp_dE;
            A[2][0] = -u * v;
            A[2][1] = v;
            A[2][2] = u;
            A[3][0] = -(u / rho) * Htot + u * dp_drho;
            A[3][1] = (Htot / rho) + u * dp_dmx;
            A[3][2] = u * dp_dmy;
            A[3][3] = u * (1.0 + dp_dE);

            B[0][2] = 1.0;
            B[1][0] = -u * v;
            B[1][1] = v;
            B[1][2] = u;
            B[2][0] = -v * v + dp_drho;
            B[2][1] = dp_dmx;
            B[2][2] = 2.0 * v + dp_dmy;
            B[2][3] = dp_dE;
            B[3][0] = -(v / rho) * Htot + v * dp_drho;
            B[3][1] = v * dp_dmx;
            B[3][2] = (Htot / rho) + v * dp_dmy;
            B[3][3] = v * (1.0 + dp_dE);

            const auto n = fe_face_values.normal_vector(q);
            const double JxW = fe_face_values.JxW(q);
            double ue =
              (m_farfield_vx > 0.0) ? m_farfield_vx : (m_ramp_factor * m_u_inf);
            double ve =
              (m_farfield_vx > 0.0) ? 0.0 : (m_ramp_factor * m_v_inf);
            if (m_use_nrbc_kj) {
              const auto xq = fe_face_values.quadrature_point(q);
              const double dx = xq[0] - 0.25;
              const double dy = xq[1] - 0.0;
              const double r2 = std::max(dx * dx + dy * dy, 1.0e-2);
              const double gamma_lag = m_cl_prev * 0.5 * m_V_inf * m_c_ref;
              const double kappa = gamma_lag / (2.0 * std::acos(-1.0));
              ue += -kappa * dy / r2;
              ve +=  kappa * dx / r2;
            }
            const double Vni = u * n[0] + v * n[1];
            const double Vne = ue * n[0] + ve * n[1];
            const double Vn_avg = 0.5 * (Vni + Vne);
            const bool is_inflow = (!m_inflow_outflow_split) || (Vn_avg < 0.0);

            if (m_use_nrbc) {
              if (!is_inflow) {
                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  const unsigned int ci = m_fe.system_to_component_index(i).first;
                  if (ci >= 4) {
                    continue;
                  }
                  const double phi_i = fe_face_values.shape_value(i, q);

                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int cj = m_fe.system_to_component_index(j).first;
                    if (cj >= 4) {
                      continue;
                    }
                    const double phi_j = fe_face_values.shape_value(j, q);
                    const double dH = n[0] * A[ci][cj] + n[1] * B[ci][cj];
                    cell_matrix(i, j) += -phi_i * dH * phi_j * JxW;
                  }
                }
                continue;
              }

              const double p_e = m_p_inf;
              const double rho_e = m_rho_inf;
              const double c_e = std::sqrt(std::max(gamma_gas * p_e / rho_e, 1.0e-12));

              const std::array<double, 4> U0{{face_v[q](0), face_v[q](1), face_v[q](2), face_v[q](3)}};

              auto nrbc_flux = [&](const std::array<double, 4> &Uin) {
                std::array<double, 4> F{{0.0, 0.0, 0.0, 0.0}};
                const double rho_i = std::max(Uin[0], 1.0e-12);
                const double u_i = Uin[1] / rho_i;
                const double v_i = Uin[2] / rho_i;
                const double p_i = std::max((gamma_gas - 1.0) *
                                                (Uin[3] - 0.5 * rho_i * (u_i * u_i + v_i * v_i)),
                                            1.0e-6 * m_p_inf);
                const double c_i = std::sqrt(std::max(gamma_gas * p_i / rho_i, 1.0e-12));
                const double Vn_i = u_i * n[0] + v_i * n[1];

                const double Rp = Vn_i + 2.0 * c_i / (gamma_gas - 1.0);
                const double Rm = Vne - 2.0 * c_e / (gamma_gas - 1.0);

                const double Vn_bc = 0.5 * (Rp + Rm);
                const double c_bc = 0.25 * (gamma_gas - 1.0) * (Rp - Rm);
                const double c_bc_safe = std::max(c_bc, 1.0e-6 * c_e);

                const double s_e = p_e / std::pow(rho_e, gamma_gas);
                double s_bc = s_e;
                if (m_nrbc_adaptive_entropy) {
                  const double s_i = p_i / std::pow(rho_i, gamma_gas);
                  const double w_ext = std::min(1.0, std::abs(Vn_bc) / (c_bc_safe + 1.0e-10));
                  s_bc = (1.0 - w_ext) * s_i + w_ext * s_e;
                  s_bc = std::max(s_bc, 1.0e-18);
                }
                const double arg = (c_bc_safe * c_bc_safe) / (gamma_gas * s_bc);
                const double p_bc = s_bc * std::pow(std::max(arg, 1.0e-18),
                                                    gamma_gas / (gamma_gas - 1.0));
                const double rho_bc = gamma_gas * p_bc / (c_bc_safe * c_bc_safe);
                const double u_bc = u_i + (Vn_bc - Vn_i) * n[0];
                const double v_bc = v_i + (Vn_bc - Vn_i) * n[1];
                const double rhoE_bc = p_bc / (gamma_gas - 1.0) +
                                       0.5 * rho_bc * (u_bc * u_bc + v_bc * v_bc);

                F[0] = rho_bc * Vn_bc;
                F[1] = rho_bc * u_bc * Vn_bc + p_bc * n[0];
                F[2] = rho_bc * v_bc * Vn_bc + p_bc * n[1];
                F[3] = (rhoE_bc + p_bc) * Vn_bc;

                if (Vn_bc < 0.0 && m_nrbc_damp_coeff > 0.0) {
                  const double lam_ent = std::abs(Vn_bc) + c_bc_safe;
                  const double rhoE_target =
                      p_e / (gamma_gas - 1.0) +
                      0.5 * rho_bc * (ue * ue + ve * ve);
                  F[3] -= 0.5 * m_nrbc_damp_coeff * lam_ent *
                          (rhoE_bc - rhoE_target);
                }
                return F;
              };

              const std::array<double, 4> fd_floor{{
                  std::max(m_rho_inf, 1.0e-6),
                  std::max(m_rho_inf * std::max(std::abs(m_u_inf), 1.0), 1.0e-6),
                  std::max(m_rho_inf * std::max(std::abs(m_v_inf), 1.0), 1.0e-6),
                  std::max(m_rho_inf * std::max(std::abs(m_E_inf), 1.0), 1.0e-6)}};

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int ci = m_fe.system_to_component_index(i).first;
                if (ci >= 4) {
                  continue;
                }
                const double phi_i = fe_face_values.shape_value(i, q);

                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int cj = m_fe.system_to_component_index(j).first;
                  if (cj >= 4) {
                    continue;
                  }

                  const double phi_j = fe_face_values.shape_value(j, q);
                  const double mag = std::max(std::abs(U0[cj]), fd_floor[cj]);
                  const double eps = std::max(m_fd_eps * mag, 1.0e-14);

                  std::array<double, 4> Up = U0;
                  std::array<double, 4> Um = U0;
                  Up[cj] += eps;
                  Um[cj] -= eps;

                  const auto Fp = nrbc_flux(Up);
                  const auto Fm = nrbc_flux(Um);
                  const double dH = (Fp[ci] - Fm[ci]) / (2.0 * eps);

                  cell_matrix(i, j) += -phi_i * dH * phi_j * JxW;
                }
              }
              continue;
            }

            const double ai = std::sqrt(std::max(gamma_gas * p / rho, 1.0e-12));
            const double lam_base = std::abs(Vni) + ai;
            const double extra_damp = 2.0;
            const double lam_boost = (m_ramp_factor < 1.0)
                         ? extra_damp * std::abs(p - m_p_inf) /
                           std::max(rho * ai, 1.0e-12)
                         : 0.0;
            const double lam = lam_base + lam_boost; // frozen in this linearization

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int ci = m_fe.system_to_component_index(i).first;
              if (ci >= 4) {
                continue;
              }
              const double phi_i = fe_face_values.shape_value(i, q);

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int cj = m_fe.system_to_component_index(j).first;
                if (cj >= 4) {
                  continue;
                }
                const double phi_j = fe_face_values.shape_value(j, q);
                double dH = 0.0;
                if (!is_inflow) {
                  dH = n[0] * A[ci][cj] + n[1] * B[ci][cj];
                } else {
                  dH = 0.5 * (n[0] * A[ci][cj] + n[1] * B[ci][cj]) +
                       0.5 * lam * ((ci == cj) ? 1.0 : 0.0);
                }
                cell_matrix(i, j) += -phi_i * dH * phi_j * JxW;
              }
            }
          }
        }
      }

    for (unsigned int i = 0; i < dofs_per_cell; ++i)
      for (unsigned int j = 0; j < dofs_per_cell; ++j)
        m_system_matrix.add(local_dof_indices[i], local_dof_indices[j],
                            cell_matrix(i, j));
  }

  std::cout << "[LifeX] Analytic convective assembly complete ("
            << m_system_matrix.n_nonzero_elements()
            << " non-zero entries)." << std::endl;

  if (m_fd_scheme == "analytic_ad") {
#ifdef DEAL_II_WITH_TRILINOS
    std::cout << "[LifeX] Assembling AD Remainder Jacobian..." << std::endl;
    dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
    dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);
    dealii::FEValues<2> fe_values(m_fe, quadrature_formula, dealii::update_values | dealii::update_gradients | dealii::update_JxW_values | dealii::update_quadrature_points);
    dealii::FEFaceValues<2> fe_face_values(m_fe, face_quadrature_formula, dealii::update_values | dealii::update_gradients | dealii::update_normal_vectors | dealii::update_JxW_values);

    const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
    dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

    for (const auto &cell : m_dof_handler.active_cell_iterators()) {
      fe_values.reinit(cell);
      cell_matrix = 0.0;
      assembleRemainderJacobianSacado(cell, fe_values, fe_face_values, m_solution, cell_matrix);

      cell->get_dof_indices(local_dof_indices);
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        for (unsigned int j = 0; j < dofs_per_cell; ++j)
          m_system_matrix.add(local_dof_indices[i], local_dof_indices[j], cell_matrix(i, j));
    }
    std::cout << "[LifeX] AD Remainder assembly complete (mixed Jacobian ready, "
              << m_system_matrix.n_nonzero_elements() << " non-zero entries)." << std::endl;
#else
    throw std::runtime_error("[LifeX] analytic_ad requested but Sacado (Trilinos) is not compiled!");
#endif
  } else if (enable_viscous_fd_fallback) {
    dealii::QGauss<2> quadrature_formula(m_fe.degree + 1);
    dealii::QGauss<1> face_quadrature_formula(m_fe.degree + 1);

    std::string remainder_fd_scheme = getParameter("remainder_fd_scheme");
    if (remainder_fd_scheme.empty()) {
      remainder_fd_scheme = "forward";
    }
    if (remainder_fd_scheme != "forward" && remainder_fd_scheme != "centered") {
      throw std::runtime_error("[LifeX] Unsupported remainder_fd_scheme: " +
                               remainder_fd_scheme +
                               " (allowed: forward|centered)");
    }
    const bool use_centered_remainder_fd = (remainder_fd_scheme == "centered");
    std::cout << "[LifeX]   remainder_fd_scheme = " << remainder_fd_scheme
              << std::endl;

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
    dealii::FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

    const double fd_component_floor[5] = {
        std::max(m_rho_inf, 1.0e-6),
        std::max(m_rho_inf * std::max(std::abs(m_u_inf), 1.0), 1.0e-6),
        std::max(m_rho_inf * std::max(std::abs(m_v_inf), 1.0), 1.0e-6),
        std::max(m_rho_inf * std::max(std::abs(m_E_inf), 1.0), 1.0e-6),
        std::max(m_rho_inf * std::max(std::abs(m_nu_tilde_inf), 1.0e-6), 1.0e-12)};

    auto fd_delta = [&](const unsigned int comp, const double value) {
      const double magnitude = std::max(std::abs(value), fd_component_floor[comp]);
      return std::max(m_fd_eps * magnitude, 1.0e-14);
    };

    dealii::Vector<double> cell_rhs_plus(dofs_per_cell);
    dealii::Vector<double> cell_rhs_minus(dofs_per_cell);
    dealii::Vector<double> cell_rhs_base(dofs_per_cell);

    for (const auto &cell : m_dof_handler.active_cell_iterators()) {
      fe_values.reinit(cell);
      cell->get_dof_indices(local_dof_indices);
      cell_matrix = 0.0;

      cell_rhs_base = 0.0;
      assembleRemainderResidualOnCell(cell, fe_values, fe_face_values,
                                      m_solution, cell_rhs_base);

      for (unsigned int j = 0; j < dofs_per_cell; ++j) {
        const auto gj = local_dof_indices[j];
        const unsigned int cj = m_fe.system_to_component_index(j).first;
        const double eps = fd_delta(cj, m_solution(gj));

        if (use_centered_remainder_fd) {
          m_ramp_factor = frozen_ramp;
          m_solution(gj) += eps;
          cell_rhs_plus = 0.0;
          assembleRemainderResidualOnCell(cell, fe_values, fe_face_values,
                                          m_solution, cell_rhs_plus);

          m_ramp_factor = frozen_ramp;
          m_solution(gj) -= 2.0 * eps;
          cell_rhs_minus = 0.0;
          assembleRemainderResidualOnCell(cell, fe_values, fe_face_values,
                                          m_solution, cell_rhs_minus);

          m_solution(gj) += eps;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            cell_matrix(i, j) =
                (cell_rhs_plus(i) - cell_rhs_minus(i)) / (2.0 * eps);
          }
        } else {
          m_ramp_factor = frozen_ramp;
          m_solution(gj) += eps;
          cell_rhs_plus = 0.0;
          assembleRemainderResidualOnCell(cell, fe_values, fe_face_values,
                                          m_solution, cell_rhs_plus);
          m_solution(gj) -= eps;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            cell_matrix(i, j) = (cell_rhs_plus(i) - cell_rhs_base(i)) / eps;
          }
        }
      }

      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        for (unsigned int j = 0; j < dofs_per_cell; ++j)
          m_system_matrix.add(local_dof_indices[i], local_dof_indices[j],
                              cell_matrix(i, j));
    }

    std::cout << "[LifeX] Remainder FD assembly complete (mixed Jacobian ready, "
              << m_system_matrix.n_nonzero_elements()
              << " non-zero entries)." << std::endl;
  }

  m_ramp_factor = frozen_ramp;
}

void CFD_LifeX::initializeResidualReference(const dealii::Vector<double>& R0) const {
  std::array<double, 5> sq{{0.0, 0.0, 0.0, 0.0, 0.0}};
  std::vector<dealii::types::global_dof_index> dofs(m_fe.dofs_per_cell);
  for (const auto& cell : m_dof_handler.active_cell_iterators()) {
    cell->get_dof_indices(dofs);
    for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      const double v = R0(dofs[i]);
      sq[c] += v * v;
    }
  }

  // Physical floors prevent division by zero on near-quiescent components.
  // Use freestream conservative variables, mirroring fd_component_floor.
  const double rho_ref  = std::max(m_rho_inf, 1.0);
  const double mom_ref  = std::max(m_rho_inf * std::sqrt(m_u_inf*m_u_inf + m_v_inf*m_v_inf), 1.0);
  const double ene_ref  = std::max(m_rho_inf * std::abs(m_E_inf), 1.0);
  const double sa_ref   = std::max(m_rho_inf * std::max(m_nu_tilde_inf, 1.0e-6), 1.0e-6);
  const std::array<double, 5> floor = {{rho_ref, mom_ref, mom_ref, ene_ref, sa_ref}};

  for (int c = 0; c < 5; ++c)
    m_residual_ref[c] = std::max(std::sqrt(sq[c]), floor[c]);
  m_residual_ref_initialized = true;

  std::cout << "[LifeX]   DIAG: residual_ref initialized: "
            << "rho="    << m_residual_ref[0]
            << "  rho_u=" << m_residual_ref[1]
            << "  rho_v=" << m_residual_ref[2]
            << "  rho_E=" << m_residual_ref[3]
            << "  rho_nu~=" << m_residual_ref[4] << std::endl;
}

double CFD_LifeX::componentScaledNorm(const dealii::Vector<double>& R) const {
  if (!m_use_scaled_norm || !m_residual_ref_initialized)
    return R.l2_norm();

  std::array<double, 5> sq{{0.0, 0.0, 0.0, 0.0, 0.0}};
  std::vector<dealii::types::global_dof_index> dofs(m_fe.dofs_per_cell);
  for (const auto& cell : m_dof_handler.active_cell_iterators()) {
    cell->get_dof_indices(dofs);
    for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      const double v = R(dofs[i]);
      sq[c] += v * v;
    }
  }
  double acc = 0.0;
  for (int c = 0; c < 5; ++c) {
    const double ref = std::max(m_residual_ref[c], 1.0e-30);
    acc += sq[c] / (ref * ref);
  }
  return std::sqrt(acc / 5.0);
}

void CFD_LifeX::printResidualLocalization(const dealii::Vector<double> &R,
                                          const std::string &label) const {
  std::vector<unsigned char> dof_tag(m_dof_handler.n_dofs(), 0u);
  std::vector<dealii::types::global_dof_index> local_dofs(m_fe.dofs_per_cell);

  for (const auto &cell : m_dof_handler.active_cell_iterators()) {
    bool on_wall = false;
    bool on_farfield = false;
    for (unsigned int f = 0; f < cell->n_faces(); ++f) {
      if (!cell->face(f)->at_boundary()) {
        continue;
      }
      const auto bid = cell->face(f)->boundary_id();
      if (bid == m_wall_boundary_id) {
        on_wall = true;
      } else if (bid == m_farfield_boundary_id) {
        on_farfield = true;
      }
    }

    cell->get_dof_indices(local_dofs);
    for (const auto gi : local_dofs) {
      if (on_wall) {
        dof_tag[gi] |= 0x1;
      }
      if (on_farfield) {
        dof_tag[gi] |= 0x2;
      }
    }
  }

  double sq_interior = 0.0;
  double sq_wall = 0.0;
  double sq_farfield = 0.0;
  double sq_overlap = 0.0;
  std::array<double, 5> sq_wall_block{{0.0, 0.0, 0.0, 0.0, 0.0}};
  std::array<double, 5> sq_farfield_block{{0.0, 0.0, 0.0, 0.0, 0.0}};
  for (unsigned int i = 0; i < R.size(); ++i) {
    const double v = R(i);
    const double vv = v * v;
    const unsigned char tag = dof_tag[i];
    if (tag == 0u) {
      sq_interior += vv;
    } else if (tag == 0x1u) {
      sq_wall += vv;
      const unsigned int comp = m_dof_block_comp[i];
      if (comp < sq_wall_block.size()) {
        sq_wall_block[comp] += vv;
      }
    } else if (tag == 0x2u) {
      sq_farfield += vv;
      const unsigned int comp = m_dof_block_comp[i];
      if (comp < sq_farfield_block.size()) {
        sq_farfield_block[comp] += vv;
      }
    } else {
      sq_overlap += vv;
    }
  }

  std::cout << "[LifeX]   DIAG: " << label
            << " residual localization L2: interior=" << std::sqrt(sq_interior)
            << " wall=" << std::sqrt(sq_wall)
            << " farfield=" << std::sqrt(sq_farfield)
            << " overlap=" << std::sqrt(sq_overlap)
            << std::endl;

  static const char *block_name[5] = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu~"};
  for (unsigned int b = 0; b < sq_wall_block.size(); ++b) {
    std::cout << "[LifeX]   DIAG: " << label
              << " wall block " << block_name[b]
              << " L2=" << std::sqrt(sq_wall_block[b])
              << std::endl;
  }

  for (unsigned int b = 0; b < sq_farfield_block.size(); ++b) {
    std::cout << "[LifeX]   DIAG: " << label
              << " farfield block " << block_name[b]
              << " L2=" << std::sqrt(sq_farfield_block[b])
              << std::endl;
  }
}

void CFD_LifeX::runJacobianConsistencyCheck() {
  const double frozen_ramp = m_ramp_factor;
  const dealii::Vector<double> R0 = m_system_rhs;

  dealii::Vector<double> dU(m_solution.size());
  const double fd_component_floor[5] = {
      std::max(m_rho_inf, 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_u_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_v_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_E_inf), 1.0), 1.0e-6),
      std::max(m_rho_inf * std::max(std::abs(m_nu_tilde_inf), 1.0e-6), 1.0e-12)};

  std::mt19937 rng(1337u);
  std::uniform_real_distribution<double> dist(-0.5, 0.5);
  for (unsigned int i = 0; i < dU.size(); ++i) {
    const unsigned int c = m_dof_block_comp[i];
    const double mag = std::max(std::abs(m_solution(i)), fd_component_floor[c]);
    dU(i) = 1.0e-4 * mag * dist(rng);
  }

  dealii::Vector<double> JdU(m_solution.size());
  m_system_matrix.vmult(JdU, dU);

  const dealii::Vector<double> solution_backup = m_solution;
  const dealii::Vector<double> rhs_backup = m_system_rhs;

  m_ramp_factor = frozen_ramp;
  m_solution = solution_backup;
  m_solution += dU;
  assembleResidual();
  const dealii::Vector<double> R_pert = m_system_rhs;

  dealii::Vector<double> dR = R_pert;
  dR -= R0;
  dealii::Vector<double> diff = dR;
  diff -= JdU;

  const double dR_norm = dR.l2_norm();
  const double JdU_norm = JdU.l2_norm();
  const double diff_norm = diff.l2_norm();
  const double ratio_J = diff_norm / std::max(JdU_norm, 1.0e-30);
  const double ratio_dR = diff_norm / std::max(dR_norm, 1.0e-30);

  std::cout << "[LifeX]   Jacobian consistency check:" << std::endl
            << "[LifeX]     |R(U+dU)-R(U)| = " << dR_norm << std::endl
            << "[LifeX]     |J*dU|        = " << JdU_norm << std::endl
            << "[LifeX]     |diff|        = " << diff_norm << std::endl
            << "[LifeX]     ratio_diff_J  = " << ratio_J << std::endl
            << "[LifeX]     ratio_diff_dR = " << ratio_dR << std::endl;

  m_ramp_factor = frozen_ramp;
  m_solution = solution_backup;
  m_system_rhs = rhs_backup;
  m_assembled = true;
}

void CFD_LifeX::initializeVariableScaling() {
  const double V = std::sqrt(m_u_inf * m_u_inf + m_v_inf * m_v_inf);
  const double nu_lam = (m_rho_inf > 0.0) ? (m_mu_inf / m_rho_inf) : 1.0;
  const double ref[5] = {
      m_rho_inf,                                                // ~0.74
      m_rho_inf * std::max(V, 1.0),                             // ~83
      m_rho_inf * std::max(V, 1.0),                             // ~83
      m_rho_inf * std::max(std::abs(m_E_inf), 1.0),             // ~140,000
      std::max(m_rho_inf * std::max(m_nu_tilde_inf, nu_lam), 1.0e-3)
  };
  for (int c = 0; c < 5; ++c)
    m_var_scale_nominal[c] = 1.0 / ref[c];
  m_var_scale = m_var_scale_nominal;
  m_var_scale_initialized = true;

  std::cout << "[LifeX]   DIAG: variable scaling D = [";
  for (int c = 0; c < 5; ++c)
    std::cout << (c ? ", " : "") << m_var_scale[c];
  std::cout << "]" << std::endl;
}

void CFD_LifeX::applySymmetricScaling() {
  for (unsigned int row = 0; row < m_system_matrix.m(); ++row) {
    const double Di = m_var_scale[m_dof_block_comp[row]];
    for (auto it = m_system_matrix.begin(row); it != m_system_matrix.end(row); ++it) {
      const double Dj = m_var_scale[m_dof_block_comp[it->column()]];
      it->value() *= Di * Dj;
    }
    m_system_rhs(row) *= Di;
  }
}

void CFD_LifeX::unscaleNewtonUpdate() {
  for (unsigned int i = 0; i < m_newton_update.size(); ++i)
    m_newton_update(i) *= m_var_scale[m_dof_block_comp[i]];
}

void CFD_LifeX::solve() {
  if (!m_assembled) {
    throw std::runtime_error(
        "[LifeX] System not assembled. Call assemble() first.");
  }

  const std::string max_iter_str = getParameter("newton_max_iter");
  if (!max_iter_str.empty())
    m_max_newton_iterations = static_cast<unsigned int>(std::stoi(max_iter_str));

  const std::string tol_str = getParameter("newton_tol");
  if (!tol_str.empty()) m_newton_tolerance = std::stod(tol_str);

  const std::string abs_tol_str = getParameter("newton_abs_tol");
  if (!abs_tol_str.empty()) m_newton_abs_tolerance = std::stod(abs_tol_str);

  const std::string upd_tol_str = getParameter("newton_update_tol");
  if (!upd_tol_str.empty()) m_newton_update_tolerance = std::stod(upd_tol_str);

  const std::string armijo_c_str = getParameter("armijo_c");
  if (!armijo_c_str.empty()) m_armijo_c = std::stod(armijo_c_str);

  const std::string scaled_norm_str = getParameter("newton_scaled_norm");
  if (!scaled_norm_str.empty()) {
    m_use_scaled_norm = (scaled_norm_str == "1" || scaled_norm_str == "true" ||
                         scaled_norm_str == "TRUE" || scaled_norm_str == "on" ||
                         scaled_norm_str == "ON" || scaled_norm_str == "yes" ||
                         scaled_norm_str == "YES");
  }

  const std::string fd_eps_str = getParameter("fd_eps");
  if (!fd_eps_str.empty()) m_fd_eps = std::stod(fd_eps_str);

  const std::string fd_scheme_str = getParameter("fd_scheme");
  if (!fd_scheme_str.empty()) {
    if (fd_scheme_str == "forward" || fd_scheme_str == "centered" ||
        fd_scheme_str == "analytic" || fd_scheme_str == "analytic_ad") {
      m_fd_scheme = fd_scheme_str;
    } else {
      throw std::runtime_error("[LifeX] Unsupported fd_scheme: " + fd_scheme_str +
                               " (allowed: forward|centered|analytic|analytic_ad)");
    }
  }

  const std::string debug_probes_str = getParameter("debug_probes");
  if (!debug_probes_str.empty()) {
    m_debug_probes = (debug_probes_str == "1" || debug_probes_str == "true" ||
                      debug_probes_str == "TRUE" || debug_probes_str == "on" ||
                      debug_probes_str == "ON" || debug_probes_str == "yes" ||
                      debug_probes_str == "YES");
  }

  const std::string check_jacobian_str = getParameter("check_jacobian");
  if (!check_jacobian_str.empty()) {
    m_check_jacobian = (check_jacobian_str == "1" || check_jacobian_str == "true" ||
                        check_jacobian_str == "TRUE" || check_jacobian_str == "on" ||
                        check_jacobian_str == "ON" || check_jacobian_str == "yes" ||
                        check_jacobian_str == "YES");
  }

  const std::string export_newton_iters_str = getParameter("export_newton_iters");
  if (!export_newton_iters_str.empty()) {
    m_export_newton_iters = (export_newton_iters_str == "1" ||
                             export_newton_iters_str == "true" ||
                             export_newton_iters_str == "TRUE" ||
                             export_newton_iters_str == "on" ||
                             export_newton_iters_str == "ON" ||
                             export_newton_iters_str == "yes" ||
                             export_newton_iters_str == "YES");
  }

  const std::string export_step_start_str =
      getParameter("export_newton_step_start");
  if (!export_step_start_str.empty()) {
    m_export_newton_step_start =
        static_cast<unsigned int>(std::max(0, std::stoi(export_step_start_str)));
  }

  const std::string export_step_end_str = getParameter("export_newton_step_end");
  if (!export_step_end_str.empty()) {
    m_export_newton_step_end =
        static_cast<unsigned int>(std::max(0, std::stoi(export_step_end_str)));
  }

  if (m_export_newton_step_start > m_export_newton_step_end) {
    std::swap(m_export_newton_step_start, m_export_newton_step_end);
  }

  const std::string c_art_floor_str = getParameter("c_art_floor");
  if (!c_art_floor_str.empty()) {
    m_c_art_floor = std::max(0.0, std::stod(c_art_floor_str));
  }

  const std::string bp_coeff_str = getParameter("bp_coeff");
  if (!bp_coeff_str.empty()) {
    m_bp_coeff = std::max(0.0, std::stod(bp_coeff_str));
  }

  const std::string segregated_solver_str = getParameter("segregated_solver");
  if (!segregated_solver_str.empty()) {
    m_segregated_solver = (segregated_solver_str == "1" ||
                           segregated_solver_str == "true" ||
                           segregated_solver_str == "TRUE" ||
                           segregated_solver_str == "on" ||
                           segregated_solver_str == "ON" ||
                           segregated_solver_str == "yes" ||
                           segregated_solver_str == "YES");
  }

  m_newton_advance_on_fail = (getParameter("newton_advance_on_fail") == "1");

  const std::string unsteady_mode_str = getParameter("unsteady_mode");
  if (!unsteady_mode_str.empty()) {
    const std::string normalized = unsteady_mode_str;
    m_unsteady_mode = (normalized == "1" || normalized == "true" ||
                       normalized == "TRUE" || normalized == "on" ||
                       normalized == "ON" || normalized == "yes" ||
                       normalized == "YES");
  } else {
    m_unsteady_mode = true;
  }

  const std::string dt_str = getParameter("time_dt");
  if (!dt_str.empty()) m_dt = std::stod(dt_str);

  const std::string use_ptc_str = getParameter("use_ptc");
  if (!use_ptc_str.empty()) {
    m_use_ptc = (use_ptc_str == "1" || use_ptc_str == "true" ||
                 use_ptc_str == "TRUE" || use_ptc_str == "on" ||
                 use_ptc_str == "ON" || use_ptc_str == "yes" ||
                 use_ptc_str == "YES");
  }

  const std::string ptc_tau0_str = getParameter("ptc_tau0");
  if (!ptc_tau0_str.empty()) m_ptc_tau0 = std::stod(ptc_tau0_str);

  const std::string ptc_ser_exp_str = getParameter("ptc_ser_exp");
  if (!ptc_ser_exp_str.empty()) m_ptc_ser_exp = std::stod(ptc_ser_exp_str);

  const std::string ptc_tau_E_factor_str = getParameter("ptc_tau_E_factor");
  if (!ptc_tau_E_factor_str.empty()) {
    m_ptc_tau_E_factor = std::max(1.0, std::stod(ptc_tau_E_factor_str));
  }

  const std::string ptc_adaptive_str = getParameter("ptc_adaptive");
  if (!ptc_adaptive_str.empty() && ptc_adaptive_str != "0") m_ptc_adaptive = true;

  const std::string ptc_component_scale_str = getParameter("ptc_component_scale");
  if (!ptc_component_scale_str.empty() && ptc_component_scale_str != "0") m_ptc_component_scale = true;

  const std::string ptc_tau_min_str = getParameter("ptc_tau_min");
  if (!ptc_tau_min_str.empty()) m_ptc_tau_min = std::max(1.0e-12, std::stod(ptc_tau_min_str));

  const std::string use_nrbc_str = getParameter("use_nrbc");
  if (!use_nrbc_str.empty()) {
    m_use_nrbc = (use_nrbc_str == "1" || use_nrbc_str == "true" ||
                  use_nrbc_str == "TRUE" || use_nrbc_str == "on" ||
                  use_nrbc_str == "ON" || use_nrbc_str == "yes" ||
                  use_nrbc_str == "YES");
  }

  const std::string nrbc_damp_coeff_str = getParameter("nrbc_damp_coeff");
  if (!nrbc_damp_coeff_str.empty()) {
    m_nrbc_damp_coeff = std::max(0.0, std::stod(nrbc_damp_coeff_str));
  }

  const std::string nrbc_adaptive_entropy_str =
      getParameter("nrbc_adaptive_entropy");
  if (!nrbc_adaptive_entropy_str.empty()) {
    m_nrbc_adaptive_entropy =
        (nrbc_adaptive_entropy_str == "1" ||
         nrbc_adaptive_entropy_str == "true" ||
         nrbc_adaptive_entropy_str == "TRUE" ||
         nrbc_adaptive_entropy_str == "on" ||
         nrbc_adaptive_entropy_str == "ON" ||
         nrbc_adaptive_entropy_str == "yes" ||
         nrbc_adaptive_entropy_str == "YES");
  }

  const std::string use_nrbc_kj_str = getParameter("use_nrbc_kj");
  if (!use_nrbc_kj_str.empty()) {
    m_use_nrbc_kj = (use_nrbc_kj_str == "1" || use_nrbc_kj_str == "true" ||
                     use_nrbc_kj_str == "TRUE" || use_nrbc_kj_str == "on" ||
                     use_nrbc_kj_str == "ON" || use_nrbc_kj_str == "yes" ||
                     use_nrbc_kj_str == "YES");
  }

  const std::string inflow_outflow_split_str =
      getParameter("inflow_outflow_split");
  if (!inflow_outflow_split_str.empty()) {
    m_inflow_outflow_split =
        (inflow_outflow_split_str == "1" ||
         inflow_outflow_split_str == "true" ||
         inflow_outflow_split_str == "TRUE" ||
         inflow_outflow_split_str == "on" ||
         inflow_outflow_split_str == "ON" ||
         inflow_outflow_split_str == "yes" ||
         inflow_outflow_split_str == "YES");
  }

  const std::string farfield_vx_str = getParameter("farfield_vx");
  if (!farfield_vx_str.empty()) {
    m_farfield_vx = std::stod(farfield_vx_str);
  }

  const std::string adaptive_scaling_str = getParameter("adaptive_scaling");
  if (!adaptive_scaling_str.empty()) {
    m_use_adaptive_scaling = (adaptive_scaling_str == "1" ||
                              adaptive_scaling_str == "true" ||
                              adaptive_scaling_str == "TRUE" ||
                              adaptive_scaling_str == "on" ||
                              adaptive_scaling_str == "ON" ||
                              adaptive_scaling_str == "yes" ||
                              adaptive_scaling_str == "YES");
  }

  const std::string adaptive_retries_str = getParameter("adaptive_scaling_retries");
  if (!adaptive_retries_str.empty()) {
    m_adaptive_scaling_retries =
        static_cast<unsigned int>(std::max(0, std::stoi(adaptive_retries_str)));
  }

  const std::string adaptive_eps_str = getParameter("adaptive_scaling_eps");
  if (!adaptive_eps_str.empty()) {
    m_adaptive_scaling_eps = std::max(1.0e-30, std::stod(adaptive_eps_str));
  }

  const std::string t_end_str = getParameter("time_end");
  if (!t_end_str.empty()) m_t_end = std::stod(t_end_str);

  const std::string t_ramp_str = getParameter("time_ramp");
  if (!t_ramp_str.empty()) m_t_ramp = std::stod(t_ramp_str);

  // ── Steady-state mode (STEP A) ──────────────────────────────────
  // When enabled, the mass term (U-U_old)/dt is skipped in assembleResidualOnCell
  // (guarded by !m_steady_mode) and the unsteady outer loop runs a single
  // "time step" with Newton + PTC + SER as the stabilizer for R(U)=0.
  const std::string steady_str = getParameter("steady");
  if (!steady_str.empty()) {
    m_steady_mode = (steady_str == "1" || steady_str == "true" ||
                     steady_str == "TRUE" || steady_str == "on" ||
                     steady_str == "ON" || steady_str == "yes" ||
                     steady_str == "YES");
  }
  const std::string steady_tau0_str = getParameter("steady_tau0");
  if (!steady_tau0_str.empty()) m_steady_tau0 = std::stod(steady_tau0_str);
  const std::string steady_ser_exp_str = getParameter("steady_ser_exp");
  if (!steady_ser_exp_str.empty()) m_steady_ser_exp = std::stod(steady_ser_exp_str);
  const std::string steady_max_iter_str = getParameter("steady_max_iter");
  if (!steady_max_iter_str.empty()) m_steady_max_iter = std::max(1, std::stoi(steady_max_iter_str));
  const std::string steady_rel_tol_str = getParameter("steady_rel_tol");
  if (!steady_rel_tol_str.empty()) m_steady_rel_tol = std::stod(steady_rel_tol_str);
  const std::string steady_abs_tol_str = getParameter("steady_abs_tol");
  if (!steady_abs_tol_str.empty()) m_steady_abs_tol = std::stod(steady_abs_tol_str);
  const std::string steady_sa_warmup_str = getParameter("steady_sa_warmup");
  if (!steady_sa_warmup_str.empty()) m_steady_sa_warmup = std::max(0, std::stoi(steady_sa_warmup_str));

  if (m_steady_mode) {
    // Remap the time-stepping params so the existing outer loop runs one
    // "step" with up to steady_max_iter Newton iterations. The mass term is
    // already guarded by !m_steady_mode in assembleResidualOnCell, so the
    // actual residual is R_steady(U) regardless of m_dt.
    m_dt         = 1.0;
    m_t_end      = 1.0;
    m_t_ramp     = 0.0;      // disable ramp — farfield uses full freestream
    m_ramp_factor = 1.0;
    m_max_newton_iterations = static_cast<unsigned int>(m_steady_max_iter);
    m_newton_tolerance       = m_steady_rel_tol;
    m_newton_abs_tolerance   = m_steady_abs_tol;
    m_use_ptc     = true;
    m_ptc_tau0    = m_steady_tau0;
    m_ptc_ser_exp = m_steady_ser_exp;
    // If Newton fails in steady mode, halving dt is a no-op (mass term is off),
    // so use the advance-with-warning policy to avoid an infinite dt-halving loop.
    m_newton_advance_on_fail = true;

    std::cout << "[LifeX] Steady mode ENABLED. Configuration remapped:" << std::endl
              << "        steady_tau0     = " << m_steady_tau0 << std::endl
              << "        steady_ser_exp  = " << m_steady_ser_exp << std::endl
              << "        steady_max_iter = " << m_steady_max_iter << std::endl
              << "        steady_rel_tol  = " << m_steady_rel_tol << std::endl
              << "        steady_abs_tol  = " << m_steady_abs_tol << std::endl
              << "        steady_sa_warmup= " << m_steady_sa_warmup << std::endl;
  }

  const std::string wall_bid_str = getParameter("wall_boundary_id");
  if (!wall_bid_str.empty()) {
    m_wall_boundary_id = static_cast<unsigned int>(std::stoul(wall_bid_str));
  }

  const std::string farfield_bid_str = getParameter("farfield_boundary_id");
  if (!farfield_bid_str.empty()) {
    m_farfield_boundary_id = static_cast<unsigned int>(std::stoul(farfield_bid_str));
  }

  if (m_wall_boundary_id == m_farfield_boundary_id) {
    throw std::runtime_error("[LifeX] wall_boundary_id and farfield_boundary_id must be different.");
  }

  if (m_dt <= 0.0) {
    throw std::runtime_error("[LifeX] Invalid time_dt: must be > 0.");
  }
  if (m_t_end <= 0.0) {
    throw std::runtime_error("[LifeX] Invalid time_end: must be > 0.");
  }

  // How often to write VTU output
  const std::string out_freq_str = getParameter("output_freq");
  const unsigned int output_freq = out_freq_str.empty() ? 10
                                   : static_cast<unsigned int>(std::stoi(out_freq_str));

  const std::string force_csv_str = getParameter("force_csv");
  const std::string force_csv_file = force_csv_str.empty() ? "aero_coefficients.csv"
                                                            : force_csv_str;

  const std::string outputDir = getParameter("output_dir").empty()
                                ? "output" : getParameter("output_dir");

  if (!std::filesystem::exists(outputDir))
    std::filesystem::create_directories(outputDir);

  if (!m_unsteady_mode) {
    std::cout << "[LifeX] WARNING: unsteady_mode=false requested. "
              << "This solver now advances with physical time stepping." << std::endl;
  }

  const unsigned int n_steps = static_cast<unsigned int>(std::ceil(m_t_end / m_dt));
  double current_time = 0.0;

  std::cout << "[LifeX] Starting unsteady simulation:" << std::endl
            << "        dt        = " << m_dt << " s" << std::endl
            << "        t_end     = " << m_t_end << " s" << std::endl
            << "        t_ramp    = " << m_t_ramp << " s" << std::endl
            << "        n_steps   = " << n_steps << std::endl
            << "        fd_eps    = " << m_fd_eps << std::endl
            << "        fd_scheme = " << m_fd_scheme << std::endl
            << "        newton_rel_tol = " << m_newton_tolerance << std::endl
            << "        newton_abs_tol = " << m_newton_abs_tolerance << std::endl
            << "        newton_upd_tol = " << m_newton_update_tolerance << std::endl
            << "        armijo_c       = " << m_armijo_c << std::endl
            << "        scaled_norm    = " << (m_use_scaled_norm ? "on" : "off") << std::endl
            << "        debug_probes   = " << (m_debug_probes ? "on" : "off") << std::endl
            << "        check_jacobian = " << (m_check_jacobian ? "on" : "off") << std::endl
            << "        export_newton  = " << (m_export_newton_iters ? "on" : "off")
            << " [" << m_export_newton_step_start << ", "
            << m_export_newton_step_end << "]" << std::endl
            << "        c_art_floor    = " << m_c_art_floor << std::endl
            << "        bp_coeff       = " << m_bp_coeff << std::endl
            << "        segregated     = " << (m_segregated_solver ? "on" : "off") << std::endl
            << "        use_ptc        = " << (m_use_ptc ? "on" : "off") << std::endl
            << "        ptc_tau0       = " << m_ptc_tau0 << std::endl
            << "        ptc_ser_exp    = " << m_ptc_ser_exp << std::endl
            << "        ptc_tau_E_factor = " << m_ptc_tau_E_factor << std::endl
            << "        ptc_adaptive     = " << (m_ptc_adaptive ? "YES" : "NO") << std::endl
            << "        ptc_component_scale= " << (m_ptc_component_scale ? "YES" : "NO") << std::endl
            << "        ptc_tau_min      = " << m_ptc_tau_min << std::endl
            << "        use_nrbc       = " << (m_use_nrbc ? "on" : "off") << std::endl
            << "        nrbc_damp_coeff= " << m_nrbc_damp_coeff << std::endl
            << "        nrbc_adapt_s   = "
            << (m_nrbc_adaptive_entropy ? "on" : "off") << std::endl
            << "        use_nrbc_kj    = " << (m_use_nrbc_kj ? "on" : "off") << std::endl
            << "        inout_split    = "
            << (m_inflow_outflow_split ? "on" : "off") << std::endl
            << "        farfield_vx    = " << m_farfield_vx << std::endl
            << "        adaptive_scaling = "
            << (m_use_adaptive_scaling ? "on" : "off") << std::endl
            << "        adaptive_retries = " << m_adaptive_scaling_retries << std::endl
            << "        adaptive_eps     = " << m_adaptive_scaling_eps << std::endl
            << "        wall_bid  = " << m_wall_boundary_id << std::endl
            << "        far_bid   = " << m_farfield_boundary_id << std::endl
            << "        output_N  = " << output_freq << std::endl
            << "        force_csv = " << (outputDir + "/" + force_csv_file)
            << std::endl;

  std::ofstream force_csv(outputDir + "/" + force_csv_file, std::ios::out);
  if (!force_csv.is_open()) {
    throw std::runtime_error("[LifeX] Failed to open aerodynamic CSV output file.");
  }
  force_csv << "step,time,CL,CD,newton_iterations,converged\n";

  auto is_critical_export_step = [&](const unsigned int step) {
    return (step >= m_export_newton_step_start &&
            step <= m_export_newton_step_end);
  };

  struct VelocityPostprocessor : public dealii::DataPostprocessorVector<2> {
    VelocityPostprocessor()
        : dealii::DataPostprocessorVector<2>("velocity",
                                             dealii::update_values) {}

    void evaluate_vector_field(
        const dealii::DataPostprocessorInputs::Vector<2> &inputs,
        std::vector<dealii::Vector<double>> &computed_quantities)
        const override {
      for (unsigned int q = 0; q < inputs.solution_values.size(); ++q) {
        const double rho = std::max(inputs.solution_values[q][0], 1.0e-12);
        computed_quantities[q][0] = inputs.solution_values[q][1] / rho;
        computed_quantities[q][1] = inputs.solution_values[q][2] / rho;
      }
    }
  };

  auto write_state_vtu = [&](const std::string &vtu_path) {
    dealii::DataOut<2> data_out;
    data_out.attach_dof_handler(m_dof_handler);

    std::vector<std::string> solution_names = {
        "rho", "rho_u", "rho_v", "rho_E", "rho_nu_tilde"};
    std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
        interpretation(5,
                       dealii::DataComponentInterpretation::component_is_scalar);

    data_out.add_data_vector(m_solution, solution_names,
                             dealii::DataOut<2>::type_dof_data, interpretation);
    VelocityPostprocessor vel_post;
    data_out.add_data_vector(m_solution, vel_post);

    dealii::Vector<double> density_v(m_triangulation.n_active_cells());
    dealii::Vector<double> vx_v(m_triangulation.n_active_cells());
    dealii::Vector<double> vy_v(m_triangulation.n_active_cells());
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
      const double uc = csol[0](1) / rho_c;
      const double vc = csol[0](2) / rho_c;
      const double rhoEc = csol[0](3);
      const double pc =
          (gamma_gas - 1.0) * (rhoEc - 0.5 * rho_c * (uc * uc + vc * vc));
      const double Vc = std::sqrt(uc * uc + vc * vc);
      const double ac = std::sqrt(gamma_gas * std::max(pc, 1.0e-12) / rho_c);

      density_v(cidx) = rho_c;
      vx_v(cidx) = uc;
      vy_v(cidx) = vc;
      pressure_v(cidx) = pc;
      vel_mag_v(cidx) = Vc;
      mach_v(cidx) = Vc / std::max(ac, 1.0e-12);
      ++cidx;
    }

    data_out.add_data_vector(density_v, "density");
    data_out.add_data_vector(vx_v, "vx");
    data_out.add_data_vector(vy_v, "vy");
    data_out.add_data_vector(pressure_v, "pressure");
    data_out.add_data_vector(mach_v, "Mach");
    data_out.add_data_vector(vel_mag_v, "velocity_magnitude");

    data_out.build_patches();
    std::ofstream vtu_out(vtu_path);
    data_out.write_vtu(vtu_out);
  };

  auto print_solution_stats = [&](const unsigned int time_step,
                                  const unsigned int newton_iter) {
    double rho_min = std::numeric_limits<double>::max();
    double rho_max = -std::numeric_limits<double>::max();
    double p_min = std::numeric_limits<double>::max();
    double p_max = -std::numeric_limits<double>::max();
    double u_max = 0.0;

    dealii::QGauss<2> q_mid(1);
    dealii::FEValues<2> fev(m_fe, q_mid, dealii::update_values);
    std::vector<dealii::Vector<double>> csol(1, dealii::Vector<double>(5));

    for (const auto &cell : m_dof_handler.active_cell_iterators()) {
      fev.reinit(cell);
      fev.get_function_values(m_solution, csol);

      const double rho_c = std::max(csol[0](0), 1.0e-12);
      const double uc = csol[0](1) / rho_c;
      const double vc = csol[0](2) / rho_c;
      const double rhoEc = csol[0](3);
      const double pc =
          (gamma_gas - 1.0) * (rhoEc - 0.5 * rho_c * (uc * uc + vc * vc));

      rho_min = std::min(rho_min, rho_c);
      rho_max = std::max(rho_max, rho_c);
      p_min = std::min(p_min, pc);
      p_max = std::max(p_max, pc);
      u_max = std::max(u_max, std::sqrt(uc * uc + vc * vc));
    }

    std::cout << "[LifeX]   DIAG: Solution stats step " << time_step
              << " Newton " << newton_iter
              << ": rho=[" << rho_min << ", " << rho_max << "]"
              << " p=[" << p_min << ", " << p_max << "]"
              << " |u|_max=" << u_max << std::endl;
  };

  // Allocate old-solution vector
  m_solution_old.reinit(m_dof_handler.n_dofs());

  // Initialize variable scaling factors (once, from freestream state)
  if (!m_var_scale_initialized)
    initializeVariableScaling();

  if (m_debug_probes) {
    const unsigned int watch_dofs[] = {1704u, 11048u, 11045u, 1700u};
    std::vector<dealii::types::global_dof_index> local_dofs_id(m_fe.dofs_per_cell);
    for (const unsigned int dw : watch_dofs) {
      if (dw >= m_dof_handler.n_dofs()) {
        std::cout << "[LifeX]   DIAG: DOF " << dw << " out of range (n_dofs="
                  << m_dof_handler.n_dofs() << ")" << std::endl;
        continue;
      }
      const unsigned int comp = m_dof_block_comp[dw];
      bool found = false;
      bool near_wall = false;
      bool near_farfield = false;
      dealii::Point<2> dof_point;

      for (const auto &cell : m_dof_handler.active_cell_iterators()) {
        cell->get_dof_indices(local_dofs_id);
        for (unsigned int i = 0; i < local_dofs_id.size(); ++i) {
          if (local_dofs_id[i] != dw) continue;
          const unsigned int loc_v = m_fe.system_to_component_index(i).second;
          if (loc_v < dealii::GeometryInfo<2>::vertices_per_cell)
            dof_point = cell->vertex(loc_v);
          for (unsigned int f = 0; f < cell->n_faces(); ++f) {
            if (!cell->face(f)->at_boundary()) continue;
            const auto bid = cell->face(f)->boundary_id();
            if (bid == m_wall_boundary_id)     near_wall = true;
            if (bid == m_farfield_boundary_id) near_farfield = true;
          }
          found = true;
          break;
        }
        if (found) break;
      }

      if (found) {
        std::cout << "[LifeX]   DIAG: DOF " << dw
                  << " comp=" << comp
                  << " coords=(" << dof_point[0] << ", " << dof_point[1] << ")"
                  << " near_wall=" << (near_wall ? "SI" : "NO")
                  << " near_farfield=" << (near_farfield ? "SI" : "NO")
                  << std::endl;
      } else {
        std::cout << "[LifeX]   DIAG: DOF " << dw << " not found in active cells" << std::endl;
      }
    }
  }

  double ptc_tau = (m_ptc_tau0 > 0.0) ? m_ptc_tau0 : m_dt;

  // New Adaptive Time-Stepping State Variables
  current_time = 0.0;
  unsigned int time_step = 0;
  const double base_dt = m_dt;
  const unsigned int max_total_steps = std::max(n_steps * 50, 1000000u);

  while (current_time < m_t_end && time_step < max_total_steps) {
    time_step++;
    m_current_time_step = static_cast<int>(time_step);
    const double next_time = current_time + m_dt;
    m_ramp_factor = (m_t_ramp > 0.0)
                        ? std::min(1.0, next_time / m_t_ramp)
                        : 1.0;

    // Lagged circulation from previous converged step (Kutta-Joukowski mode).
    // m_cl_prev is updated at the end of each converged physical step.

    std::cout << "\n[LifeX] ── Time step " << time_step << " (max " << max_total_steps << ")"
              << "  t = " << next_time << " s"
              << "  dt = " << m_dt << " s"
              << "  ramp = " << m_ramp_factor << std::endl;

    // Save U^n as the previous solution for the mass term
    m_solution_old = m_solution;

    bool time_step_converged = false;
    bool force_time_step_retry = false;
    unsigned int used_newton_iterations = 0;
    unsigned int adaptive_retry_count = 0;
    std::array<double, 5> retry_var_scale = m_var_scale_nominal;

    // Retry the whole Newton step with updated scaling when enabled.
    for (;;) {
      m_solution = m_solution_old;
      m_var_scale = retry_var_scale;
      m_current_newton_iteration = -1;

      assembleResidual();
      m_assembled = true;

      // Per-component residual norm at the start of each time step (before Newton)
      std::vector<double> comp_res_l2(5, 0.0);
      std::vector<dealii::types::global_dof_index> local_dof_indices_rc(m_fe.dofs_per_cell);
      for (const auto &cell : m_dof_handler.active_cell_iterators()) {
        cell->get_dof_indices(local_dof_indices_rc);
        for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
          const unsigned int comp = m_fe.system_to_component_index(i).first;
          const double val = m_system_rhs(local_dof_indices_rc[i]);
          comp_res_l2[comp] += val * val;
        }
      }

      if (m_debug_probes && time_step >= 100) {
        static const char *cn_rc[5] = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu~"};
        std::cout << "[LifeX]   DIAG: R_comp step=" << time_step;
        for (int c = 0; c < 5; ++c)
          std::cout << " " << cn_rc[c] << "=" << std::sqrt(comp_res_l2[c]);
        std::cout << std::endl;
      }

      force_time_step_retry = false;
      bool jacobian_checked_this_step = false;
      bool ptc_residual_history_valid = false;
      double ptc_prev_residual = 0.0;
      bool have_failure_snapshot = false;
      double fail_pre_max_abs = 0.0;
      unsigned int fail_pre_max_row = 0;
      unsigned int fail_pre_max_col = 0;
      double fail_post_max_abs = 0.0;
      unsigned int fail_post_max_row = 0;
      unsigned int fail_post_max_col = 0;
      std::vector<std::pair<double, unsigned int>> fail_pre_row1704_top3;
      std::vector<std::pair<double, unsigned int>> fail_post_row1704_top3;
      std::vector<std::pair<double, unsigned int>> fail_pre_row11048_top3;

      if (m_use_ptc) {
        // Reset PTC tau at the start of each (re)attempt of the time step.
        ptc_tau = (m_ptc_tau0 > 0.0) ? m_ptc_tau0 : m_dt;
        if (m_ptc_adaptive) {
          // Adaptive mode: ensure tau tightly follows dt downward during fallbacks
          ptc_tau = std::min(ptc_tau, m_dt);
        }
      }

    // Freeze the per-component reference on the very first |R0| we ever see.
    // This must happen before computing the scaled residual norm so that
    // the relative metric |R|/|R0| ≈ 1 at iteration 0 of step 1 by construction.
    if (m_use_scaled_norm && !m_residual_ref_initialized) {
      initializeResidualReference(m_system_rhs);
    }

    const double residual_norm_l2 = m_system_rhs.l2_norm();
    double residual_norm = componentScaledNorm(m_system_rhs);
    if (!std::isfinite(residual_norm)) {
      std::cerr << "[LifeX]   WARNING: non-finite initial residual." << std::endl;
      force_time_step_retry = true;
      residual_norm = std::numeric_limits<double>::max();
    }
    const double initial_residual_norm = residual_norm;

    if (m_use_ptc) {
      if (m_ptc_component_scale) {
        const double rhoE_norm = std::sqrt(comp_res_l2[3]);
        const double rho_norm = std::sqrt(comp_res_l2[0]);
        const double ratio = (rho_norm > 1e-30) ? (rhoE_norm / rho_norm) : 1.0;
        m_ptc_tau_E_factor = std::min(std::max(ratio, 1.0), 1e6);
      }
    }


    std::cout << "[LifeX]   Initial residual |R0| = " << residual_norm
              << "  (raw L2 = " << residual_norm_l2 << ")" << std::endl;
    if (m_debug_probes) {
      const double max_cfl = computeMaxCfl();
      std::cout << "[LifeX]   DIAG: Max CFL in domain = " << max_cfl << std::endl;
    }

    for (unsigned int iteration = 0; iteration < m_max_newton_iterations; ++iteration) {
      m_current_newton_iteration = static_cast<int>(iteration);
      used_newton_iterations = iteration + 1;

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
                    << ". Advancing with rollback state." << std::endl;
          force_time_step_retry = true;
          break;
        }
      }

      // 1. Assemble Jacobian J = ∂R/∂U (includes M/Δt term)
      assembleLinearized();

      if (m_debug_probes && time_step >= 110) {
        const unsigned int watched_dofs[] = {1704u, 6314u};
        for (const unsigned int dw : watched_dofs) {
          if (dw < m_system_matrix.m()) {
            const double diag_val = m_system_matrix.diag_element(dw);
            std::cout << "[LifeX]   DIAG: J_diag[" << dw << "]"
                      << " step=" << time_step
                      << " newton=" << (iteration + 1)
                      << " val=" << diag_val
                      << std::endl;
          }
        }
      }

      const bool capture_failure_snapshot =
          (m_debug_probes && time_step >= 110 &&
           (iteration + 1) == m_max_newton_iterations);

      if (capture_failure_snapshot) {
        for (unsigned int row = 0; row < m_system_matrix.m(); ++row) {
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(row);
               it != m_system_matrix.end(row); ++it) {
            const double av = std::abs(it->value());
            if (av > fail_pre_max_abs) {
              fail_pre_max_abs = av;
              fail_pre_max_row = it->row();
              fail_pre_max_col = it->column();
            }
          }
        }

        if (1704u < m_system_matrix.m()) {
          std::vector<std::pair<double, unsigned int>> row_entries;
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(1704u);
               it != m_system_matrix.end(1704u); ++it) {
            row_entries.emplace_back(std::abs(it->value()), it->column());
          }
          std::sort(row_entries.begin(), row_entries.end(),
                    [](const auto &a, const auto &b) { return a.first > b.first; });
          for (unsigned int k = 0; k < std::min<unsigned int>(3, row_entries.size()); ++k) {
            fail_pre_row1704_top3.push_back(row_entries[k]);
          }
        }

        if (11048u < m_system_matrix.m()) {
          std::vector<std::pair<double, unsigned int>> row_entries;
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(11048u);
               it != m_system_matrix.end(11048u); ++it) {
            row_entries.emplace_back(std::abs(it->value()), it->column());
          }
          std::sort(row_entries.begin(), row_entries.end(),
                    [](const auto &a, const auto &b) { return a.first > b.first; });
          for (unsigned int k = 0; k < std::min<unsigned int>(3, row_entries.size()); ++k) {
            fail_pre_row11048_top3.push_back(row_entries[k]);
          }
        }
      }

      if (m_check_jacobian && !jacobian_checked_this_step && iteration == 0) {
        runJacobianConsistencyCheck();
        jacobian_checked_this_step = true;
      }

      if (m_segregated_solver) {
        // Zero out NS <-> SA cross blocks for weak coupling
        unsigned int zeros_applied = 0;
        for (unsigned int row = 0; row < m_system_matrix.m(); ++row) {
          const unsigned int rb = m_dof_block[row];
          for (auto it = m_system_matrix.begin(row); it != m_system_matrix.end(row); ++it) {
            if (rb != m_dof_block[it->column()]) {
              if (it->value() != 0.0) {
                it->value() = 0.0; // Break cross-coupling
                zeros_applied++;
              }
            }
          }
        }
        if (m_debug_probes && iteration == 0) {
          std::cout << "[LifeX]   DIAG: Segregated solver applied. " 
                    << zeros_applied << " cross-coupling entries zeroed." << std::endl;
        }
      }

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
                    << ". Advancing with rollback state." << std::endl;
          force_time_step_retry = true;
          break;
        }
      }

      if (m_use_ptc) {
        const double base_tau = std::max(ptc_tau, 1.0e-30);
        for (unsigned int i = 0; i < m_system_matrix.m(); ++i) {
          const double mii = (m_mass_diag.size() == m_system_matrix.m()) ? m_mass_diag(i) : 1.0;
          const double tau_eff = (m_dof_block_comp[i] == 3)
                                     ? base_tau / std::max(m_ptc_tau_E_factor, 1.0)
                                     : base_tau;
          m_system_matrix.add(i, i, mii / tau_eff);
        }
        if (m_debug_probes || iteration < 2) {
          std::cout << "[LifeX]   PTC: tau = " << ptc_tau
                    << " (rhoE factor = " << m_ptc_tau_E_factor << ")"
                    << std::endl;
        }
      }

      // 2. Apply symmetric variable scaling D·J·D, then solve (D·J·D)·z = -(D·R)
      // Save residual in physical (unscaled) space BEFORE scaling for the
      // descent-direction check later. After applySymmetricScaling(),
      // m_system_rhs contains D·R which lives in scaled space, so using it
      // directly for dot(δU, R) with δU in physical space gives a
      // meaningless mixed-space result.
      dealii::Vector<double> rhs_unscaled(m_system_rhs);
      applySymmetricScaling();

      if (capture_failure_snapshot) {
        for (unsigned int row = 0; row < m_system_matrix.m(); ++row) {
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(row);
               it != m_system_matrix.end(row); ++it) {
            const double av = std::abs(it->value());
            if (av > fail_post_max_abs) {
              fail_post_max_abs = av;
              fail_post_max_row = it->row();
              fail_post_max_col = it->column();
            }
          }
        }

        if (1704u < m_system_matrix.m()) {
          std::vector<std::pair<double, unsigned int>> row_entries;
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(1704u);
               it != m_system_matrix.end(1704u); ++it) {
            row_entries.emplace_back(std::abs(it->value()), it->column());
          }
          std::sort(row_entries.begin(), row_entries.end(),
                    [](const auto &a, const auto &b) { return a.first > b.first; });
          for (unsigned int k = 0; k < std::min<unsigned int>(3, row_entries.size()); ++k) {
            fail_post_row1704_top3.push_back(row_entries[k]);
          }
        }

        have_failure_snapshot = true;
      }

      m_newton_update = m_system_rhs;
      m_newton_update *= -1.0;

      try {
        dealii::SparseDirectUMFPACK direct_solver;
        direct_solver.initialize(m_system_matrix);
        direct_solver.solve(m_newton_update);

        // Linear solve diagnostic (in scaled space)
        dealii::Vector<double> linear_residual(m_newton_update.size());
        m_system_matrix.vmult(linear_residual, m_newton_update);
        linear_residual += m_system_rhs;
        const double linear_residual_norm = linear_residual.l2_norm();
        const double rhs_norm = std::max(m_system_rhs.l2_norm(), 1.0e-30);
        const double linear_residual_rel = linear_residual_norm / rhs_norm;

        if (m_debug_probes || iteration < 2) {
          std::cout << "[LifeX]   DIAG: linear solve |J*dU+R| = "
                    << linear_residual_norm
                    << "  rel = " << linear_residual_rel << " (scaled space)" << std::endl;
        }
      } catch (const std::exception &e) {
        std::cerr << "[LifeX]   WARNING: linear solve failed at step "
                  << time_step << " iteration " << (iteration + 1)
                  << ": " << e.what() << std::endl;
        force_time_step_retry = true;
        break;
      }

      // Un-scale: δU = D · z (back to physical space)
      unscaleNewtonUpdate();

      // Freeze SA (component 4) during the startup ramp: zero out δU for ρν̃ DOFs.
      // During ramp the velocity field is still building up, so SA source terms
      // (production ∝ S̃·ν̃, destruction ∝ ν̃²/d²) are unbalanced and produce
      // a non-descent Newton direction. Freezing SA lets NS converge cleanly;
      // SA updates resume once the ramp is complete.
      // In steady mode, apply the same freeze for the first steady_sa_warmup iters.
      const bool sa_frozen_steady = m_steady_mode && (static_cast<int>(iteration) < m_steady_sa_warmup);
      if (m_ramp_factor < 1.0 || sa_frozen_steady) {
        if (iteration == 0) {
          if (sa_frozen_steady) {
            std::cout << "[LifeX]   SA frozen during steady warmup (first "
                      << m_steady_sa_warmup << " iters)" << std::endl;
          } else {
            std::cout << "[LifeX]   SA frozen during ramp (ramp_factor="
                      << m_ramp_factor << ")" << std::endl;
          }
        }
        for (unsigned int i = 0; i < m_newton_update.size(); ++i) {
          if (m_dof_block_comp[i] == 4)
            m_newton_update(i) = 0.0;
        }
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
      const double update_norm_linf = m_newton_update.linfty_norm();
      const double prev_residual_norm = residual_norm;

      // Diagnostic: directional derivative δU · R (should be negative for descent)
      // IMPORTANT: m_newton_update is in physical space (unscaled by D), so
      // we must dot it with the unscaled residual — NOT with m_system_rhs
      // which was multiplied by D during applySymmetricScaling().
      const double dir_deriv = m_newton_update * rhs_unscaled;
      if (iteration < 3) {
        std::cout << "[LifeX]   DIAG: δU·R = " << dir_deriv
                  << "  (should be < 0 for descent)" << std::endl;

        if (m_debug_probes) {
          std::vector<double> comp_dot(5, 0.0);
          std::vector<dealii::types::global_dof_index> dot_dof_indices(m_fe.dofs_per_cell);
          for (const auto &cell : m_dof_handler.active_cell_iterators()) {
            cell->get_dof_indices(dot_dof_indices);
            for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
              const unsigned int comp = m_fe.system_to_component_index(i).first;
              const auto gi = dot_dof_indices[i];
              comp_dot[comp] += m_newton_update(gi) * rhs_unscaled(gi);
            }
          }
          const std::vector<std::string> cn = {"rho", "rho_u", "rho_v", "rho_E", "rho_nu~"};
          std::cout << "[LifeX]   DIAG: δU·R components:" << std::endl;
          for (int c = 0; c < 5; ++c) {
            std::cout << "[LifeX]     " << cn[c] << " = " << comp_dot[c] << std::endl;
          }
        }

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

      bool non_descent_direction = (!std::isfinite(dir_deriv) || dir_deriv >= 0.0);
      double omega = non_descent_direction ? (1.0 / 128.0) : 1.0;
      if (non_descent_direction) {
        std::cerr << "[LifeX]   WARNING: non-descent Newton direction detected; "
                  << "starting line search with small omega = " << omega << std::endl;
      }

      const std::string bt_str = getParameter("newton_max_backtrack");
      const int max_backtracks = bt_str.empty() ? 14 : std::max(1, std::stoi(bt_str));

      dealii::Vector<double> solution_backup = m_solution;
      bool accepted = false;
      double best_omega = omega;
      double best_residual = prev_residual_norm;

      for (int bt = 0; bt < max_backtracks; ++bt) {
        m_solution = solution_backup;
        m_solution.add(omega, m_newton_update);

        // Verify physical realizability (Positivity Limiters)
        bool positivity_violated = false;
        {
          std::vector<dealii::types::global_dof_index> local_dof_indices(m_fe.dofs_per_cell);
          const double rho_min = 1.0e-6 * m_rho_inf;
          const double p_min   = 1.0e-6 * m_p_inf;
          const double p_ref = std::max(m_p_inf, 1.0e-12);
          const double rho_ref = std::max(m_rho_inf, 1.0e-12);
          const double scale_tol = 1.0e-3;
          for (const auto &cell : m_dof_handler.active_cell_iterators()) {
            if (positivity_violated) break;
            cell->get_dof_indices(local_dof_indices);
            for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
              const unsigned int comp = m_fe.system_to_component_index(i).first;
              const auto idx = local_dof_indices[i];
              if (comp == 0) {
                const double delta_rho = m_solution(idx) - solution_backup(idx);
                const double delta_rho_scaled = delta_rho / rho_ref;
                if (delta_rho_scaled < -scale_tol &&
                    m_solution(idx) < rho_min) {
                  positivity_violated = true;
                  break;
                }
              }
              else if (comp == 4 && m_solution(idx) < 0.0) { positivity_violated = true; break; }
            }
            if (positivity_violated) break;
            
            for (unsigned int i = 0; i < m_fe.dofs_per_cell; ++i) {
              const unsigned int comp = m_fe.system_to_component_index(i).first;
              if (comp == 3) {
                const unsigned int vert = m_fe.system_to_component_index(i).second;
                double rho_v_node = rho_min, ru_node = 0.0, rv_node = 0.0;
                double rho_v_old = rho_min, ru_old = 0.0, rv_old = 0.0;
                for (unsigned int j = 0; j < m_fe.dofs_per_cell; ++j) {
                  if (m_fe.system_to_component_index(j).second == vert) {
                    const unsigned int cj = m_fe.system_to_component_index(j).first;
                    const auto jdx = local_dof_indices[j];
                    if (cj == 0) {
                      rho_v_node = m_solution(jdx);
                      rho_v_old = solution_backup(jdx);
                    } else if (cj == 1) {
                      ru_node = m_solution(jdx);
                      ru_old = solution_backup(jdx);
                    } else if (cj == 2) {
                      rv_node = m_solution(jdx);
                      rv_old = solution_backup(jdx);
                    }
                  }
                }
                const double ke = 0.5 * (ru_node * ru_node + rv_node * rv_node) /
                                  std::max(rho_v_node, rho_min);
                const double ke_old = 0.5 * (ru_old * ru_old + rv_old * rv_old) /
                                      std::max(rho_v_old, rho_min);
                const double rhoE_min = ke + p_min / (gamma_gas - 1.0);
                const auto idx = local_dof_indices[i];
                const double p_candidate =
                    (gamma_gas - 1.0) * (m_solution(idx) - ke);
                const double p_old =
                    (gamma_gas - 1.0) * (solution_backup(idx) - ke_old);
                const double delta_p_scaled = (p_candidate - p_old) / p_ref;

                if (delta_p_scaled < -scale_tol &&
                    (m_solution(idx) < rhoE_min || p_candidate < p_min)) {
                  positivity_violated = true;
                  break;
                }
              }
            }
          }
        }

        if (positivity_violated) {
          omega *= 0.5;
          continue; // Reject this step size and try smaller omega, no residual assembly needed
        }

        assembleResidual();
        residual_norm = componentScaledNorm(m_system_rhs);

        if (!std::isfinite(residual_norm)) {
          omega *= 0.5;
          continue;
        }

        // Track the best omega seen so far
        if (residual_norm < best_residual) {
          best_residual = residual_norm;
          best_omega = omega;
        }

        // True Armijo sufficient-decrease condition.
        // For non-descent steps the dir_deriv is non-negative; we still
        // require any strict reduction (ω was reset to 1/128) and let the
        // best-omega fallback below recover the least-bad step.
        const double target = (1.0 - m_armijo_c * omega) * prev_residual_norm;
        if (residual_norm <= target) {
          accepted = true;
          break;
        }
        omega *= 0.5;
      }

      // Effective omega actually applied to m_solution. When Armijo accepts
      // inside the backtracking loop, omega holds the accepted value. When the
      // best-omega fallback kicks in, we explicitly use best_omega.
      double effective_omega = omega;

      // If no backtrack was accepted, use the best omega found
      if (!accepted) {
        if (best_residual < prev_residual_norm) {
          m_solution = solution_backup;
          m_solution.add(best_omega, m_newton_update);
          assembleResidual();
          residual_norm = componentScaledNorm(m_system_rhs);
          accepted = true;
          effective_omega = best_omega;
        } else {
          std::cerr << "[LifeX]   WARNING: line search could not reduce residual at step "
                    << time_step << " iteration " << (iteration + 1)
                    << ". Rolling back and marking step as non-convergent." << std::endl;
          residual_norm = prev_residual_norm;
          m_solution = solution_backup;
          assembleResidual();
          force_time_step_retry = true;
          break;
        }
      }

      const double relative_residual = residual_norm / std::max(initial_residual_norm, 1.0e-30);
      const double residual_norm_l2_now = m_system_rhs.l2_norm();

      std::cout << "[LifeX]   Newton " << (iteration + 1)
                << ": |R| = " << residual_norm
                << "  |R|/|R₀| = " << relative_residual
                << "  (raw L2 = " << residual_norm_l2_now << ")"
                << "  |δU| = " << update_norm
                << "  |δU|_∞ = " << update_norm_linf
                << "  ω = " << effective_omega << std::endl;

      if (m_debug_probes && is_critical_export_step(time_step)) {
        print_solution_stats(time_step, iteration + 1);
      }

      if (m_export_newton_iters && is_critical_export_step(time_step)) {
        char newton_buf[96];
        std::snprintf(newton_buf, sizeof(newton_buf),
                      "/lifex_step%04u_newton%02u.vtu", time_step,
                      iteration + 1);
        const std::string newton_vtu_path = outputDir + newton_buf;
        write_state_vtu(newton_vtu_path);
        std::cout << "[LifeX]   Written Newton VTU: " << newton_vtu_path
                  << std::endl;
      }

      if (m_use_ptc) {
        if (ptc_residual_history_valid && std::isfinite(residual_norm) && residual_norm > 0.0) {
          const double ratio = std::max(ptc_prev_residual / residual_norm, 1.0e-6);
          const double growth = std::pow(ratio, m_ptc_ser_exp);
          ptc_tau *= growth;
          ptc_tau = std::min(std::max(ptc_tau, 1.0e-12), 1.0e12);
        }

        // Steady-mode dynamic PTC shrink: if the line search saturated on a tiny
        // omega or the residual barely moved, the Newton direction is still too
        // aggressive globally. Tighten the PTC damping so the next iteration
        // produces a proportionally smaller step. The standard SER growth above
        // remains active and will recover tau once healthy progress resumes.
        if (m_steady_mode && ptc_residual_history_valid) {
          const double drop_ratio = residual_norm / std::max(ptc_prev_residual, 1.0e-30);
          const bool weak_line_search = (effective_omega < 0.1) || (drop_ratio > 0.99);
          if (weak_line_search) {
            const double tau_floor = std::max(m_ptc_tau_min, 1.0e-12);
            ptc_tau = std::max(ptc_tau * 0.5, tau_floor);
            std::cout << "[LifeX]   Steady PTC shrink: omega_eff = " << effective_omega
                      << "  drop = " << drop_ratio
                      << "  -> tau = " << ptc_tau << std::endl;
          }
        }

        ptc_prev_residual = std::max(residual_norm, 1.0e-30);
        ptc_residual_history_valid = true;
      }

      if (m_debug_probes && iteration == 0) {
        printResidualLocalization(m_system_rhs, "post-iter1");
      }

      // Convergence: require relative-residual reduction AND (small absolute
      // residual OR small Newton update). The "OR" between abs and update
      // tolerance is intentional: either the residual is genuinely small,
      // or the Newton step has stopped moving the state (steady within tol).
      const bool rel_ok = relative_residual < m_newton_tolerance;
      const bool abs_ok = residual_norm < m_newton_abs_tolerance;
      const bool upd_ok = update_norm_linf < m_newton_update_tolerance;
      if (rel_ok && (abs_ok || upd_ok)) {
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
      if (m_use_adaptive_scaling &&
          adaptive_retry_count < m_adaptive_scaling_retries) {
        std::array<double, 5> block_norm_sq{{0.0, 0.0, 0.0, 0.0, 0.0}};
        for (unsigned int i = 0; i < m_system_rhs.size(); ++i) {
          const unsigned int comp = m_dof_block_comp[i];
          const double v = m_system_rhs(i);
          block_norm_sq[comp] += v * v;
        }

        std::array<double, 5> block_norms{{0.0, 0.0, 0.0, 0.0, 0.0}};
        std::array<double, 5> adaptive_scale{{1.0, 1.0, 1.0, 1.0, 1.0}};
        for (unsigned int c = 0; c < 5; ++c) {
          block_norms[c] = std::sqrt(block_norm_sq[c]);
          adaptive_scale[c] =
              1.0 / std::max(block_norms[c], m_adaptive_scaling_eps);
        }

        const double min_scale = *std::min_element(adaptive_scale.begin(),
                                                   adaptive_scale.end());
        const double safe_min_scale = std::max(min_scale, m_adaptive_scaling_eps);
        for (unsigned int c = 0; c < 5; ++c) {
          retry_var_scale[c] = adaptive_scale[c] / safe_min_scale;
        }

        adaptive_retry_count++;
        if (m_debug_probes) {
          std::cout << "[LifeX]   Adaptive scaling retry "
                    << adaptive_retry_count << "/" << m_adaptive_scaling_retries
                    << ": block_norms=["
                    << block_norms[0] << ", " << block_norms[1] << ", "
                    << block_norms[2] << ", " << block_norms[3] << ", "
                    << block_norms[4] << "]" << std::endl;
          std::cout << "[LifeX]     new D = ["
                    << retry_var_scale[0] << ", " << retry_var_scale[1] << ", "
                    << retry_var_scale[2] << ", " << retry_var_scale[3] << ", "
                    << retry_var_scale[4] << "]" << std::endl;
        }

        if (m_use_ptc) {
          ptc_tau = (m_ptc_tau0 > 0.0) ? m_ptc_tau0 : m_dt;
        }

        continue;
      }

      if (m_debug_probes) {
        bool has_non_finite = false;
        unsigned int first_bad_row = 0;
        unsigned int first_bad_col = 0;
        double max_abs_entry = 0.0;
        unsigned int max_abs_row = 0;
        unsigned int max_abs_col = 0;
        unsigned int huge_entries = 0;

        for (unsigned int row = 0; row < m_system_matrix.m(); ++row) {
          for (dealii::SparseMatrix<double>::const_iterator it = m_system_matrix.begin(row);
               it != m_system_matrix.end(row); ++it) {
            const double val = it->value();
            const double av = std::abs(val);
            if (av > max_abs_entry) {
              max_abs_entry = av;
              max_abs_row = it->row();
              max_abs_col = it->column();
            }
            if (av > 1.0e30) {
              ++huge_entries;
            }
            if (!std::isfinite(val) && !has_non_finite) {
              has_non_finite = true;
              first_bad_row = it->row();
              first_bad_col = it->column();
            }
          }
        }

        std::cerr << "[LifeX]   DIAG: Jacobian health report:" << std::endl
                  << "[LifeX]     max|J_ij| = " << max_abs_entry
                  << " at (" << max_abs_row << ", " << max_abs_col << ")" << std::endl
                  << "[LifeX]     entries with |J_ij|>1e30 = " << huge_entries << std::endl;
        if (has_non_finite) {
          std::cerr << "[LifeX]     first non-finite entry at ("
                    << first_bad_row << ", " << first_bad_col << ")" << std::endl;
        }

        if (have_failure_snapshot) {
          std::cerr << "[LifeX]   DIAG: Jacobian pre-scaling max|J_ij| = "
                    << fail_pre_max_abs << " at (" << fail_pre_max_row
                    << ", " << fail_pre_max_col << ")" << std::endl;
          std::cerr << "[LifeX]   DIAG: Jacobian post-scaling max|J_ij| = "
                    << fail_post_max_abs << " at (" << fail_post_max_row
                    << ", " << fail_post_max_col << ")" << std::endl;

          std::cerr << "[LifeX]   DIAG: Top-3 unscaled entries in row 1704:" << std::endl;
          for (unsigned int k = 0; k < fail_pre_row1704_top3.size(); ++k) {
            const unsigned int col = fail_pre_row1704_top3[k].second;
            const unsigned int comp = (col < m_dof_block_comp.size()) ? m_dof_block_comp[col] : 999u;
            std::cerr << "[LifeX]     " << (k + 1)
                      << ": col=" << col
                      << " unscaled=" << fail_pre_row1704_top3[k].first
                      << " comp=" << comp << std::endl;
          }

          std::cerr << "[LifeX]   DIAG: Top-3 scaled entries in row 1704:" << std::endl;
          for (unsigned int k = 0; k < fail_post_row1704_top3.size(); ++k) {
            const unsigned int col = fail_post_row1704_top3[k].second;
            const unsigned int comp = (col < m_dof_block_comp.size()) ? m_dof_block_comp[col] : 999u;
            std::cerr << "[LifeX]     " << (k + 1)
                      << ": col=" << col
                      << " scaled=" << fail_post_row1704_top3[k].first
                      << " comp=" << comp << std::endl;
          }

          std::cerr << "[LifeX]   DIAG: Top-3 unscaled entries in row 11048:" << std::endl;
          for (unsigned int k = 0; k < fail_pre_row11048_top3.size(); ++k) {
            const unsigned int col = fail_pre_row11048_top3[k].second;
            const unsigned int comp = (col < m_dof_block_comp.size()) ? m_dof_block_comp[col] : 999u;
            std::cerr << "[LifeX]     " << (k + 1)
                      << ": col=" << col
                      << " unscaled=" << fail_pre_row11048_top3[k].first
                      << " comp=" << comp << std::endl;
          }
        }
      }

      std::cerr << "\n[LifeX] ╔══════════════════════════════════════════════════════╗" << std::endl;
      std::cerr << "[LifeX] ║  Newton did NOT converge at physical step " << time_step
                << " (t = " << current_time << " s)" << std::endl;
      std::cerr << "[LifeX] ╠══════════════════════════════════════════════════════╣" << std::endl;
      std::cerr << "[LifeX] ║  Final |R| = " << residual_norm
                << "   |R|/|R0| = " << residual_norm / std::max(initial_residual_norm, 1e-30) << std::endl;

      // Per-component residual breakdown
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
        for (int c = 0; c < 5; ++c)
          std::cerr << "[LifeX] ║    " << comp_names[c]
                    << ": L2 = " << std::sqrt(comp_l2[c])
                    << "  Linf = " << comp_linf[c] << std::endl;
      }

      if (m_newton_advance_on_fail) {
        std::cerr << "[LifeX] ║  Policy: advance-with-warning (best-omega solution used)." << std::endl;
        std::cerr << "[LifeX] ╚══════════════════════════════════════════════════════╝\n" << std::endl;
        // Use whatever solution the line search left (best_omega fallback or rollback).
        // Re-assemble residual so the next time step starts from a consistent state.
        assembleResidual();
        time_step_converged = false;
        break; // Break the scaling retry loop, continue to next physical step
      } else {
        std::cerr << "[LifeX] ║  Policy: ADAPTIVE TIME-STEPPING FALLBACK." << std::endl;
        std::cerr << "[LifeX] ╚══════════════════════════════════════════════════════╝\n" << std::endl;

        m_dt *= 0.5;
        if (m_dt < 1.0e-9) {
          throw std::runtime_error(
              "[LifeX] Newton failed to converge and dt fell below 1.0e-9 s. Aborting run.");
        }

        std::cout << "[LifeX]   Halving dt to " << m_dt << " s and retrying step " << time_step << "..." << std::endl;
        m_solution = m_solution_old;
        time_step_converged = false;
        break; // Break the scaling retry loop to trigger time loop fallback
      }
    }

    // Converged or advanced: leave adaptive scaling retry loop.
    break;
  }

  // If time step failed and we are not advancing with warning, the time fallback triggered.
  if (!time_step_converged && !m_newton_advance_on_fail) {
    time_step--; // Decrement so next while iteration repeats the same step count
    continue; // Continue outer while loop to recalculate next_time with new m_dt
  }

    const std::pair<double, double> coeffs = computeAerodynamicCoefficients();
    const double cl = coeffs.first;
    const double cd = coeffs.second;

    // --- STEP COMPLETED (Converged or fall-through) ---
    current_time = next_time;
    
    // Adaptive time stepping dt recovery/growth
    if (time_step_converged && used_newton_iterations <= 15 && m_dt < base_dt) {
      m_dt = std::min(m_dt * 2.0, base_dt);
      std::cout << "[LifeX]   Step converged in " << used_newton_iterations
                << " iterations. Recovering dt to " << m_dt << " s." << std::endl;
    }

    std::cout << std::setprecision(10)
              << "[LifeX]   Aerodynamics: CL = " << cl
              << "  CD = " << cd
              << "  converged = " << (time_step_converged ? 1 : 0)
              << "  NewtonIters = " << used_newton_iterations
              << std::endl;

    if (current_time >= m_t_end) {
      m_solved = true;
    }

    // Write VTU every output_freq steps and at the final step
    if (output_freq > 0 &&
        (time_step % output_freq == 0 || m_solved)) {
      // Filename: lifex_XXXX.vtu
      char buf[64];
      std::snprintf(buf, sizeof(buf), "/lifex_%04u.vtu", time_step);
      const std::string vtu_path = outputDir + buf;
      write_state_vtu(vtu_path);
      std::cout << "[LifeX]   Written: " << vtu_path << std::endl;
    }

    force_csv << time_step << ","
              << std::setprecision(16) << current_time << ","
              << cl << ","
              << cd << ","
              << used_newton_iterations << ","
              << (time_step_converged ? 1 : 0) << "\n";
    force_csv.flush();

    if (time_step_converged) {
      m_cl_prev = cl;
    }
  }

  force_csv.close();

  if (!std::filesystem::exists(outputDir)) {
    std::filesystem::create_directories(outputDir);
  }
  const std::string checkpoint_path = outputDir + "/checkpoint_final.bin";
  std::ofstream checkpoint_out(checkpoint_path, std::ios::binary);
  if (!checkpoint_out.is_open()) {
    throw std::runtime_error("[LifeX] Failed to write checkpoint file: " +
                             checkpoint_path);
  }
  m_solution.block_write(checkpoint_out);
  checkpoint_out.close();
  std::cout << "[LifeX] Final checkpoint written to " << checkpoint_path << std::endl;

  m_solved   = true;
  m_assembled = true;
  std::cout << "\n[LifeX] Unsteady simulation complete. "
            << n_steps << " physical time steps, final time = " << n_steps * m_dt
            << " s" << std::endl;
}

// Initialize to quiescent state (u=v=0) for unsteady ramp.
// Thermodynamic state kept at freestream to avoid near-vacuum issues.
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

  // Also output derived fields: density, velocity components, pressure, Mach,
  // velocity magnitude.
  // Compute them as separate vectors
  dealii::Vector<double> density(m_triangulation.n_active_cells());
  dealii::Vector<double> vx(m_triangulation.n_active_cells());
  dealii::Vector<double> vy(m_triangulation.n_active_cells());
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

    density(cell_idx) = rho;
    vx(cell_idx) = u;
    vy(cell_idx) = v;
    pressure(cell_idx) = p;
    velocity_mag(cell_idx) = V;
    mach_number(cell_idx) = V / std::max(a, 1.0e-12);

    ++cell_idx;
  }

  data_out.add_data_vector(density, "density");
  data_out.add_data_vector(vx, "vx");
  data_out.add_data_vector(vy, "vy");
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

std::pair<double, double> CFD_LifeX::computeAerodynamicCoefficients() const {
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
          cell->face(f)->boundary_id() == m_wall_boundary_id) {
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

  const double lift = -force_x * std::sin(alpha_rad) + force_y * std::cos(alpha_rad);
  const double drag =  force_x * std::cos(alpha_rad) + force_y * std::sin(alpha_rad);

  const double C_L = lift / (q_inf * m_c_ref);
  const double C_D = drag / (q_inf * m_c_ref);

  return {C_L, C_D};
}

double CFD_LifeX::computeLiftCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  const std::pair<double, double> coeffs = computeAerodynamicCoefficients();
  std::cout << "[LifeX] Lift coefficient C_L = " << coeffs.first << std::endl;
  return coeffs.first;
}

double CFD_LifeX::computeDragCoefficient() const {
  if (!m_solved) {
    std::cerr << "[LifeX] Warning: solve() has not been called yet."
              << std::endl;
    return 0.0;
  }

  const std::pair<double, double> coeffs = computeAerodynamicCoefficients();
  std::cout << "[LifeX] Drag coefficient C_D = " << coeffs.second << std::endl;
  return coeffs.second;
}
