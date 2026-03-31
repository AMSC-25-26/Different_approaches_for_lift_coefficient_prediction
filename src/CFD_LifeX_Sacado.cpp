#include "CFD_LifeX.hpp"
#include <iostream>

#ifdef DEAL_II_WITH_TRILINOS
#include <Sacado.hpp>

namespace {
constexpr double gamma_gas = 1.4;
constexpr double c_p_air = 1004.5;
constexpr double c_b1 = 0.1355;
constexpr double c_b2 = 0.622;
constexpr double sigma_sa = 2.0 / 3.0;
constexpr double kappa_sa = 0.41;
constexpr double c_w2 = 0.3;
constexpr double c_w3 = 2.0;
constexpr double c_v1 = 7.1;
constexpr double c_t3 = 1.2;
constexpr double c_t4 = 0.5;
constexpr double c_w1 = c_b1 / (kappa_sa * kappa_sa) + (1.0 + c_b2) / sigma_sa;
} // namespace

void CFD_LifeX::assembleRemainderJacobianSacado(
      const dealii::DoFHandler<2>::active_cell_iterator& cell,
      dealii::FEValues<2>& fe_values,
      dealii::FEFaceValues<2>& fe_face_values,
      const dealii::Vector<double>& state,
      dealii::FullMatrix<double>& cell_matrix) const 
{
  using ADNumber = Sacado::Fad::DFad<double>;
  const unsigned int dofs_per_cell = m_fe.dofs_per_cell;
  const unsigned int n_q_points = fe_values.get_quadrature().size();

  std::vector<ADNumber> state_ad(dofs_per_cell);
  std::vector<dealii::types::global_dof_index> local_dofs(dofs_per_cell);
  cell->get_dof_indices(local_dofs);
  for (unsigned int i = 0; i < dofs_per_cell; ++i) {
    state_ad[i] = state(local_dofs[i]);
    state_ad[i].diff(i, dofs_per_cell);
  }

  std::vector<std::vector<ADNumber>> sol_v(n_q_points, std::vector<ADNumber>(5, 0.0));
  std::vector<std::vector<dealii::Tensor<1, 2, ADNumber>>> sol_g(
      n_q_points, std::vector<dealii::Tensor<1, 2, ADNumber>>(5));

  for (unsigned int q = 0; q < n_q_points; ++q) {
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int comp = m_fe.system_to_component_index(i).first;
      sol_v[q][comp] += state_ad[i] * fe_values.shape_value(i, q);
      sol_g[q][comp][0] += state_ad[i] * fe_values.shape_grad(i, q)[0];
      sol_g[q][comp][1] += state_ad[i] * fe_values.shape_grad(i, q)[1];
    }
  }

  std::vector<ADNumber> cell_rhs_ad(dofs_per_cell, 0.0);
  
  for (unsigned int q = 0; q < n_q_points; ++q) {
    ADNumber rho = sol_v[q][0];
    ADNumber rho_safe = rho;
    if (rho_safe.val() < 1.e-12) rho_safe = 1.e-12;
    
    ADNumber rho_u = sol_v[q][1];
    ADNumber rho_v = sol_v[q][2];
    ADNumber rho_E = sol_v[q][3];
    ADNumber u = rho_u / rho_safe;
    ADNumber v = rho_v / rho_safe;

    auto gr = sol_g[q][0];
    auto gru = sol_g[q][1];
    auto grv = sol_g[q][2];
    auto grE = sol_g[q][3];

    ADNumber du_dx = (gru[0] - u * gr[0]) / rho_safe;
    ADNumber du_dy = (gru[1] - u * gr[1]) / rho_safe;
    ADNumber dv_dx = (grv[0] - v * gr[0]) / rho_safe;
    ADNumber dv_dy = (grv[1] - v * gr[1]) / rho_safe;
    ADNumber div_u = du_dx + dv_dy;

    ADNumber nu_tilde = sol_v[q][4] / rho_safe;
    if (nu_tilde.val() < 0.0) nu_tilde = 0.0;
    
    ADNumber nu_lam = m_mu_inf / rho_safe;
    ADNumber chi = nu_tilde / std::max(nu_lam.val(), 1.0e-20);
    ADNumber chi3 = chi * chi * chi;
    ADNumber f_v1 = chi3 / (chi3 + c_v1 * c_v1 * c_v1);
    ADNumber mu_t = rho_safe * nu_tilde * f_v1;
    double h_cell = cell->diameter();
    ADNumber V_mag = std::sqrt(u * u + v * v + 1.0e-24);
    ADNumber mu_num = m_c_art_visc * rho_safe * V_mag * h_cell;
    ADNumber mu_eff = m_mu_inf + mu_t + mu_num;

    ADNumber tau_xx = mu_eff * (2.0 * du_dx - (2.0 / 3.0) * div_u);
    ADNumber tau_yy = mu_eff * (2.0 * dv_dy - (2.0 / 3.0) * div_u);
    ADNumber tau_xy = mu_eff * (du_dy + dv_dx);

    ADNumber p = (gamma_gas - 1.0) * (rho_E - 0.5 * rho_safe * (u * u + v * v));
    if (p.val() < 1.0e-6 * m_p_inf) p = 1.0e-6 * m_p_inf;

    double R_air = c_p_air * (gamma_gas - 1.0) / gamma_gas;
    ADNumber T = p / (rho_safe * R_air);
    ADNumber dp_dx = (gamma_gas - 1.0) * (grE[0] - 0.5 * (u * u + v * v) * gr[0] - rho_safe * (u * du_dx + v * dv_dx));
    ADNumber dp_dy = (gamma_gas - 1.0) * (grE[1] - 0.5 * (u * u + v * v) * gr[1] - rho_safe * (u * du_dy + v * dv_dy));
    ADNumber dT_dx = (dp_dx - T * R_air * gr[0]) / (rho_safe * R_air);
    ADNumber dT_dy = (dp_dy - T * R_air * gr[1]) / (rho_safe * R_air);
    ADNumber k_eff = c_p_air * (m_mu_inf / m_Pr + mu_t / m_Pr_t);

    ADNumber vfx[4] = {0.0, tau_xx, tau_xy, u * tau_xx + v * tau_xy + k_eff * dT_dx};
    ADNumber vfy[4] = {0.0, tau_xy, tau_yy, u * tau_xy + v * tau_yy + k_eff * dT_dy};
    
    double JxW = fe_values.JxW(q);
    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c >= 1 && c <= 3) {
        cell_rhs_ad[i] -= (fe_values.shape_grad(i, q)[0] * vfx[c] +
                           fe_values.shape_grad(i, q)[1] * vfy[c]) * JxW;
      }
    }

    auto grnt = sol_g[q][4];
    ADNumber dnt_dx = (grnt[0] - nu_tilde * gr[0]) / rho_safe;
    ADNumber dnt_dy = (grnt[1] - nu_tilde * gr[1]) / rho_safe;
    ADNumber omega_mag = std::sqrt((dv_dx - du_dy)*(dv_dx - du_dy) + 1.0e-24);
    
    double d_wall = computeDistanceToWall(fe_values.quadrature_point(q));
    ADNumber f_v2 = 1.0 - chi / (1.0 + chi * f_v1);
    ADNumber S_tilde = omega_mag + nu_tilde * f_v2 / (kappa_sa * kappa_sa * d_wall * d_wall);
    ADNumber S_safe = S_tilde;
    if (S_safe.val() < 1.0e-20) S_safe = 1.0e-20;
    
    ADNumber prod = c_b1 * S_safe * nu_tilde;
    ADNumber r_arg = nu_tilde / (S_safe * kappa_sa * kappa_sa * d_wall * d_wall);
    ADNumber r_sa = r_arg;
    if (r_sa.val() > 10.0) r_sa = 10.0;
    
    ADNumber g_sa = r_sa + c_w2 * (std::pow(r_sa, 6.0) - r_sa);
    ADNumber g6 = std::pow(g_sa, 6.0);
    double cw36 = std::pow(c_w3, 6.0);
    ADNumber f_w = g_sa * std::pow((1.0 + cw36) / (g6 + cw36), 1.0 / 6.0);
    ADNumber dest = c_w1 * f_w * (nu_tilde * nu_tilde) / (d_wall * d_wall);
    ADNumber diff_coeff = (nu_lam + nu_tilde) / sigma_sa;
    ADNumber gntsq = dnt_dx * dnt_dx + dnt_dy * dnt_dy;
    ADNumber cb2s = (c_b2 / sigma_sa) * gntsq;
    ADNumber sa_source = (prod - dest + cb2s) * rho_safe;
    
    ADNumber Vs = V_mag;
    if (Vs.val() < 1.0e-12) Vs = 1.0e-12;
    ADNumber tau_SA = 1.0 / (2.0 * Vs / h_cell + 4.0 * diff_coeff / (h_cell * h_cell));
    ADNumber R_SA = u * grnt[0] + v * grnt[1] - sa_source;

    for (unsigned int i = 0; i < dofs_per_cell; ++i) {
      const unsigned int c = m_fe.system_to_component_index(i).first;
      if (c == 4) {
        ADNumber rnt_q = sol_v[q][4];
        cell_rhs_ad[i] += (fe_values.shape_grad(i, q)[0] * u * rnt_q +
                           fe_values.shape_grad(i, q)[1] * v * rnt_q) * JxW;
        cell_rhs_ad[i] -= diff_coeff *
                          (fe_values.shape_grad(i, q)[0] * dnt_dx +
                           fe_values.shape_grad(i, q)[1] * dnt_dy) * JxW;
        cell_rhs_ad[i] += fe_values.shape_value(i, q) * sa_source * JxW;
        ADNumber vgp = u * fe_values.shape_grad(i, q)[0] + v * fe_values.shape_grad(i, q)[1];
        cell_rhs_ad[i] -= m_c_supg_sa * tau_SA * vgp * R_SA * JxW;
      }
    }
  }

  for (unsigned int i = 0; i < dofs_per_cell; ++i) {
    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
      cell_matrix(i, j) = cell_rhs_ad[i].dx(j);
    }
  }
}
#endif
