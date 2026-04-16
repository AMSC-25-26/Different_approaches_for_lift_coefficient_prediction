// 2D compressible RANS on NACA-type airfoil using deal.II + Newton LifeX solver.

#include "CFD_LifeX.hpp"
#include "CFD_OpenFOAM.hpp"
#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <streambuf>
#include <string>

namespace {
class NullBuffer : public std::streambuf {
protected:
    int overflow(int c) override { return c; }
};

std::map<std::string, std::string> parseCliArgs(int argc, char *argv[])
{
    std::map<std::string, std::string> values;

    for (int i = 1; i < argc; ++i)
    {
        const std::string arg(argv[i]);
        if (arg == "--help")
        {
            values["help"] = "1";
            continue;
        }

        if (arg.rfind("--", 0) != 0)
            continue;

        const std::size_t eq_pos = arg.find('=');
        if (eq_pos == std::string::npos || eq_pos <= 2 || eq_pos + 1 >= arg.size())
        {
            throw std::runtime_error("Invalid argument format: " + arg +
                                     " (expected --key=value)");
        }

        const std::string key = arg.substr(2, eq_pos - 2);
        const std::string value = arg.substr(eq_pos + 1);
        values[key] = value;
    }

    return values;
}
} // namespace

int main(int argc, char *argv[])
{
    try
    {
        dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(
            argc, argv, dealii::numbers::invalid_unsigned_int);
        const unsigned int rank =
            dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
        const unsigned int n_ranks =
            dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);

        NullBuffer null_buffer;
        std::streambuf *cout_backup = nullptr;
        std::streambuf *cerr_backup = nullptr;
        if (rank != 0)
        {
            cout_backup = std::cout.rdbuf(&null_buffer);
            cerr_backup = std::cerr.rdbuf(&null_buffer);
            (void)cout_backup;
            (void)cerr_backup;
        }

        const std::map<std::string, std::string> cli = parseCliArgs(argc, argv);

        if (rank == 0)
        {
            std::cout << "[Main] MPI ranks: " << n_ranks << std::endl;

            if (cli.find("help") != cli.end())
            {
                std::cout
                    << "Usage: ./example_cfd [--alpha=deg] [--reynolds_target=Re] [--mu_inf=Pa_s]\n"
                    << "                     [--mach=M] [--rho_inf=kg_m3] [--p_inf=Pa] [--c_ref=m]\n"
                    << "                     [--time_dt=s] [--time_end=s] [--time_ramp=s]\n"
                    << "                     [--init_freestream_velocity=0|1]\n"
                    << "                     [--initial_solution_file=path]\n"
                    << "                     [--output_freq=N] [--output_dir=path] [--force_csv=name]\n"
                    << "                     [--newton_max_iter=N] [--newton_tol=val] [--newton_abs_tol=val] [--fd_eps=val] [--fd_scheme=forward|centered|analytic|analytic_ad]\n"
                    << "                     [--newton_max_backtrack=N] [--wall_boundary_id=id] [--farfield_boundary_id=id] [--debug_probes=0|1] [--check_jacobian=0|1]\n"
                    << "                     [--export_newton_iters=0|1] [--export_newton_step_start=N] [--export_newton_step_end=N]\n"
                    << "                     [--c_art_floor=val] [--bp_coeff=val]\n"
                    << "                     [--analytic_viscous_fallback_fd=0|1] [--remainder_fd_scheme=forward|centered]\n"
                    << "                     [--use_ptc=0|1] [--ptc_tau0=val] [--ptc_ser_exp=val] [--ptc_tau_E_factor=val>=1.0]\n"
                    << "                     [--use_nrbc=0|1] [--nrbc_damp_coeff=val] [--nrbc_adaptive_entropy=0|1] [--use_nrbc_kj=0|1]\n"
                    << "                     [--inflow_outflow_split=0|1]\n"
                    << "                     [--farfield_vx=val]\n"
                    << "                     [--adaptive_scaling=0|1] [--adaptive_scaling_retries=N] [--adaptive_scaling_eps=val]\n"
                    << "                     [--steady=0|1] [--steady_tau0=val] [--steady_ser_exp=val]\n"
                    << "                     [--steady_max_iter=N] [--steady_rel_tol=val] [--steady_abs_tol=val] [--steady_sa_warmup=N]\n";
                return 0;
            }
        }
        else if (cli.find("help") != cli.end())
        {
            return 0;
        }

        const std::string mesh_file = (cli.count("mesh_file") ? cli.at("mesh_file")
                                                                : std::string("src/mesh/airfoil_2d.msh"));

        auto mesh = std::make_shared<Mesh>(mesh_file, 2);
        mesh->printSummary();

        CFD_LifeX lifexSolver;
        lifexSolver.setMesh(mesh);

        auto setParamFromCli = [&cli, &lifexSolver](const std::string &key,
                                                     const std::string &default_value) {
            const auto it = cli.find(key);
            lifexSolver.setParameter(key, (it != cli.end()) ? it->second : default_value);
        };

        // Flight conditions
        setParamFromCli("alpha", "2.0");
        if (cli.find("reynolds_target") != cli.end())
            lifexSolver.setParameter("reynolds_target", cli.at("reynolds_target"));
        if (cli.find("mu_inf") != cli.end())
            lifexSolver.setParameter("mu_inf", cli.at("mu_inf"));
        if (cli.find("mach") != cli.end())
            lifexSolver.setParameter("mach", cli.at("mach"));
        if (cli.find("rho_inf") != cli.end())
            lifexSolver.setParameter("rho_inf", cli.at("rho_inf"));
        if (cli.find("p_inf") != cli.end())
            lifexSolver.setParameter("p_inf", cli.at("p_inf"));
        if (cli.find("c_ref") != cli.end())
            lifexSolver.setParameter("c_ref", cli.at("c_ref"));

        // Newton solver settings
        setParamFromCli("newton_max_iter", "30");
        setParamFromCli("newton_tol", "5e-3");
        setParamFromCli("newton_abs_tol", "5.0");
        setParamFromCli("newton_update_tol", "1e-6");
        setParamFromCli("armijo_c", "1e-2");
        setParamFromCli("newton_scaled_norm", "1");
        setParamFromCli("fd_eps", "1e-5");
        setParamFromCli("fd_scheme", "centered");
        setParamFromCli("newton_max_backtrack", "20");
        setParamFromCli("wall_boundary_id", "1");
        setParamFromCli("farfield_boundary_id", "2");
        setParamFromCli("debug_probes", "0");
        setParamFromCli("check_jacobian", "0");
        setParamFromCli("export_newton_iters", "0");
        setParamFromCli("export_newton_step_start", "19");
        setParamFromCli("export_newton_step_end", "20");
        setParamFromCli("c_art_floor", "0.01");
        setParamFromCli("bp_coeff", "0.0");
        setParamFromCli("analytic_viscous_fallback_fd", "1");
        setParamFromCli("remainder_fd_scheme", "centered");
        setParamFromCli("segregated_solver", "0");
        setParamFromCli("newton_advance_on_fail", "0");
        setParamFromCli("nu_tilde_inf", "");
        setParamFromCli("use_ptc", "0");
        setParamFromCli("ptc_tau0", "-1.0");
        setParamFromCli("ptc_ser_exp", "1.0");
        setParamFromCli("ptc_tau_E_factor", "1.0");
        setParamFromCli("ptc_adaptive", "0");
        setParamFromCli("ptc_component_scale", "0");
        setParamFromCli("ptc_tau_min", "1e-8");
        setParamFromCli("use_nrbc", "0");
        setParamFromCli("nrbc_damp_coeff", "1.0");
        setParamFromCli("nrbc_adaptive_entropy", "0");
        setParamFromCli("use_nrbc_kj", "0");
        setParamFromCli("inflow_outflow_split", "0");
        setParamFromCli("farfield_vx", "-1.0");
        setParamFromCli("adaptive_scaling", "0");
        setParamFromCli("adaptive_scaling_retries", "2");
        setParamFromCli("adaptive_scaling_eps", "1e-10");

        // Unsteady simulation controls
        setParamFromCli("unsteady_mode", "true");
        setParamFromCli("time_dt", "5e-4");
        setParamFromCli("time_end", "0.2");
        setParamFromCli("time_ramp", "0.02");
        setParamFromCli("output_freq", "10");
        setParamFromCli("force_csv", "aero_coefficients.csv");
        setParamFromCli("output_dir", "output/lifex");
        setParamFromCli("init_freestream_velocity", "0");
        setParamFromCli("initial_solution_file", "");

        // Steady-state mode (STEP A)
        setParamFromCli("steady", "0");
        setParamFromCli("steady_tau0", "1e-3");
        setParamFromCli("steady_ser_exp", "1.0");
        setParamFromCli("steady_max_iter", "500");
        setParamFromCli("steady_rel_tol", "1e-4");
        setParamFromCli("steady_abs_tol", "1e-8");
        setParamFromCli("steady_sa_warmup", "50");

        if (rank == 0)
        {
            std::cout << "[Main] Run parameters:" << std::endl
                      << "        alpha           = " << lifexSolver.getParameter("alpha") << std::endl
                      << "        reynolds_target = " << lifexSolver.getParameter("reynolds_target") << std::endl
                      << "        mu_inf          = " << lifexSolver.getParameter("mu_inf") << std::endl
                      << "        time_dt         = " << lifexSolver.getParameter("time_dt") << std::endl
                      << "        time_end        = " << lifexSolver.getParameter("time_end") << std::endl
                      << "        time_ramp       = " << lifexSolver.getParameter("time_ramp") << std::endl
                      << "        init_freestream_velocity = "
                      << lifexSolver.getParameter("init_freestream_velocity") << std::endl
                      << "        initial_solution_file = "
                      << lifexSolver.getParameter("initial_solution_file") << std::endl
                      << "        output_dir      = " << lifexSolver.getParameter("output_dir") << std::endl;
        }

        lifexSolver.run(lifexSolver.getParameter("output_dir"));

        std::cout << "\n========== Results ==========\n";
        std::cout << "Aerodynamic history: "
                  << lifexSolver.getParameter("output_dir") << "/"
                  << lifexSolver.getParameter("force_csv") << std::endl;
        std::cout << "=============================\n";
    }
    catch (const std::exception &ex)
    {
        std::cerr << "\nERROR: " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}
