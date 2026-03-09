/**
 * @file main.cpp
 * @brief Minimal example demonstrating the CFD pipeline.
 *
 * Creates an OpenFOAM and a LifeX solver, attaches an empty mesh,
 * and runs the full pipeline for each.
 */

#include "CFD_OpenFOAM.hpp"
#include "CFD_LifeX.hpp"
#include <memory>
#include <iostream>

int main()
{
    try
    {
        // Create a simple 2-D mesh (empty – no file loaded).
        auto mesh = std::make_shared<Mesh>(2);

        // ---- OpenFOAM pipeline ----
        CFD_OpenFOAM foamSolver;
        foamSolver.setMesh(mesh);
        foamSolver.setParameter("turbulenceModel", "kOmegaSST");
        foamSolver.run("output/openfoam");

        std::cout << "\nLift (OpenFOAM): " << foamSolver.computeLiftCoefficient() << std::endl;
        std::cout << "Drag (OpenFOAM): " << foamSolver.computeDragCoefficient() << std::endl;

        std::cout << "\n-----------------------------------------\n" << std::endl;

        // ---- LifeX pipeline ----
        CFD_LifeX lifexSolver;
        lifexSolver.setMesh(mesh);
        lifexSolver.setParameter("linearSolver", "GMRES");
        lifexSolver.run("output/lifex");

        std::cout << "\nLift (LifeX): " << lifexSolver.computeLiftCoefficient() << std::endl;
        std::cout << "Drag (LifeX): " << lifexSolver.computeDragCoefficient() << std::endl;
    }
    catch (const std::exception &ex)
    {
        std::cerr << "ERROR: " << ex.what() << std::endl;
        return 1;
    }

    return 0;
}
