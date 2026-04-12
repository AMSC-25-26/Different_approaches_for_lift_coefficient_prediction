#include "SDFGenerator.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    std::cout << "Starting SDF generation..." << std::endl;

    datFile airfoil;
    std::ifstream infile("n0012.dat");

    if (!infile) {
        std::cerr << "Error opening file n0012.dat" << std::endl;
        MPI_Finalize();
        return 1;
    }

    // Ignore the first three lines (header).
    std::string line;
    for (int i = 0; i < 3; ++i) {
        if (!std::getline(infile, line)) {
            std::cerr << "Input file has fewer than three header lines." << std::endl;
            MPI_Finalize();
            return 1;
        }
    }

    // Parse the remaining rows as x z coordinates.
    std::vector<Point> top_surface;
    std::vector<Point> bot_surface;
    bool parsing_top = true;

    while (std::getline(infile, line)) {
        if (line.empty()) {
            continue;
        }

        std::istringstream iss(line);
        Point p{};
        if (iss >> p.x >> p.z) {
            if (!top_surface.empty() && p.x == 0.0 && p.z == 0.0) {
                parsing_top = false;
            }
            if (parsing_top) {
                top_surface.push_back(p);
            } else {
                bot_surface.push_back(p);
            }
        }
    }

    airfoil.boundary.insert(airfoil.boundary.end(), top_surface.begin(), top_surface.end());
    for (auto it = bot_surface.rbegin(); it != bot_surface.rend(); ++it) {
        if (it->x != 0.0 || it->z != 0.0) { // Avoid duplicating the leading edge
            airfoil.boundary.push_back(*it);
        }
    }

    if (airfoil.boundary.size() < 3) {
        std::cerr << "Not enough boundary points to build SDF." << std::endl;
        MPI_Finalize();
        return 1;
    }

    SDFGenerator generator(airfoil.boundary);
    std::vector<double> sdf = generator.generateTensorMPI();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        generator.mappingToMatrix(sdf);
        std::cout << "SDF generated with " << sdf.size() << " samples." << std::endl;
        std::cout << "SDF matrix written to sdf_matrix.txt" << std::endl;
    }

    MPI_Finalize();
    return 0;
}