#include "SDFGenerator.hpp"

#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <vector>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        std::cout << "Starting SDF generation..." << std::endl;
    }

    // Collect all .dat files in the data directory
    std::vector<std::string> dat_files;
    std::string data_dir = "data";
    
    if (fs::exists(data_dir) && fs::is_directory(data_dir)) {
        for (const auto& entry : fs::directory_iterator(data_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".dat") {
                dat_files.push_back(entry.path().string());
            }
        }
    } else {
        if (rank == 0) {
            std::cerr << "Error: Directory '" << data_dir << "' does not exist or is not a directory." << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // Sort to guarantee all MPI ranks process files in the exact same order
    std::sort(dat_files.begin(), dat_files.end());

    if (dat_files.empty()) {
        if (rank == 0) {
            std::cerr << "Error: No .dat files found in '" << data_dir << "'." << std::endl;
        }
        MPI_Finalize();
        return 0;
    }

    for (const auto& filepath : dat_files) {
        if (rank == 0) {
            std::cout << "Processing file: " << filepath << std::endl;
        }

        std::ifstream infile(filepath);
        if (!infile) {
            if (rank == 0) {
                std::cerr << "Error opening file " << filepath << std::endl;
            }
            continue;
        }

        // Parse all lines in the file, extracting only valid coordinate pairs.
        std::string line;
        std::vector<Point> raw_points;
        while (std::getline(infile, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream iss(line);
            double x_val, z_val;
            if (iss >> x_val >> z_val) {
                // Skip headers/metadata (like point count 66. 66.) by ensuring
                // coordinate values are within a valid bounding box.
                if (x_val >= -0.5 && x_val <= 1.5 && z_val >= -1.0 && z_val <= 1.0) {
                    raw_points.push_back({x_val, z_val});
                }
            }
        }

        if (raw_points.empty()) {
            if (rank == 0) {
                std::cerr << "No boundary points parsed for " << filepath << std::endl;
            }
            continue;
        }

        // Detect format:
        // Lednicer format starts at the leading edge (x close to 0.0).
        // Selig format starts at the trailing edge (x close to 1.0).
        bool is_lednicer = (raw_points[0].x < 0.2);

        datFile airfoil;
        if (is_lednicer) {
            // Find the index where the coordinates drop back to start the bottom surface.
            size_t split_idx = 0;
            for (size_t i = 1; i < raw_points.size(); ++i) {
                if (raw_points[i].x < raw_points[i - 1].x - 0.5) {
                    split_idx = i;
                    break;
                }
            }

            if (split_idx > 0 && split_idx < raw_points.size()) {
                std::vector<Point> top_surface(raw_points.begin(), raw_points.begin() + split_idx);
                std::vector<Point> bot_surface(raw_points.begin() + split_idx, raw_points.end());

                airfoil.boundary.insert(airfoil.boundary.end(), top_surface.begin(), top_surface.end());
                // Reverse bottom surface to form a continuous loop, avoiding duplicating the leading edge.
                // The first point of bot_surface is the leading edge, so we skip it during reversal.
                for (auto it = bot_surface.rbegin(); it != bot_surface.rend() - 1; ++it) {
                    airfoil.boundary.push_back(*it);
                }
            } else {
                airfoil.boundary = raw_points;
            }
        } else {
            // Selig format is already a single continuous closed loop.
            airfoil.boundary = raw_points;
        }

        if (airfoil.boundary.size() < 3) {
            if (rank == 0) {
                std::cerr << "Not enough boundary points to build SDF for " << filepath << std::endl;
            }
            continue;
        }

        SDFGenerator generator(airfoil.boundary);
        std::vector<double> sdf = generator.generateTensorMPI();

        if (rank == 0) {
            // Determine output filepath (e.g. data/n0012_matrix.txt)
            std::string out_filepath = filepath;
            if (out_filepath.size() >= 4 && out_filepath.substr(out_filepath.size() - 4) == ".dat") {
                out_filepath = out_filepath.substr(0, out_filepath.size() - 4) + "_matrix.txt";
            } else {
                out_filepath += "_matrix.txt";
            }

            generator.mappingToMatrix(sdf, out_filepath);
            std::cout << "SDF generated with " << sdf.size() << " samples." << std::endl;
            std::cout << "SDF matrix written to " << out_filepath << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}