/**
 * @file main.cpp
 * @brief Main executable for generating Signed Distance Functions (SDF) for airfoil shapes.
 */

#include "SDFGenerator.hpp" // Include the SDFGenerator class definition.

#include <fstream>
#include <sstream>
#include <string>
#include <iostream>
#include <vector>
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

/**
 * @brief Main function of the SDF generation executable.
 * 
 * @param argc The number of command-line arguments.
 * @param argv The array of command-line argument strings.
 * @return 0 on successful execution, non-zero on error.
 */
int main(int argc, char** argv) {
    // Initialize MPI environment for parallel processing.
    MPI_Init(&argc, &argv);

    int rank = 0;
    int size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Get the rank of the current process.
    MPI_Comm_size(MPI_COMM_WORLD, &size); // Get the total number of processes.

    if (rank == 0) {
        std::cout << "Starting SDF generation..." << std::endl;
    }

    // Define the directory where airfoil data files are located.
    std::vector<std::string> dat_files;
    std::string data_dir = "data";
    
    // Check if the specified data directory exists and is actually a directory.
    if (fs::exists(data_dir) && fs::is_directory(data_dir)) {
        // Iterate through all entries in the data directory.
        for (const auto& entry : fs::directory_iterator(data_dir)) {
            // If the entry is a regular file and its extension is .dat, add its path to our list.
            if (entry.is_regular_file() && entry.path().extension() == ".dat") {
                dat_files.push_back(entry.path().string());
            }
        }
    } else {
        // If the data directory does not exist or is not a directory, print an error message and finalize MPI.
        if (rank == 0) {
            std::cerr << "Error: Directory '" << data_dir << "' does not exist or is not a directory." << std::endl;
        }
        MPI_Finalize();
        return 1;
    }

    // Sort the list of .dat files to ensure that all processes process the files in the exact same order.
    std::sort(dat_files.begin(), dat_files.end());

    // If no .dat files were found, report an error and exit.
    if (dat_files.empty()) {
        if (rank == 0) {
            std::cerr << "Error: No .dat files found in '" << data_dir << "'." << std::endl;
        }
        MPI_Finalize();
        return 0;
    }

    // Process each .dat file to generate the corresponding SDF matrix.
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

        // Read the file line by line to extract airfoil boundary points.
        std::string line;
        // Stores raw coordinate pairs from the file.
        std::vector<Point> raw_points;
        while (std::getline(infile, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream iss(line);
            double x_val, z_val;
            // Attempt to extract two double values (x and z coordinates) from the line.
            if (iss >> x_val >> z_val) {
                // Skip headers/metadata by ensuring coordinate values are within a valid bounding box.
                if (x_val >= -0.5 && x_val <= 1.5 && z_val >= -1.0 && z_val <= 1.0) {
                    raw_points.push_back({x_val, z_val});
                }
            }
        }

        // If no valid points were parsed from the file, report an error (rank 0) and skip.
        if (raw_points.empty()) {
            if (rank == 0) {
                std::cerr << "No boundary points parsed for " << filepath << std::endl;
            }
            continue;
        }

        // Detect format:
        // - Lednicer format starts at the leading edge (x close to 0.0).
        // - Selig format starts at the trailing edge (x close to 1.0).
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
        } else { // Selig format is already a single continuous closed loop.
            airfoil.boundary = raw_points;
        }

        if (airfoil.boundary.size() < 3) {
            if (rank == 0) {
                std::cerr << "Not enough boundary points to build SDF for " << filepath << std::endl;
            }
            continue;
        }

        // Create an SDFGenerator object with the reconstructed airfoil boundary.
        SDFGenerator generator(airfoil.boundary);
        std::vector<double> sdf = generator.generateTensorMPI();

        // The root process (rank 0) is responsible for saving the output file.
        // Other processes simply perform their part of the SDF computation and return.
        if (rank == 0) {
            // Determine output filepath, replacing the .dat extension with _matrix.txt.
            std::string out_filepath = filepath;
            if (out_filepath.size() >= 4 && out_filepath.substr(out_filepath.size() - 4) == ".dat") {
                out_filepath = out_filepath.substr(0, out_filepath.size() - 4) + "_matrix.txt";
            } else {
                // If the file somehow doesn't end with .dat, just append "_matrix.txt".
                out_filepath += "_matrix.txt";
            }

            // Use the generator to write the computed SDF values to the output file in matrix format.
            generator.mappingToMatrix(sdf, out_filepath);
            std::cout << "SDF generated with " << sdf.size() << " samples." << std::endl;
            std::cout << "SDF matrix written to " << out_filepath << std::endl;
        }
    }

    MPI_Finalize();
    return 0;
}