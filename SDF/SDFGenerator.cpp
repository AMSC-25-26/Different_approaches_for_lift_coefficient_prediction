#include "SDFGenerator.hpp"

#include <fstream>
#include <limits>

//TODO stiamo facendo la normalizzazione poiché non sappiamo se l'output del profilo
//TODO con il ghiaccio sarà effettivamente normalizzato o meno
void SDFGenerator::computeCord(const datFile& airfoil) {
    double max_x = std::numeric_limits<double>::lowest();
    double min_x = std::numeric_limits<double>::max();
    double max_z = 0.0;
    double min_z = 0.0;

    for (const auto& point : airfoil.boundary) {
        if (point.x > max_x) {
            max_x = point.x;
            max_z = point.z;
        }
        if (point.x < min_x) {
            min_x = point.x;
            min_z = point.z;
        }
    }
    // hypot computes \sqrt{(max_x-min_x)^2+(max_z-min_z)^2}
    cord_size = std::hypot(max_x - min_x, max_z - min_z);
    if (cord_size == 0.0) {
        cord_size = 1.0;
    }
}

void SDFGenerator::normalizePoint(datFile& airfoil) {
    for (auto& point : airfoil.boundary) {
        point.x /= cord_size;
        point.z /= cord_size;
    }
}

double SDFGenerator::crossProduct(Point p, Point a, Point b) const {
    return (a.x - p.x) * (b.z - p.z) - (b.x - p.x) * (a.z - p.z);
}

double SDFGenerator::computeDistance(Point p, Point a, Point b) const {
        double norm2 = std::pow(a.x - b.x, 2) + std::pow(a.z - b.z, 2);
        // if norm2 = 0 than a and b are the same point
        if (norm2 == 0.0) return std::hypot(p.x - a.x, p.z - a.z);

        double t = ((p.x - a.x) * (b.x - a.x) + (p.z - a.z) * (b.z - a.z)) / norm2;
        t = std::max(0.0, std::min(1.0,t)); // clamping between [0.1]
        Point projection = {a.x + t * (b.x - a.x), a.z + t * (b.z - a.z)}; // projection along the segment [A,B]
        
        double distance = std::hypot(p.x - projection.x, p.z - projection.z);
        return distance;
    }

double SDFGenerator::getMinDistance(Point p) const {
    double min_dist = std::numeric_limits<double>::max();
    int n = static_cast<int>(airfoil.boundary.size());
    for (int i = 0; i < n; ++i) {
        double dist = computeDistance(
            p,
            airfoil.boundary[i],
            airfoil.boundary[(i + 1) % n]
        );
        min_dist = std::min(min_dist, dist);
    }
    return min_dist;
}

bool SDFGenerator::windingAlgorithm(Point p) const {
    int wn = 0;
    int n = static_cast<int>(airfoil.boundary.size());
    if (n < 3) return false; // No closed shape can be 2 

    for (int i = 0; i < n; ++i) {
        Point v1 = airfoil.boundary[i];
        Point v2 = airfoil.boundary[(i + 1) % n];

        if (v1.z <= p.z) {
            // An upward crossing
            if (v2.z > p.z && crossProduct(v1, v2, p) > 0) {
                ++wn; 
            }
        } else {
            // A downward crossing
            if (v2.z <= p.z && crossProduct(v1, v2, p) < 0) {
                --wn; 
            }
        }
    }
    return wn != 0; // wn != 0 means strictly inside
}
 
SDFGenerator::SDFGenerator(const std::vector<Point>& boundary) : airfoil{boundary} {
    computeCord(airfoil);
    normalizePoint(airfoil);
}

void SDFGenerator::mappingToMatrix(const std::vector<double>& sdf, const std::string& filename) {
    const int expected_size = GRID_SIZE * GRID_SIZE;
    if (static_cast<int>(sdf.size()) != expected_size) {
        std::cerr << "Invalid SDF size: expected " << expected_size
                  << ", got " << sdf.size() << std::endl;
        return;
    }

    std::ofstream outfile(filename);
    if (!outfile) {
        std::cerr << "Error opening output file " << filename << std::endl;
        return;
    }

    for (int row = 0; row < GRID_SIZE; ++row) {
        for (int col = 0; col < GRID_SIZE; ++col) {
            if (col > 0) {
                outfile << ' ';
            }
            outfile << sdf[row * GRID_SIZE + col];
        }
        outfile << '\n';
    }
}

std::vector<double> SDFGenerator::generateTensorMPI() {
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank); // Get the unique id of the current process
        MPI_Comm_size(MPI_COMM_WORLD, &size); // Get the total number of processes

        int total_points = GRID_SIZE * GRID_SIZE;
        
        // Calculate data distribution for MPI
        int points_per_rank = total_points / size;
        int remainder = total_points % size;
        
        // Distribute remainder among the first few ranks
        int local_count = points_per_rank + (rank < remainder ? 1 : 0);
        int local_offset = rank * points_per_rank + std::min(rank, remainder);

        std::vector<double> local_sdf(local_count);

        double dx = (X_MAX - X_MIN) / (GRID_SIZE - 1);
        double dz = (Z_MAX - Z_MIN) / (GRID_SIZE - 1);

        // Each rank processes its assigned subset of the grid
        for (int i = 0; i < local_count; ++i) {
            int global_idx = local_offset + i;
            
            // Map 1D index back to 2D grid coordinates (row, col)
            int row = global_idx / GRID_SIZE;
            int col = global_idx % GRID_SIZE;

            Point p = {
                X_MIN + col * dx,
                Z_MAX - row * dz // Assuming Z axis goes down visually in the tensor
            };

            double dist = getMinDistance(p);
            if (windingAlgorithm(p)) {
                dist = -dist; // Negative distance for inside
            }
            local_sdf[i] = dist;
        }

        // Prepare for gathering
        std::vector<double> global_sdf(total_points);
        std::vector<int> recvcounts(size);
        std::vector<int> displs(size); // Displacements for gathering

        // Gather the counts and displacements to the root/all nodes
        for (int i = 0; i < size; ++i) {
            recvcounts[i] = points_per_rank + (i < remainder ? 1 : 0);
            displs[i] = i * points_per_rank + std::min(i, remainder);
        }

        // Stitch the local chunks together so every rank has the full SDF image
        MPI_Allgatherv(local_sdf.data(), local_count, MPI_DOUBLE,
                       global_sdf.data(), recvcounts.data(), displs.data(), MPI_DOUBLE,
                       MPI_COMM_WORLD);

        return global_sdf;



    }