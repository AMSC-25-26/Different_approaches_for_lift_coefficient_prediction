#ifndef SDF_GENERATOR_HPP
#define SDF_GENERATOR_HPP

#include <mpi.h>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <string>

struct Point
{
    double x, z;
};

struct datFile
{
    std::vector<Point> boundary;
};

class SDFGenerator {
private:
    datFile airfoil;
    
    // Grid parameters specified in the paper
    const int GRID_SIZE = 150;
    const double X_MIN = -0.2;
    const double X_MAX = 1.1;
    const double Z_MIN = -0.4;
    const double Z_MAX = 0.4;

    double cord_size;

    void computeCord(const datFile& airfoil);

    void normalizePoint(datFile& airfoil);

    double crossProduct(Point p, Point a, Point b) const;

    double computeDistance(Point p, Point a, Point b) const;  
    
    double getMinDistance(Point p) const;
    
    bool windingAlgorithm(Point p) const;

public:
    SDFGenerator(const std::vector<Point>& boundary);

    void mappingToMatrix(const std::vector<double>& sdf, const std::string& filename);

    std::vector<double> generateTensorMPI();
};

#endif // SDF_GENERATOR_HPP