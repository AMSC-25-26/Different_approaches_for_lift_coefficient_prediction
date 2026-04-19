// Schäfer-Turek 2D benchmark - cylinder in channel (ASYMMETRIC offset to trigger shedding)
// Domain: 2.2 x 0.41, cylinder D=0.1 at (0.2, 0.21)  <-- offset 0.005 above centerline

// Mesh size parameters
lc_far  = 0.04;       // far-field
lc_wake = 0.015;      // wake refinement
lc_wall = 0.003;      // near cylinder

// Channel corners
Point(1) = {0.0,  0.0,  0, lc_far};
Point(2) = {2.2,  0.0,  0, lc_far};
Point(3) = {2.2,  0.41, 0, lc_far};
Point(4) = {0.0,  0.41, 0, lc_far};

// Cylinder center and 4 arc points (D=0.1, offset)
cx = 0.2; cy = 0.21; r = 0.05;       // <-- CY = 0.21 (was 0.20)
Point(5) = {cx,     cy,     0, lc_wall};
Point(6) = {cx + r, cy,     0, lc_wall};
Point(7) = {cx,     cy + r, 0, lc_wall};
Point(8) = {cx - r, cy,     0, lc_wall};
Point(9) = {cx,     cy - r, 0, lc_wall};

// Channel edges
Line(1) = {1, 2};  // bottom
Line(2) = {2, 3};  // right (outlet)
Line(3) = {3, 4};  // top
Line(4) = {4, 1};  // left (inlet)

// Cylinder arcs
Circle(5) = {6, 5, 7};
Circle(6) = {7, 5, 8};
Circle(7) = {8, 5, 9};
Circle(8) = {9, 5, 6};

// Surface loops
Curve Loop(1) = {1, 2, 3, 4};
Curve Loop(2) = {5, 6, 7, 8};
Plane Surface(1) = {1, 2};

// Wake refinement field (anche shifted to match cylinder offset)
Field[1] = Box;
Field[1].VIn    = lc_wake;
Field[1].VOut   = lc_far;
Field[1].XMin   = 0.25;
Field[1].XMax   = 1.5;
Field[1].YMin   = 0.06;    // shift up
Field[1].YMax   = 0.36;    // shift up
Field[1].Thickness = 0.1;

Background Field = 1;

// Physical groups - IDs matching lifex defaults
Physical Curve("inlet", 0)    = {4};
Physical Curve("outlet", 1)   = {2};
Physical Curve("cylinder", 2) = {5, 6, 7, 8};
Physical Curve("walls", 3)    = {1, 3};
Physical Surface("fluid", 100) = {1};

// Format & algorithm
Mesh.MshFileVersion = 2.2;
Mesh.Algorithm = 5;
Mesh.RecombinationAlgorithm = 3;
Recombine Surface {1};
