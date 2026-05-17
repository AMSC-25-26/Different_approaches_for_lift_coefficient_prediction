import sys
import meshio
import numpy as np

def check_jacobians(mesh_file):
    mesh = meshio.read(mesh_file)
    points = mesh.points
    
    # Check all quads
    quads = None
    for cell_block in mesh.cells:
        if cell_block.type == 'quad':
            quads = cell_block.data
            break
            
    if quads is None:
        print("No quads found.")
        return
        
    num_inverted = 0
    min_area = float('inf')
    
    for idx, q in enumerate(quads):
        # A quad has 4 points: p0, p1, p2, p3
        # For a standard quad (0,1,2,3), the signed area can be approximated by triangles (0,1,2) and (0,2,3)
        # or checking the cross products of edges.
        p0, p1, p2, p3 = points[q[0]], points[q[1]], points[q[2]], points[q[3]]
        
        # Cross product of (p1-p0) x (p2-p1)
        cross1 = np.cross(p1[:2]-p0[:2], p2[:2]-p1[:2])
        # (p2-p1) x (p3-p2)
        cross2 = np.cross(p2[:2]-p1[:2], p3[:2]-p2[:2])
        # (p3-p2) x (p0-p3)
        cross3 = np.cross(p3[:2]-p2[:2], p0[:2]-p3[:2])
        # (p0-p3) x (p1-p0)
        cross4 = np.cross(p0[:2]-p3[:2], p1[:2]-p0[:2])
        
        # If any cross product is negative (assuming counter-clockwise orientation), it's non-convex or inverted
        # We just check the area: 0.5 * cross((p2-p0), (p3-p1))
        diag1 = p2[:2] - p0[:2]
        diag2 = p3[:2] - p1[:2]
        area = 0.5 * np.cross(diag1, diag2)
        
        min_area = min(min_area, area)
        
        # Also check if it's tangled
        if cross1 < 0 or cross2 < 0 or cross3 < 0 or cross4 < 0:
            if area > 0 and (cross1 > 0 or cross2 > 0 or cross3 > 0 or cross4 > 0):
                # Mixed signs means the quad is non-convex / tangled
                num_inverted += 1
            elif area <= 0:
                num_inverted += 1
                
    print(f"Total quads: {len(quads)}")
    print(f"Number of inverted/non-convex quads: {num_inverted}")
    print(f"Minimum signed area: {min_area}")
    
if __name__ == '__main__':
    check_jacobians(sys.argv[1])
