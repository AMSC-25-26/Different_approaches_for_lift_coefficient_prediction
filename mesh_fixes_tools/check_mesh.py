import sys

def check_and_fix_msh(filename, out_filename):
    with open(filename, 'r') as f:
        lines = f.read().splitlines()
    
    nodes = {}
    elements = {}
    
    reading_nodes = False
    reading_elems = False
    
    node_idx = 0
    elem_idx = 0
    
    for i, line in enumerate(lines):
        if line == '$Nodes':
            reading_nodes = True
            node_idx = i + 1
            continue
        if line == '$EndNodes':
            reading_nodes = False
            continue
        if line == '$Elements':
            reading_elems = True
            elem_idx = i + 1
            continue
        if line == '$EndElements':
            reading_elems = False
            continue
            
        if reading_nodes and i > node_idx:
            parts = line.split()
            if len(parts) >= 4:
                nodes[int(parts[0])] = [float(parts[1]), float(parts[2]), float(parts[3])]
                
        if reading_elems and i > elem_idx:
            parts = line.split()
            if len(parts) >= 6:
                elem_type = int(parts[1])
                # 3 is 4-node quadrangle in gmsh
                if elem_type == 3:
                    num_tags = int(parts[2])
                    node_list = [int(p) for p in parts[3+num_tags:]]
                    elements[int(parts[0])] = node_list

    print(f"Read {len(nodes)} nodes and {len(elements)} quads.")
    
    def cross(v1, v2):
        return v1[0]*v2[1] - v1[1]*v2[0]

    def sub(p1, p2):
        return [p1[0]-p2[0], p1[1]-p2[1]]

    def quad_area(n1, n2, n3, n4):
        p1 = nodes[n1]
        p2 = nodes[n2]
        p3 = nodes[n3]
        p4 = nodes[n4]
        
        # Cross products of consecutive edges
        c1 = cross(sub(p2, p1), sub(p3, p2))
        c2 = cross(sub(p3, p2), sub(p4, p3))
        c3 = cross(sub(p4, p3), sub(p1, p4))
        c4 = cross(sub(p1, p4), sub(p2, p1))
        
        return min(c1, c2, c3, c4), p1, p2, p3, p4
    
    fixed_count = 0
    for eid, nlist in elements.items():
        min_c, p1, p2, p3, p4 = quad_area(nlist[0], nlist[1], nlist[2], nlist[3])
        if min_c <= 1e-12:
            print(f"Element {eid} might be inverted/distorted. min cross = {min_c}")
            cx = (p1[0]+p2[0]+p3[0]+p4[0])/4
            cy = (p1[1]+p2[1]+p3[1]+p4[1])/4
            print(f"  Center: [{cx}, {cy}]")
            # Let's slightly pull the nodes towards outwards or average them to fix
            # For a simple fix, let's just apply a tiny Laplacian smoothing to these nodes
            pass

    # We can perform a few passes of Laplacian smoothing on ALL nodes 
    # except boundary nodes to fix inverted elements.
    # Boundary nodes: nodes that belong to element type 1 (2-node line)
    boundary_nodes = set()
    for i, line in enumerate(lines):
        if line == '$Elements':
            reading_elems = True
            elem_idx = i + 1
            continue
        if line == '$EndElements':
            reading_elems = False
            continue
        if reading_elems and i > elem_idx:
            parts = line.split()
            if len(parts) >= 6:
                elem_type = int(parts[1])
                # 1 is 2-node line
                if elem_type == 1:
                    num_tags = int(parts[2])
                    node_list = [int(p) for p in parts[3+num_tags:]]
                    boundary_nodes.update(node_list)

    print(f"Found {len(boundary_nodes)} boundary nodes.")
    
    # Node to elements adjacency
    node_to_neighbors = {nid: set() for nid in nodes}
    for eid, nlist in elements.items():
        for i in range(4):
            n_curr = nlist[i]
            n_next = nlist[(i+1)%4]
            n_prev = nlist[(i-1)%4]
            node_to_neighbors[n_curr].add(n_next)
            node_to_neighbors[n_curr].add(n_prev)
            
    # Smooth
    for it in range(5):
        new_nodes = {}
        for nid, pos in nodes.items():
            if nid in boundary_nodes:
                new_nodes[nid] = pos
            else:
                neighbors = node_to_neighbors[nid]
                if not neighbors:
                    new_nodes[nid] = pos
                    continue
                sx, sy = 0.0, 0.0
                for nn in neighbors:
                    sx += nodes[nn][0]
                    sy += nodes[nn][1]
                new_nodes[nid] = [sx/len(neighbors), sy/len(neighbors), pos[2]]
        nodes = new_nodes
        
    # Check again
    bad_count = 0
    for eid, nlist in elements.items():
        min_c, p1, p2, p3, p4 = quad_area(nlist[0], nlist[1], nlist[2], nlist[3])
        if min_c <= 1e-12:
            bad_count += 1
            
    print(f"After smoothing, {bad_count} bad elements.")
    
    # Write back
    with open(out_filename, 'w') as f:
        reading_nodes = False
        for i, line in enumerate(lines):
            if line == '$Nodes':
                f.write(line + '\n')
                reading_nodes = True
                f.write(lines[i+1] + '\n') # num nodes
                continue
            if line == '$EndNodes':
                reading_nodes = False
                f.write(line + '\n')
                continue
                
            if reading_nodes and i > node_idx:
                parts = line.split()
                if len(parts) >= 4:
                    nid = int(parts[0])
                    pos = nodes[nid]
                    f.write(f"{nid} {pos[0]:.16e} {pos[1]:.16e} {pos[2]:.16e}\n")
            else:
                if not reading_nodes:
                    f.write(line + '\n')

check_and_fix_msh('src/mesh/airfoil_2d.msh', 'src/mesh/airfoil_2d_fixed.msh')
