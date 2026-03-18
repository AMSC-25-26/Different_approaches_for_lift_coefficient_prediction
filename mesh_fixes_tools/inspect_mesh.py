import sys

def inspect_msh(filename):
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

    def cross(v1, v2):
        return v1[0]*v2[1] - v1[1]*v2[0]

    def sub(p1, p2):
        return [p1[0]-p2[0], p1[1]-p2[1]]

    def quad_area(n1, n2, n3, n4):
        p1 = nodes[n1]
        p2 = nodes[n2]
        p3 = nodes[n3]
        p4 = nodes[n4]
        
        c1 = cross(sub(p2, p1), sub(p3, p2))
        c2 = cross(sub(p3, p2), sub(p4, p3))
        c3 = cross(sub(p4, p3), sub(p1, p4))
        c4 = cross(sub(p1, p4), sub(p2, p1))
        
        return min(c1, c2, c3, c4), p1, p2, p3, p4
    
    for target in [6176, 15149]:
        if target in elements:
            nlist = elements[target]
            print(f"Element {target} nodes: {nlist}")
            for n in nlist:
                print(f"  Node {n}: {nodes[n]}")
            min_c, p1, p2, p3, p4 = quad_area(*nlist)
            print(f"  min cross: {min_c}")
            
inspect_msh('src/mesh/airfoil_2d.msh')
