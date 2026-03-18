import sys

def fix_msh(filename, out_filename):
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
                if elem_type == 3:
                    num_tags = int(parts[2])
                    node_list = [int(p) for p in parts[3+num_tags:]]
                    elements[int(parts[0])] = node_list

    def cross(v1, v2):
        return v1[0]*v2[1] - v1[1]*v2[0]

    def sub(p1, p2):
        return [p1[0]-p2[0], p1[1]-p2[1]]

    def quad_area(nvals):
        p1 = nodes[nvals[0]]
        p2 = nodes[nvals[1]]
        p3 = nodes[nvals[2]]
        p4 = nodes[nvals[3]]
        
        c1 = cross(sub(p2, p1), sub(p3, p2))
        c2 = cross(sub(p3, p2), sub(p4, p3))
        c3 = cross(sub(p4, p3), sub(p1, p4))
        c4 = cross(sub(p1, p4), sub(p2, p1))
        
        return min(c1, c2, c3, c4)

    # Node to elements adjacency
    node_to_elems = {nid: [] for nid in nodes}
    for eid, nlist in elements.items():
        for n in nlist:
            node_to_elems[n].append(eid)
            
    # Function to try fixing a node
    def try_fix_node(nid, dx, dy):
        old_pos = list(nodes[nid])
        nodes[nid][0] += dx
        nodes[nid][1] += dy
        
        # Check all connected elements
        ok = True
        min_area = float('inf')
        for eid in node_to_elems[nid]:
            area = quad_area(elements[eid])
            min_area = min(min_area, area)
            if area <= 1e-12:
                ok = False
                break
        
        if ok:
            print(f"Fixed node {nid}! New min area of connected: {min_area}")
            return True
        else:
            nodes[nid] = old_pos
            return False

    # For node 413, let's try moving it in a grid around its current position to find a valid spot
    # Node 413 is at [0.998909, 0.001381]
    
    def grid_search_fix(nid, span, steps):
        print(f"Searching fix for node {nid}...")
        for i in range(-steps, steps+1):
            for j in range(-steps, steps+1):
                dx = i * span / steps
                dy = j * span / steps
                if dx == 0 and dy == 0: continue
    import random
    
    def random_fix(nid1, nid2, n_attempts, span):
        print(f"Randomly searching fix for {nid1} and {nid2}...")
        orig_1 = list(nodes[nid1])
        orig_2 = list(nodes[nid2])
        for _ in range(n_attempts):
            nodes[nid1][0] = orig_1[0] + (random.random() - 0.5) * span
            nodes[nid1][1] = orig_1[1] + (random.random() - 0.5) * span
            nodes[nid2][0] = orig_2[0] + (random.random() - 0.5) * span
            nodes[nid2][1] = orig_2[1] + (random.random() - 0.5) * span
            
            # Check all connected elements
            ok = True
            min_area = float('inf')
            connected_elems = set(node_to_elems[nid1]) | set(node_to_elems[nid2])
            for eid in connected_elems:
                area = quad_area(elements[eid])
                min_area = min(min_area, area)
                if area <= 1e-12:
                    ok = False
                    break
            
            if ok:
                print(f"Fixed {nid1} and {nid2}! New min area: {min_area}")
                return True
                
        # Revert
        nodes[nid1] = orig_1
        nodes[nid2] = orig_2
        print(f"Failed to fix {nid1} and {nid2}!")
        return False
        
    random_fix(11789, 11790, 50000, 0.008)
    # Ensure 413 is fixed (from previous grid search logic)
    grid_search_fix(413, 0.003, 50)
    
    # Check bad elements count
    bad_count = 0
    for eid, nlist in elements.items():
        if quad_area(nlist) <= 1e-12:
            bad_count += 1
    print(f"Total invalid elements remaining: {bad_count}")

    
    # Write back
    with open(out_filename, 'w') as f:
        reading_nodes = False
        for i, line in enumerate(lines):
            if line == '$Nodes':
                f.write(line + '\n')
                reading_nodes = True
                f.write(lines[i+1] + '\n')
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
            elif not reading_nodes:
                if line == '$Elements':
                    f.write(line + '\n')
                    reading_elems_out = True
                    continue
                if line == '$EndElements':
                    reading_elems_out = False
                    f.write(line + '\n')
                    continue
                if 'reading_elems_out' in locals() and reading_elems_out and len(line.split()) >= 6:
                    parts = line.split()
                    if int(parts[1]) == 3: # quad
                        eid = int(parts[0])
                        if eid in elements:
                            nlist = elements[eid]
                            out_line = " ".join(parts[:3+int(parts[2])]) + " " + " ".join(str(n) for n in nlist)
                            f.write(out_line + '\n')
                            continue
                f.write(line + '\n')

fix_msh('src/mesh/airfoil_2d.msh', 'src/mesh/airfoil_2d_fixed.msh')
