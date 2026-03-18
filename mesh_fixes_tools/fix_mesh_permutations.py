import sys
import itertools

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

    bad_count = 0
    fixed_count = 0
    for eid, nlist in elements.items():
        area = quad_area(nlist)
        if area <= 1e-12:
            bad_count += 1
            print(f"Element {eid} is inverted. Original area: {area}")
            # Try all permutations to un-bowtie
            best_p = None
            best_area = -1e9
            for p in itertools.permutations(nlist):
                p_area = quad_area(p)
                if p_area > best_area:
                    best_area = p_area
                    best_p = p
            
            if best_area > 1e-12:
                elements[eid] = list(best_p)
                print(f"  Fixed! New order: {best_p} (Area: {best_area})")
                fixed_count += 1
            else:
                print(f"  FAILED to fix by permutation. Best area: {best_area}")

    print(f"Found {bad_count} bad elements. Fixed {fixed_count}.")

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
