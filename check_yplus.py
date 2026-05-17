import sys
import math

def check_mesh_yplus(msh_file, Re=6e6):
    print(f"\nAnalyzing: {msh_file}")
    
    nodes = {}
    airfoil_edges = []
    volume_quads = []
    
    with open(msh_file, 'r') as f:
        content = f.read()
        
    # Parse nodes
    try:
        nodes_part = content.split('$Nodes')[1].split('$EndNodes')[0].strip().split('\n')
        num_nodes = int(nodes_part[0])
        for line in nodes_part[1:]:
            parts = line.split()
            if len(parts) >= 4:
                nodes[int(parts[0])] = [float(parts[1]), float(parts[2])]
    except IndexError:
        print("Error parsing $Nodes section.")
        return
            
    # Parse elements
    try:
        elem_part = content.split('$Elements')[1].split('$EndElements')[0].strip().split('\n')
        num_elems = int(elem_part[0])
        
        for line in elem_part[1:]:
            parts = [int(p) for p in line.split()]
            if len(parts) < 4: continue
            etype = parts[1]
            ntags = parts[2]
            phys_tag = parts[3]
            node_indices = parts[3+ntags:]
            
            if etype == 1 and phys_tag == 3: # Line element on airfoil
                airfoil_edges.append(node_indices)
            elif etype == 3: # Quad element
                volume_quads.append(node_indices)
    except IndexError:
        print("Error parsing $Elements section.")
        return
            
    if not airfoil_edges:
        print("No airfoil boundary (Tag 3) found.")
        return

    # For each airfoil edge, find the quad that contains it
    edge_to_nodes = {tuple(sorted(e)): e for e in airfoil_edges}
    
    dy_list = []
    for quad in volume_quads:
        quad_edges = [
            tuple(sorted([quad[0], quad[1]])),
            tuple(sorted([quad[1], quad[2]])),
            tuple(sorted([quad[2], quad[3]])),
            tuple(sorted([quad[3], quad[0]]))
        ]
        
        for i, qe in enumerate(quad_edges):
            if qe in edge_to_nodes:
                if i == 0: # edge 0-1, opposite is 2-3
                    p1, p2, p3, p4 = nodes[quad[0]], nodes[quad[1]], nodes[quad[2]], nodes[quad[3]]
                elif i == 1: # edge 1-2, opposite is 3-0
                    p1, p2, p3, p4 = nodes[quad[1]], nodes[quad[2]], nodes[quad[3]], nodes[quad[0]]
                elif i == 2: # edge 2-3, opposite is 0-1
                    p1, p2, p3, p4 = nodes[quad[2]], nodes[quad[3]], nodes[quad[0]], nodes[quad[1]]
                else: # edge 3-0, opposite is 1-2
                    p1, p2, p3, p4 = nodes[quad[3]], nodes[quad[0]], nodes[quad[1]], nodes[quad[2]]
                
                # Center of wall edge
                p_wall = [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2]
                # Center of opposite edge
                p_opp = [(p3[0] + p4[0]) / 2, (p3[1] + p4[1]) / 2]
                
                dy = math.sqrt((p_opp[0] - p_wall[0])**2 + (p_opp[1] - p_wall[1])**2)
                dy_list.append(dy)

    if not dy_list:
        print("Could not calculate cell heights near wall.")
        return

    min_dy = min(dy_list)
    max_dy = max(dy_list)
    avg_dy = sum(dy_list) / len(dy_list)
    
    utau_uinf = 0.036
    yplus_factor = utau_uinf * Re
    
    print(f"Cell height near wall (dy):")
    print(f"  Min: {min_dy:.2e}")
    print(f"  Max: {max_dy:.2e}")
    print(f"  Avg: {avg_dy:.2e}")
    print(f"Estimated y+ (at Re={Re:.1e}, Uinf=1):")
    print(f"  Min y+: {min_dy * yplus_factor:.4f}")
    print(f"  Max y+: {max_dy * yplus_factor:.4f}")
    print(f"  Avg y+: {avg_dy * yplus_factor:.4f}")

if __name__ == "__main__":
    import sys
    re_val = 6e6
    files = []
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--re' and i + 1 < len(sys.argv):
            re_val = float(sys.argv[i+1])
            i += 2
        else:
            files.append(sys.argv[i])
            i += 1
            
    for f in files:
        check_mesh_yplus(f, Re=re_val)
