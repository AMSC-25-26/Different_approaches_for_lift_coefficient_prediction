import sys

def check_boundary_extent(msh_file):
    print(f"\nAnalyzing boundary extent: {msh_file}")
    
    nodes = {}
    tag_extents = {}
    tag_names = {1: 'inlet', 2: 'outlet', 3: 'airfoil'}
    
    with open(msh_file, 'r') as f:
        content = f.read()
        
    # Parse nodes
    nodes_part = content.split('$Nodes')[1].split('$EndNodes')[0].strip().split('\n')
    for line in nodes_part[1:]:
        parts = line.split()
        if len(parts) >= 4:
            nodes[int(parts[0])] = (float(parts[1]), float(parts[2]))
            
    # Parse elements
    elem_part = content.split('$Elements')[1].split('$EndElements')[0].strip().split('\n')
    for line in elem_part[1:]:
        parts = [int(p) for p in line.split()]
        if len(parts) < 4: continue
        etype = parts[1]
        ntags = parts[2]
        phys_tag = parts[3]
        node_indices = parts[3+ntags:]
        
        if etype == 1: # Line element (boundary)
            if phys_tag not in tag_extents:
                tag_extents[phys_tag] = {'min_x': float('inf'), 'max_x': float('-inf'),
                                        'min_y': float('inf'), 'max_y': float('-inf')}
            
            for ni in node_indices:
                x, y = nodes[ni]
                tag_extents[phys_tag]['min_x'] = min(tag_extents[phys_tag]['min_x'], x)
                tag_extents[phys_tag]['max_x'] = max(tag_extents[phys_tag]['max_x'], x)
                tag_extents[phys_tag]['min_y'] = min(tag_extents[phys_tag]['min_y'], y)
                tag_extents[phys_tag]['max_y'] = max(tag_extents[phys_tag]['max_y'], y)

    print(f"{'Tag':<10} {'Name':<10} {'Min X':<10} {'Max X':<10} {'Min Y':<10} {'Max Y':<10}")
    for tag in sorted(tag_extents.keys()):
        ext = tag_extents[tag]
        name = tag_names.get(tag, 'unknown')
        print(f"{tag:<10} {name:<10} {ext['min_x']:<10.2f} {ext['max_x']:<10.2f} {ext['min_y']:<10.2f} {ext['max_y']:<10.2f}")

if __name__ == "__main__":
    check_boundary_extent(sys.argv[1])
