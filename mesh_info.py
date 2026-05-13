#!/usr/bin/env python3
"""
mesh_info.py — Analizza mesh MSH 2.2 e stampa statistiche

Uso: python3 mesh_info.py n0012_225-65_lifex.msh
"""
import sys

def analyze_mesh(msh_file):
    """Analyze a Gmsh MSH 2.2 format file"""
    
    print(f"\n{'='*60}")
    print(f"Mesh Analysis: {msh_file}")
    print(f"{'='*60}")
    
    nodes_count = 0
    elements_by_type = {}
    elements_by_tag = {}
    phys_names = {}
    
    with open(msh_file) as f:
        lines = f.readlines()
    
    # Parse file
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Parse format
        if line == '$MeshFormat':
            i += 1
            version = lines[i].strip().split()[0]
            print(f"Gmsh format version: {version}")
            i += 2  # skip to $EndMeshFormat
            continue
        
        # Parse Physical Names
        if line == '$PhysicalNames':
            i += 1
            n_phys = int(lines[i].strip())
            i += 1
            for _ in range(n_phys):
                parts = lines[i].strip().split()
                if len(parts) >= 3:
                    dim = int(parts[0])
                    tag = int(parts[1])
                    name = ' '.join(parts[2:]).strip('"')
                    phys_names[tag] = (dim, name)
                i += 1
            i += 1  # skip to $EndPhysicalNames
            continue
        
        # Parse Nodes
        if line == '$Nodes':
            i += 1
            nodes_count = int(lines[i].strip())
            print(f"Total nodes: {nodes_count:,d}")
            i += nodes_count + 2  # skip nodes and $EndNodes
            continue
        
        # Parse Elements
        if line == '$Elements':
            i += 1
            n_elements = int(lines[i].strip())
            print(f"Total elements: {n_elements:,d}\n")
            i += 1
            
            for _ in range(n_elements):
                parts = lines[i].strip().split()
                if len(parts) >= 4:
                    try:
                        elem_id = int(parts[0])
                        etype = int(parts[1])
                        ntags = int(parts[2])
                        phys_tag = int(parts[3]) if ntags > 0 else 0
                        
                        # Count by type
                        if etype not in elements_by_type:
                            elements_by_type[etype] = 0
                        elements_by_type[etype] += 1
                        
                        # Count by tag
                        if phys_tag not in elements_by_tag:
                            elements_by_tag[phys_tag] = {'count': 0, 'types': set()}
                        elements_by_tag[phys_tag]['count'] += 1
                        elements_by_tag[phys_tag]['types'].add(etype)
                    except (ValueError, IndexError):
                        pass
                i += 1
            
            i += 1  # skip $EndElements
            continue
        
        i += 1
    
    # Print Physical Names
    if phys_names:
        print("Physical Names:")
        for tag in sorted(phys_names.keys()):
            dim, name = phys_names[tag]
            print(f"  Tag {tag}: {name} (dim={dim})")
        print()
    
    # Print Element Types
    type_names = {
        1: 'line (edge)',
        2: 'triangle',
        3: 'quadrilateral',
        4: 'tetrahedron',
        8: 'second-order line'
    }
    
    print("Element Types:")
    for etype in sorted(elements_by_type.keys()):
        count = elements_by_type[etype]
        name = type_names.get(etype, f'type-{etype}')
        print(f"  Type {etype}: {count:6,d} {name}")
    print()
    
    # Print Elements by Physical Tag
    print("Elements by Physical Tag:")
    for tag in sorted(elements_by_tag.keys()):
        info = elements_by_tag[tag]
        count = info['count']
        etypes = ', '.join(str(t) for t in sorted(info['types']))
        
        # Get name if available
        name = ""
        if tag in phys_names:
            _, name = phys_names[tag]
            name = f" ({name})"
        
        print(f"  Tag {tag}{name}: {count:6,d} elements")
    
    print(f"\n{'='*60}")
    
    # Check for critical tags
    print("\nCritical Tags Check:")
    expected_tags = {1: 'inlet', 2: 'outlet', 3: 'airfoil'}
    for tag, name in expected_tags.items():
        if tag in elements_by_tag:
            count = elements_by_tag[tag]['count']
            print(f"  ✓ Tag {tag} ({name}): {count:,d} elements")
        else:
            print(f"  ✗ Tag {tag} ({name}): MISSING")
    
    if 6 in elements_by_tag:
        count = elements_by_tag[6]['count']
        print(f"  ✓ Tag 6 (fluid/volume): {count:,d} elements")
    else:
        print(f"  ✓ Tag 6 (fluid/volume): NOT REQUIRED (untagged triangles OK)")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 mesh_info.py mesh.msh")
        sys.exit(1)
    
    analyze_mesh(sys.argv[1])
