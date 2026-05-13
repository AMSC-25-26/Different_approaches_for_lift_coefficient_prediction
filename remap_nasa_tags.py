#!/usr/bin/env python3
"""
remap_nasa_tags.py — Rimappa tag fisici mesh NASA → tag lifex

Uso: python3 remap_nasa_tags.py n0012_225-65.msh n0012_225-65_lifex.msh

Mapping:
  NASA tag 2 → lifex tag 3 (airfoil)
  NASA tag 3 → lifex tag 1 (inlet/farfield)
  NASA tag 4 → lifex tag 2 (outlet)
  NASA tag 1 (volume) → lifex tag 6 (fluid)
"""
import sys
import re

TAG_MAP = {
    1: 6,   # volume fluid → tag 6
    2: 3,   # airfoil → tag 3
    3: 1,   # farfield C-mesh → tag 1
    4: 2,   # outlet → tag 2
}

def remap(src, dst):
    with open(src) as f:
        lines = f.readlines()

    out = []
    in_physnames = False
    in_elements = False

    for line in lines:
        stripped = line.strip()

        # Handle PhysicalNames section
        if stripped == '$PhysicalNames':
            in_physnames = True
            out.append(line)
            continue
        if stripped == '$EndPhysicalNames':
            in_physnames = False
            out.append(line)
            continue

        # Handle Elements section
        if stripped == '$Elements':
            in_elements = True
            out.append(line)
            continue
        if stripped == '$EndElements':
            in_elements = False
            out.append(line)
            continue

        # Remap physical names if they exist
        if in_physnames:
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    dim = int(parts[0])
                    old_tag = int(parts[1])
                    if old_tag in TAG_MAP:
                        new_tag = TAG_MAP[old_tag]
                        rest = ' '.join(parts[2:])
                        out.append(f"{dim} {new_tag} {rest}\n")
                        continue
                except (ValueError, IndexError):
                    pass
            out.append(line)
            continue

        # Remap elements
        if in_elements:
            parts = stripped.split()
            if len(parts) < 4:
                out.append(line)
                continue
            try:
                eid = int(parts[0])
                etype = int(parts[1])
                ntags = int(parts[2])
                
                if ntags > 0 and len(parts) > 3:
                    old_phys = int(parts[3])
                    new_phys = TAG_MAP.get(old_phys, old_phys)
                    
                    # Reconstruct line with new physical tag
                    new_parts = [str(eid), str(etype), str(ntags), str(new_phys)]
                    if ntags > 1 and len(parts) > 4:
                        new_parts.extend(parts[4:])
                    new_line = ' '.join(new_parts) + '\n'
                    out.append(new_line)
                    continue
            except (ValueError, IndexError):
                pass
            
            out.append(line)
            continue

        out.append(line)

    # Create Physical Names section if it doesn't exist
    has_physnames = any('$PhysicalNames' in l for l in out)
    if not has_physnames:
        # Find where to insert PhysicalNames (after MeshFormat, before Nodes or Elements)
        insert_idx = 0
        for i, l in enumerate(out):
            if '$MeshFormat' in l:
                # Find end of MeshFormat
                for j in range(i+1, len(out)):
                    if '$EndMeshFormat' in out[j]:
                        insert_idx = j + 1
                        break
                break
        
        # Build PhysicalNames section
        phys_names = []
        phys_names.append('$PhysicalNames\n')
        phys_names.append('4\n')
        phys_names.append('1 1 "inlet"\n')
        phys_names.append('1 2 "outlet"\n')
        phys_names.append('1 3 "airfoil"\n')
        phys_names.append('2 6 "fluid"\n')
        phys_names.append('$EndPhysicalNames\n')
        
        out = out[:insert_idx] + phys_names + out[insert_idx:]

    # Write output
    with open(dst, 'w') as f:
        f.writelines(out)

    # Print statistics
    print_stats(dst)

def print_stats(msh_file):
    """Print tag statistics from remapped mesh"""
    tags = {}
    in_elem = False
    with open(msh_file) as f:
        for line in f:
            if line.strip() == '$Elements':
                in_elem = True
                continue
            if line.strip() == '$EndElements':
                in_elem = False
                break
            if in_elem:
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        etype = int(parts[1])
                        ntags = int(parts[2])
                        if ntags > 0:
                            phys_tag = int(parts[3])
                            if phys_tag not in tags:
                                tags[phys_tag] = {'count': 0, 'type': etype}
                            tags[phys_tag]['count'] += 1
                    except (ValueError, IndexError):
                        pass

    print(f"\nRemapped mesh: {msh_file}")
    print("Tag distribution:")
    for tag in sorted(tags.keys()):
        info = tags[tag]
        etype_name = {1: 'edge', 2: 'triangle', 3: 'quad'}
        fallback_type = 'type-' + str(info['type'])
        print(f"  Tag {tag}: {info['count']:6d} {etype_name.get(info['type'], fallback_type)}")
    print(f"Expected tags: 1=inlet, 2=outlet, 3=airfoil, 6=fluid")

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python3 remap_nasa_tags.py input.msh output.msh")
        sys.exit(1)
    
    src = sys.argv[1]
    dst = sys.argv[2]
    
    print(f"Reading: {src}")
    remap(src, dst)
    print(f"Written: {dst}\n")
