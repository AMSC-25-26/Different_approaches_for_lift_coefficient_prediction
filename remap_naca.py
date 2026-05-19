#!/usr/bin/env python3
import sys

TAG_MAP = {
    1: 3,  # airfoil -> tag 3
    2: 1,  # inlet -> tag 1
    3: 2,  # outlet -> tag 2
    4: 1,  # top -> tag 1
    5: 1,  # bottom -> tag 1
    6: 6,  # Domain -> tag 6
}

def remap(src, dst):
    with open(src) as f:
        lines = f.readlines()

    out = []
    in_physnames = False
    in_elements = False

    for line in lines:
        stripped = line.strip()

        if stripped == '$PhysicalNames':
            in_physnames = True
            out.append(line)
            continue
        if stripped == '$EndPhysicalNames':
            in_physnames = False
            out.append(line)
            continue
        if stripped == '$Elements':
            in_elements = True
            out.append(line)
            continue
        if stripped == '$EndElements':
            in_elements = False
            out.append(line)
            continue

        if in_physnames:
            parts = stripped.split()
            if len(parts) >= 2:
                try:
                    dim = int(parts[0])
                    old_tag = int(parts[1])
                    if old_tag in TAG_MAP:
                        new_tag = TAG_MAP[old_tag]
                        # For the legend, we only want unique tags in the output
                        # We'll handle the physical names block manually later to avoid duplicates
                        continue 
                except (ValueError, IndexError):
                    pass
            out.append(line)
            continue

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
                    new_parts = [str(eid), str(etype), str(ntags), str(new_phys)]
                    if ntags > 1 and len(parts) > 4:
                        new_parts.extend(parts[4:])
                    out.append(' '.join(new_parts) + '\n')
                    continue
            except (ValueError, IndexError):
                pass

        out.append(line)

    # Insert clean PhysicalNames
    insert_idx = 0
    for i, l in enumerate(out):
        if '$EndMeshFormat' in l:
            insert_idx = i + 1
            break
    
    phys_names = [
        '$PhysicalNames\n',
        '4\n',
        '1 1 "inlet"\n',
        '1 2 "outlet"\n',
        '1 3 "airfoil"\n',
        '2 6 "fluid"\n',
        '$EndPhysicalNames\n'
    ]
    
    # Remove existing (potentially empty) PhysicalNames block
    clean_out = []
    skip = False
    for l in out:
        if '$PhysicalNames' in l: skip = True
        if not skip: clean_out.append(l)
        if '$EndPhysicalNames' in l: skip = False

    final_out = clean_out[:insert_idx] + phys_names + clean_out[insert_idx:]

    with open(dst, 'w') as f:
        f.writelines(final_out)
    print(f"Mesh saved to {dst}")

if __name__ == '__main__':
    remap(sys.argv[1], sys.argv[2])
