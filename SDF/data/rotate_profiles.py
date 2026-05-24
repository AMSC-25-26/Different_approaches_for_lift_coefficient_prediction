import os
import math

baseline_files = ["naca0006.dat", "naca0008.dat", "naca0010.dat", "n0012.dat", "naca0018.dat"]
data_dir = "/Users/giuliodonninelli/Documents/shared-folder/Ice_acceleration_model_on_airplane_wing/SDF/data"

for filename in baseline_files:
    filepath = os.path.join(data_dir, filename)
    if not os.path.exists(filepath):
        print(f"Warning: {filename} not found!")
        continue
        
    with open(filepath, "r") as f:
        lines = f.readlines()
        
    header_count = 3 if filename == "n0012.dat" else 1
    
    # Generate for angles -14 to 14
    for alpha in range(-14, 15):
        rad = math.radians(alpha)
        
        name_part, ext = os.path.splitext(filename)
        output_filename = f"{name_part}_alpha_{alpha}{ext}"
        output_filepath = os.path.join(data_dir, output_filename)
        
        with open(output_filepath, "w") as out_f:
            # Write header lines unchanged
            for i in range(header_count):
                out_f.write(lines[i])
                
            # Process remaining lines
            for line in lines[header_count:]:
                line_stripped = line.strip()
                if not line_stripped:
                    # Keep empty lines
                    out_f.write(line)
                    continue
                
                parts = line_stripped.split()
                if len(parts) >= 2:
                    try:
                        x = float(parts[0])
                        z = float(parts[1])
                        # Rotation around leading edge (0,0)
                        # x' = x * cos(alpha) + z * sin(alpha)
                        # z' = -x * sin(alpha) + z * cos(alpha)
                        x_rot = x * math.cos(rad) + z * math.sin(rad)
                        z_rot = -x * math.sin(rad) + z * math.cos(rad)
                        
                        # Preserve formatting style (leading spaces, decimal places)
                        if filename == "n0012.dat":
                            out_f.write(f" {x_rot:.7f} {z_rot:.7f}\n")
                        else:
                            out_f.write(f" {x_rot:.6f} {z_rot:.6f}\n")
                    except ValueError:
                        # Write non-coordinate lines as is
                        out_f.write(line)
                else:
                    out_f.write(line)

print("Rotation generation complete!")
