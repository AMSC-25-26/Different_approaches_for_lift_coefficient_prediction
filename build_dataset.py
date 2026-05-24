import os
import glob
import numpy as np
import pandas as pd

dataset_dir = "/Users/giuliodonninelli/Documents/shared-folder/Ice_acceleration_model_on_airplane_wing/dataset"
sdf_data_dir = "/Users/giuliodonninelli/Documents/shared-folder/Ice_acceleration_model_on_airplane_wing/SDF/data"

summary_files = glob.glob(os.path.join(dataset_dir, "summary_*.txt"))

X_sdf = []
X_scalars = [] # (reynolds, angle)
Y_cl = []
metadata = [] # (naca, original_csv_path)

for summary_file in summary_files:
    print(f"Processing {summary_file}")
    df = pd.read_csv(summary_file)
    for index, row in df.iterrows():
        csv_path = row['csv_path']
        reynolds = float(row['reynolds'])
        angle = float(row['angle'])
        cl = float(row['mean_last10pct_C_L'])
        
        # Extract NACA from csv_path, typically looks like "naca0006/..."
        naca_id = csv_path.split('/')[0]
        
        # Mapping for naming convention in SDF matrices
        if naca_id == "naca0012":
            matrix_prefix = "n0012"
        else:
            matrix_prefix = naca_id
            
        if angle.is_integer():
            angle_str = str(int(angle))
        else:
            angle_str = str(angle)
            
        matrix_filename = f"{matrix_prefix}_alpha_{angle_str}_matrix.txt"
        matrix_filepath = os.path.join(sdf_data_dir, matrix_filename)
        
        if not os.path.exists(matrix_filepath):
            print(f"Warning: Matrix not found: {matrix_filepath}")
            continue
            
        # Load the matrix
        try:
            sdf_matrix = np.loadtxt(matrix_filepath)
        except Exception as e:
            print(f"Error loading {matrix_filepath}: {e}")
            continue
            
        X_sdf.append(sdf_matrix)
        X_scalars.append([reynolds, angle])
        Y_cl.append(cl)
        metadata.append([naca_id, csv_path])

X_sdf = np.array(X_sdf, dtype=np.float32)
X_scalars = np.array(X_scalars, dtype=np.float32)
Y_cl = np.array(Y_cl, dtype=np.float32)
metadata = np.array(metadata, dtype=str)

print("Dataset shapes:")
print(f"X_sdf: {X_sdf.shape}")
print(f"X_scalars: {X_scalars.shape}")
print(f"Y_cl: {Y_cl.shape}")

output_path = os.path.join(dataset_dir, "cnn_dataset.npz")
np.savez_compressed(output_path, 
                    X_sdf=X_sdf, 
                    X_scalars=X_scalars, 
                    Y_cl=Y_cl, 
                    metadata=metadata)

print(f"Dataset successfully saved to {output_path}")
