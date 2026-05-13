#!/usr/bin/env python3
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Load CSV
csv_file = Path('output/run_41478628/force_vmsles.csv')
if len(sys.argv) > 1:
    csv_file = Path(sys.argv[1])

df = pd.read_csv(csv_file)

# Create figure with two subplots
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))

# Plot C_D (drag coefficient)
ax1.plot(df['time'], df['C_D'], 'b-', linewidth=1.5)
ax1.set_xlabel('Time', fontsize=11)
ax1.set_ylabel('$C_D$ (Drag Coefficient)', fontsize=11)
ax1.set_title('Drag Coefficient vs Time', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# Plot C_L (lift coefficient)
ax2.plot(df['time'], df['C_L'], 'r-', linewidth=1.5)
ax2.set_xlabel('Time', fontsize=11)
ax2.set_ylabel('$C_L$ (Lift Coefficient)', fontsize=11)
ax2.set_title('Lift Coefficient vs Time', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
output_file = csv_file.parent / 'coefficients_plot.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f'Plot saved to {output_file}')

plt.show()
