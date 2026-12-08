# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 15:40:19 2026

@author: TD275415
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Directory containing the saved files
folder = Path(".")

# Exact k vector used in the simulation
k_vec = np.linspace(0.1, 1., 10)

omega_r_vec = []
gamma_vec = []

for k in k_vec:

    omega_r_file = folder / f"omegar_POS_03_camenen07_k_{k}.npy"
    gamma_file = folder / f"gamma_POS_03_camenen07_k_{k}.npy"

    omega_r = np.load(omega_r_file)
    gamma = np.load(gamma_file)

    omega_r_vec.append(omega_r[0])
    gamma_vec.append(gamma[0])

omega_r_vec = np.array(omega_r_vec)
gamma_vec = np.array(gamma_vec)

print("Nombre de points :", len(k_vec))
print("Valeurs de k :", k_vec)
# Convert to numpy arrays
k_vec = np.array(k_vec)
omega_r_vec = np.array(omega_r_vec)
gamma_vec = np.array(gamma_vec)

# Sort by increasing k
indices = np.argsort(k_vec)

k_vec = k_vec[indices]
omega_r_vec = omega_r_vec[indices]
gamma_vec = gamma_vec[indices]

# Plot
plt.figure(figsize=(7, 5))

plt.plot(k_vec, omega_r_vec, "o-", label=r"$\omega_r$")
plt.plot(k_vec, gamma_vec, "s-", label=r"$\gamma$")

plt.xlabel(r"$k_y\rho_i$", fontsize=14)
plt.ylabel(r"$\omega_r,\ \gamma$", fontsize=14)

plt.axhline(0, color="black", linewidth=0.8)
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("frequencies_vs_ky.png", dpi=300)
plt.show()