"""
Group 1 example: reduced states and entanglement.

Run from the oqs-starter/ folder:
    python examples/example_g1.py

Prints the checks for Tasks 3-5 and saves two figures to figures/.
"""

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")                     # save figures without opening windows
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))             # lets us import oqs from the repo root
from oqs import states

np.set_printoptions(precision=4, suppress=True)
DIMS = (2, 2)


# -----------------------------------------------------------------------------
# Task 3: Bell state |Phi+>, reduced state should be I/2
# -----------------------------------------------------------------------------
print("Task 3: Bell state |Phi+> = (|00> + |11>)/sqrt(2)")

rho_bell = states.density(states.bell_state("phi+"))
rho_A = states.partial_trace(rho_bell, DIMS, keep=0)

print("rho_A = Tr_B(rho) =\n", rho_A.real)
print("rho_A == I/2 :", np.allclose(rho_A, states.I2 / 2))
print(f"purity  = {states.purity(rho_A):.4f}   (expected 0.5)")
print(f"entropy = {states.entropy(rho_A):.4f} bits (expected 1.0)")


# -----------------------------------------------------------------------------
# Tasks 4 and 5: |psi(theta)> = cos(theta)|00> + sin(theta)|11>
# -----------------------------------------------------------------------------
thetas = np.linspace(0, np.pi / 4, 101)
purities, entropies, pt_eigs = [], [], []

for theta in thetas:
    rho_AB = states.density(states.parameterized_two_qubit_state(theta))
    rho_A = states.partial_trace(rho_AB, DIMS, keep=0)

    purities.append(states.purity(rho_A))
    entropies.append(states.entropy(rho_A))
    pt_eigs.append(states.partial_transpose_eigenvalues(rho_AB, DIMS, subsystem=1))

purities, entropies, pt_eigs = map(np.array, (purities, entropies, pt_eigs))

# Analytic results: rho_A = diag(c^2, s^2), with c = cos(theta), s = sin(theta)
c2, s2 = np.cos(thetas) ** 2, np.sin(thetas) ** 2
purity_exact = c2**2 + s2**2
with np.errstate(divide="ignore", invalid="ignore"):
    entropy_exact = -np.nan_to_num(c2 * np.log2(c2)) - np.nan_to_num(s2 * np.log2(s2))
lam_min_exact = -0.5 * np.sin(2 * thetas)

print("\nTasks 4-5: sweep over 0 <= theta <= pi/4")
print(f"max purity error   = {np.max(abs(purities - purity_exact)):.1e}")
print(f"max entropy error  = {np.max(abs(entropies - entropy_exact)):.1e}")
print(f"max lambda_min err = {np.max(abs(pt_eigs[:, 0] - lam_min_exact)):.1e}")

print(f"\n{'theta/pi':>8} {'purity':>8} {'S (bits)':>9} {'min eig PT':>11}")
for i in range(0, len(thetas), 25):
    print(f"{thetas[i] / np.pi:8.4f} {purities[i]:8.4f} {entropies[i]:9.4f} {pt_eigs[i, 0]:+11.4f}")


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------
fig_dir = ROOT / "figures"
fig_dir.mkdir(exist_ok=True)
x = thetas / np.pi

# Figure 1: purity and entropy of rho_A
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, purities, lw=2, label=r"Purity Tr$(\rho_A^2)$")
ax.plot(x, entropies, lw=2, label=r"Entropy $S(\rho_A)$ [bits]")
ax.plot(x, purity_exact, "k--", lw=1, label="Analytic")
ax.plot(x, entropy_exact, "k--", lw=1)
ax.set_xlabel(r"$\theta / \pi$")
ax.set_ylabel("Purity, entropy")
ax.set_title(r"Reduced state of $\cos\theta|00\rangle + \sin\theta|11\rangle$")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "g1_purity_entropy.png", dpi=200)

# Figure 2: eigenvalues of the partial transpose
fig, ax = plt.subplots(figsize=(7, 4))
for k in range(4):
    ax.plot(x, pt_eigs[:, k], lw=2, label=rf"$\lambda_{k + 1}$")
ax.plot(x, lam_min_exact, "k--", lw=1, label=r"$-\frac{1}{2}\sin 2\theta$")
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel(r"$\theta / \pi$")
ax.set_ylabel(r"Eigenvalues of $\rho_{AB}^{T_B}$")
ax.set_title("Partial transpose spectrum (negative = entangled)")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(fig_dir / "g1_partial_transpose.png", dpi=200)

print("\nSaved figures/g1_purity_entropy.png and figures/g1_partial_transpose.png")
