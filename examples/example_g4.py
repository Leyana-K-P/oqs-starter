# example_g4.py  (group 4)
# run from the repository root:  python examples/example_g4.py --help
# units: hbar = 1, g and kappa in 1/time (t in units of 1/g when g = 1)
# writes three figures to figures/Group-4/g4_<tag>_*.png and prints an accuracy summary

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oqs.dilation import (unitary_from_hermitian, reduced_evolution, kraus_from_unitary,
                          interaction_hamiltonian)
from oqs.channels import apply_kraus        # group 2
from oqs.lindblad import evolve             # group 3


def qubit_ket(theta, phi):
    """cos(theta/2)|0> + e^{i phi} sin(theta/2)|1>; theta, phi in radians; returns (2,) ket"""
    return np.array([np.cos(theta / 2), np.exp(1j * phi) * np.sin(theta / 2)], dtype=complex)


def coherence_exact(times, g, rho01_0, env_ket):
    """exact rho_01(t) = rho_01(0) (|a|^2 e^{-2igt} + |b|^2 e^{2igt}) for |e> = a|0> + b|1>"""
    a2, b2 = np.abs(env_ket) ** 2
    return rho01_0 * (a2 * np.exp(-2j * g * times) + b2 * np.exp(2j * g * times))


def main():
    p = argparse.ArgumentParser(description="Group 4: reduced dynamics of a qubit coupled to a qubit environment")
    p.add_argument("--g", type=float, default=1.0, help="coupling g (default 1)")
    p.add_argument("--theta", type=float, default=np.pi / 2, help="system Bloch polar angle (default pi/2 = |+>)")
    p.add_argument("--phi", type=float, default=0.0, help="system Bloch azimuth (default 0)")
    p.add_argument("--env-theta", type=float, default=np.pi / 2, help="environment polar angle (default pi/2 = |+>)")
    p.add_argument("--env-phi", type=float, default=0.0, help="environment azimuth (default 0)")
    p.add_argument("--tmax", type=float, default=6.0, help="final time (default 6)")
    p.add_argument("--nt", type=int, default=601, help="number of time points (default 601)")
    p.add_argument("--kappa", type=float, default=None, help="GKLS dephasing rate for comparison (default = g)")
    p.add_argument("--tag", type=str, default="default", help="label for output file names")
    a = p.parse_args()

    kappa = a.g if a.kappa is None else a.kappa
    figdir = ROOT / "figures" / "Group-4"
    figdir.mkdir(parents=True, exist_ok=True)

    times = np.linspace(0.0, a.tmax, a.nt)
    H = interaction_hamiltonian(a.g)
    psiS, env = qubit_ket(a.theta, a.phi), qubit_ket(a.env_theta, a.env_phi)
    rho0, rhoE = np.outer(psiS, psiS.conj()), np.outer(env, env.conj())

    rho_a = np.array([reduced_evolution(rho0, rhoE, H, t) for t in times])                # route (a)
    rho_b = np.array([apply_kraus(rho0, kraus_from_unitary(unitary_from_hermitian(H, t), env, 2, 2))
                      for t in times])                                                    # route (b)
    c_exact = coherence_exact(times, a.g, rho0[0, 1], env)

    err_ab = np.abs(rho_a - rho_b).max(axis=(1, 2))
    err_exact = np.abs(rho_a[:, 0, 1] - c_exact)
    t_rev = np.arange(1, 20) * np.pi / (2 * a.g)
    t_rev = t_rev[t_rev <= a.tmax]

    # figure 1: coherence and revivals
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(times, np.abs(rho_a[:, 0, 1]), lw=2.5, label="(a) partial trace")
    ax[0].plot(times, np.abs(rho_b[:, 0, 1]), "--", lw=1.5, label="(b) Kraus")
    ax[0].plot(times, np.abs(c_exact), ":", color="k", label="analytic")
    for k, tr in enumerate(t_rev):
        ax[0].axvline(tr, color="gray", alpha=0.4, label=r"revival $t = k\pi/2g$" if k == 0 else None)
    ax[0].set(xlabel=r"time $t$ (units of $1/g$ for $g=1$)", ylabel=r"$|\rho_{01}(t)|$",
              title="Coherence magnitude")
    ax[1].plot(times, rho_a[:, 0, 1].real, label=r"Re $\rho_{01}$")
    ax[1].plot(times, rho_a[:, 0, 1].imag, label=r"Im $\rho_{01}$")
    ax[1].plot(times, rho_a[:, 1, 1].real, label=r"$\rho_{11}$ (population)")
    ax[1].set(xlabel=r"time $t$", ylabel="matrix element", title="Reduced density matrix elements")
    for axis in ax:                         # headroom so the legends don't cover the curves
        lo, hi = axis.get_ylim()
        axis.set_ylim(lo, hi + 0.5 * (hi - lo))
        axis.legend(fontsize=8, loc="upper right", ncol=2)
    fig.suptitle(rf"$H = g\,\sigma_z\otimes\sigma_z$, $g$={a.g}; system $(\theta,\phi)$=({a.theta:.2f},{a.phi:.2f}), "
                 rf"environment $(\theta,\phi)$=({a.env_theta:.2f},{a.env_phi:.2f})")
    fig.tight_layout()
    fig.savefig(figdir / f"g4_{a.tag}_coherence.png", dpi=150)

    # figure 2: finite environment vs group 3's GKLS dephasing
    sz = np.diag([1, -1]).astype(complex)
    _, rhos_gkls = evolve(np.zeros((2, 2), dtype=complex), [sz], [kappa / 2], rho0, times)
    norm0 = abs(rho0[0, 1]) if abs(rho0[0, 1]) > 1e-12 else 1.0
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(times, np.abs(rho_a[:, 0, 1]) / norm0, label="finite environment (1 qubit): revivals")
    ax.plot(times, np.abs(rhos_gkls[:, 0, 1]) / norm0, "--",
            label=rf"GKLS dephasing, Group 3 RK4 ($L=\sigma_z$, $\gamma=\kappa/2$, $\kappa$={kappa})")
    ax.plot(times, np.exp(-kappa * times), ":", color="k", label=r"exact $e^{-\kappa t}$")
    ax.set(xlabel=r"time $t$", ylabel=r"$|\rho_{01}(t)|\,/\,|\rho_{01}(0)|$",
           title="Finite environment vs Markovian (GKLS) dephasing", ylim=(-0.05, 1.45))
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(figdir / f"g4_{a.tag}_vs_gkls.png", dpi=150)

    # figure 3: agreement of the two routes
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy(times, np.maximum(err_ab, 1e-17), label="(a) vs (b), max entry")
    ax.semilogy(times, np.maximum(err_exact, 1e-17), label=r"(a) vs analytic $\rho_{01}$")
    ax.axhline(1e-10, color="r", ls="--", label=r"required tolerance $10^{-10}$")
    ax.set(xlabel=r"time $t$", ylabel="absolute error", title="Agreement of the two constructions")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / f"g4_{a.tag}_errors.png", dpi=150)

    print(f"parameters: g={a.g}, system (theta,phi)=({a.theta:.3f},{a.phi:.3f}), "
          f"env (theta,phi)=({a.env_theta:.3f},{a.env_phi:.3f}), tmax={a.tmax}, nt={a.nt}, kappa={kappa}")
    print(f"max |(a) - (b)|            = {err_ab.max():.2e}")
    print(f"max |(a) - analytic rho01| = {err_exact.max():.2e}")
    print(f"agreement within 1e-10     : {err_ab.max() < 1e-10 and err_exact.max() < 1e-10}")
    print("revival times in window    :", ", ".join(f"{x:.4f}" for x in t_rev) or "none")
    print(f"figures written to figures/Group-4/g4_{a.tag}_*.png")


if __name__ == "__main__":
    main()
