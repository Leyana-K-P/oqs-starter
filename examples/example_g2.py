"""Group 2 demonstration: Kraus channels, Choi matrices and Bloch-vector dynamics.

Run from the repository root:

    python examples/example_g2.py            # saves figures to figures/
    python examples/example_g2.py --show     # also opens the plot windows

Tasks covered: (1) apply_kraus + trace preservation, (2) bit-flip / phase-damping /
amplitude-damping channels, (3) Choi matrices (CP, TP, normalisation),
(4) Choi reconstruction vs Kraus, (5) Bloch vectors and unitality.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from oqs import channels as ch  # noqa: E402

TOL = 1e-10
RHO_MIXED = np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]], dtype=complex)
CHANNELS = {
    "bit flip": (ch.bit_flip_kraus, ch.analytic_bit_flip),
    "phase damping": (ch.phase_damping_kraus, ch.analytic_phase_damping),
    "amplitude damping": (ch.amplitude_damping_kraus, ch.analytic_amplitude_damping),
}
STYLE = {   # colour + line style + marker so plots survive greyscale printing
    "bit flip": dict(color="#257de0", ls="-", marker="o"),
    "phase damping": dict(color="#f47230", ls="--", marker="s"),
    "amplitude damping": dict(color="#00b894", ls="-.", marker="^"),
}


def report(label, ok):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok


def section_tp_and_choi():
    print("Tasks 1-3: trace preservation and Choi operators")
    all_ok = True
    for name, (kf, _) in CHANNELS.items():
        p = 0.3
        Ks = kf(p)
        J = ch.choi_from_kraus(Ks)
        d = ch.choi_diagnostics(J, 2, TOL)
        print(f"  {name:18s} p={p}: TP(Kraus)={ch.check_tp(Ks)}, min eig J={d['min_eigenvalue']:.4f}, "
              f"Tr J={d['trace']:.4f}")
        all_ok &= ch.check_tp(Ks) and d["completely_positive"] and d["trace_preserving"]
    omega = np.array([1, 0, 0, 1], dtype=complex)
    J_id = ch.choi_from_kraus([ch.ID2])
    all_ok &= report("identity channel: J = |Omega><Omega|, Tr J = 2",
                     np.allclose(J_id, np.outer(omega, omega.conj())) and abs(np.trace(J_id) - 2) < TOL)
    print("  Normalised Choi convention J/d: Tr(J/d) =",
          f"{np.trace(J_id / 2).real:.1f}", "(Tr_out(J/d) = I/d)")
    return all_ok


def section_reconstruction():
    print("\nTask 4: E(rho) from the Choi matrix vs Kraus")
    rng = np.random.default_rng(0)
    states = [ch.RHO_0, ch.RHO_1, ch.RHO_PLUS, RHO_MIXED]
    for _ in range(3):
        v = rng.normal(size=2) + 1j * rng.normal(size=2)
        states.append(np.outer(v, v.conj()) / np.vdot(v, v))
    worst = 0.0
    for name, (kf, _) in CHANNELS.items():
        for p in (0.1, 0.3, 0.7):
            J = ch.choi_from_kraus(kf(p))
            for rho in states:
                worst = max(worst, np.max(np.abs(ch.apply_choi(rho, J, 2) - ch.apply_kraus(rho, kf(p)))))
    print(f"  max |E_Choi(rho) - E_Kraus(rho)| over 3 channels x 3 p x {len(states)} states = {worst:.2e}")
    ok = report("agreement to within 1e-10", worst < TOL)
    p = 0.3
    out = ch.apply_kraus(ch.RHO_1, ch.amplitude_damping_kraus(p))
    ok &= report("amplitude damping: E(|1><1|) = (1-p)|1><1| + p|0><0|",
                 np.allclose(out, (1 - p) * ch.PROJ_1 + p * ch.PROJ_0, atol=TOL))
    return ok


def make_figures(outdir, show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(0, 1, 201)
    marks = np.linspace(0, 1, 6)

    # ---- Figure 1: populations / coherences ----------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for name, (kf, af) in CHANNELS.items():
        st = STYLE[name]
        axes[0].plot(grid, [af(RHO_MIXED, p)[1, 1].real for p in grid], color=st["color"], ls=st["ls"], lw=2, label=name)
        axes[0].plot(marks, [ch.apply_kraus(RHO_MIXED, kf(p))[1, 1].real for p in marks],
                     color=st["color"], marker=st["marker"], ms=8, ls="none")
        axes[1].plot(grid, [abs(af(ch.RHO_PLUS, p)[0, 1]) for p in grid], color=st["color"], ls=st["ls"], lw=2, label=name)
        axes[1].plot(marks, [abs(ch.apply_kraus(ch.RHO_PLUS, kf(p))[0, 1]) for p in marks],
                     color=st["color"], marker=st["marker"], ms=8, ls="none")
    axes[0].set_title(r"(a) Excited population of $\rho_{\rm mixed}$")
    axes[0].set_ylabel(r"$\rho_{11}$ of $\mathcal{E}_p(\rho_{\rm mixed})$")
    axes[1].set_title(r"(b) Coherence of $|{+}\rangle\langle{+}|$")
    axes[1].set_ylabel(r"$|\rho_{01}|$ of $\mathcal{E}_p(|{+}\rangle\langle{+}|)$")
    st = STYLE["amplitude damping"]
    ad = ch.amplitude_damping_kraus
    axes[2].plot(grid, 1 - grid, color=st["color"], lw=2, label=r"$\rho_{11}=1-p$ (excited)")
    axes[2].plot(grid, grid, color=st["color"], ls=":", lw=2, label=r"$\rho_{00}=p$ (ground)")
    axes[2].plot(marks, [ch.apply_kraus(ch.RHO_1, ad(p))[1, 1].real for p in marks], color=st["color"], marker="^", ms=8, ls="none")
    axes[2].plot(marks, [ch.apply_kraus(ch.RHO_1, ad(p))[0, 0].real for p in marks], color=st["color"], marker="v", ms=8, ls="none", mfc="white")
    axes[2].set_title(r"(c) Amplitude damping of $|1\rangle\langle1|$")
    axes[2].set_ylabel("population")
    for ax in axes:
        ax.set_xlabel("channel strength $p$")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Noise channels (lines: closed forms, markers: apply_kraus)")
    fig.tight_layout()
    fig.savefig(outdir / "g2_noise_channels.png", dpi=150)

    # ---- Figure 2: Bloch-vector trajectories ---------------------------------
    r0 = np.array([0.5, 0.0, 0.6])          # input Bloch vector, |r0| < 1
    rho0 = ch.density_from_bloch(r0)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1.05]})
    for ax, (name, (kf, _)) in zip(axes[:3], CHANNELS.items()):
        R = np.array([ch.bloch_vector(ch.apply_kraus(rho0, kf(p))) for p in grid])
        for idx, lab, c in zip(range(3), ("$r_x$", "$r_y$", "$r_z$"), ("#257de0", "#d63031", "#2d3436")):
            ax.plot(grid, R[:, idx], lw=2, color=c, label=lab, ls=("-", "--", ":")[idx])
        ax.set_title(f"{name}  ({'unital' if ch.is_unital(kf(0.3)) else 'non-unital'})")
        ax.set_xlabel("channel strength $p$")
        ax.set_ylabel("Bloch components of $\\mathcal{E}_p(\\rho)$")
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    # x-z plane: trajectories of several input vectors
    ax = axes[3]
    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color="0.6", lw=1)
    inputs = [np.array([np.sin(a), 0, np.cos(a)]) for a in (0.4, 1.2, 2.0, 2.8)]
    for name, (kf, _) in CHANNELS.items():
        st = STYLE[name]
        for k, r in enumerate(inputs):
            R = np.array([ch.bloch_vector(ch.apply_kraus(ch.density_from_bloch(r), kf(p))) for p in grid])
            ax.plot(R[:, 0], R[:, 2], color=st["color"], ls=st["ls"], lw=1.6, label=name if k == 0 else None)
            ax.plot(R[0, 0], R[0, 2], "k.", ms=6)
    ax.set_aspect("equal")
    ax.set_xlabel("$r_x$")
    ax.set_ylabel("$r_z$")
    ax.set_title("x-z plane, $p:0\\to1$ (dots: input)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(alpha=0.25)
    fig.suptitle(r"Bloch vectors of $\mathcal{E}_p(\rho)$ for $\rho=(I+\mathbf{r}\cdot\sigma)/2$, $\mathbf{r}=(0.5,0,0.6)$")
    fig.tight_layout()
    fig.savefig(outdir / "g2_bloch_vectors.png", dpi=150)

    # ---- Figure 3: Choi-matrix eigenvalues -----------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (name, (kf, _)) in zip(axes, CHANNELS.items()):
        eigs = np.array([np.linalg.eigvalsh(ch.choi_from_kraus(kf(p))) for p in grid])
        for k in range(4):
            ax.plot(grid, eigs[:, k], lw=2, label=f"$\\lambda_{k}$")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{name}: eigenvalues of $J$ (sum = 2)")
        ax.set_xlabel("channel strength $p$")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("eigenvalue of $J_{\\mathcal{E}}$")
    fig.tight_layout()
    fig.savefig(outdir / "g2_choi_eigenvalues.png", dpi=150)
    print(f"\nFigures written to {outdir}")
    if show:
        plt.show()
    plt.close("all")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--show", action="store_true", help="display the figures interactively")
    args = ap.parse_args()
    ok = section_tp_and_choi()
    ok &= section_reconstruction()
    print("\nTask 5: unital channels (E(I/2) = I/2)")
    for name, (kf, _) in CHANNELS.items():
        print(f"  {name:18s}: unital = {ch.is_unital(kf(0.3))}")
    make_figures(ROOT / "figures" / "group2", args.show)
    print("\nAll checks passed." if ok else "\nSOME CHECKS FAILED.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

