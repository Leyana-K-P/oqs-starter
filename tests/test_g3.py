# test_g3.py
# automated tests for oqs/lindblad.py.
# test_vec_identity checks the vec(AXB) identity, the other tests are the validation checks
# as pass/fail tests.
# run from the main folder:  python -m unittest discover -s tests -v

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # so python can find the oqs folder
from oqs.lindblad import vec, unvec, liouvillian, evolve

# pauli matrices, basis (|0>, |1>)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
sm = np.array([[0, 1], [0, 0]], dtype=complex)   # |0><1|


# ---------------- helpers ----------------

def gkls_rhs(ham, jumps, rates, rho):
    """
    drho/dt straight from the master equation, only matrix products (no vectorization):
        -i[ham, rho] + sum_k rates[k] (L rho L^dag - 1/2 {L^dag L, rho})
    written separately from oqs/lindblad.py so the liouvillian is checked against something independent.
    ham: (d,d) hamiltonian (1/time, hbar = 1), jumps: list of (d,d), rates: list (1/time), rho: (d,d)
    returns drho/dt as a (d,d) matrix
    """
    drho = -1j * (ham @ rho - rho @ ham)
    for i in range(len(jumps)):
        L = jumps[i]
        LdL = L.conj().T @ L
        drho = drho + rates[i] * (L @ rho @ L.conj().T - 0.5 * (LdL @ rho + rho @ LdL))
    return drho


def make_times(t_end, dt):
    """evenly spaced times 0, dt, 2dt, ..., t_end (units of 1/rate)"""
    n = int(round(t_end / dt))
    return np.linspace(0, n * dt, n + 1)


def min_eig(rho):
    """smallest eigenvalue of rho (hermitian part, so eigvalsh works). not clipped"""
    herm = 0.5 * (rho + rho.conj().T)
    return np.linalg.eigvalsh(herm)[0]


def random_rho(d, rng):
    """random (d,d) density matrix: a a^dag is positive, then divide by its trace"""
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)


def get_models():
    """
    the two test cases, kappa = gamma = 1 (time in units of 1/rate), hbar = 1
      dephasing : ham = 0, L = sz, rate kappa/2, start |+><+|
      emission  : ham = 0, L = sm, rate gamma, start |1><1|
    returns a dict  name -> (ham, jumps, rates, rho0), all matrices (2,2)
    """
    zero = np.zeros((2, 2), dtype=complex)
    plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)   # |+><+|
    up = np.array([[0, 0], [0, 1]], dtype=complex)             # |1><1|
    models = {}
    models["dephasing"] = (zero, [sz], [0.5], plus)
    models["emission"] = (zero, [sm], [1.0], up)
    return models


def exact_rho(name, t):
    """
    exact rho(t) for the two cases (rates = 1), (2,2) matrix in the (|0>, |1>) basis
      dephasing: rho00 = rho11 = 1/2, rho01 = rho10 = exp(-t)/2
      emission : rho11 = exp(-t), rho00 = 1 - exp(-t)
    """
    if name == "dephasing":
        c = 0.5 * np.exp(-t)
        return np.array([[0.5, c], [c, 0.5]], dtype=complex)
    if name == "emission":
        p = np.exp(-t)
        return np.array([[1 - p, 0], [0, p]], dtype=complex)


def worst_error(name, rhos, times):
    """biggest |rho_rk4 - rho_exact| over all time points"""
    worst = 0
    for n in range(len(times)):
        worst = max(worst, np.max(np.abs(rhos[n] - exact_rho(name, times[n]))))
    return worst


# ---------------- tests ----------------

class TestLindblad(unittest.TestCase):

    def test_vec_identity(self):
        """vec(AXB) = (B^T kron A) vec(X) for a few random complex 2x2 and 3x3 matrices"""
        rng = np.random.default_rng(42)
        for d in [2, 3]:
            for trial in range(3):
                A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                X = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
                LHS = vec(A @ X @ B)
                RHS = np.kron(B.T, A) @ vec(X)
                self.assertTrue(np.allclose(LHS, RHS))

    def test_superop_vs_direct(self):
        """unvec(L @ vec(rho)) = direct gkls rhs on a random test density matrix"""
        rng = np.random.default_rng(1)
        test_rho = random_rho(2, rng)
        for name, (ham, jumps, rates, rho0) in get_models().items():
            drho1 = unvec(liouvillian(ham, jumps, rates) @ vec(test_rho), 2)
            drho2 = gkls_rhs(ham, jumps, rates, test_rho)
            self.assertLess(np.max(np.abs(drho1 - drho2)), 1e-12)

    def test_trace_and_hermiticity(self):
        """Tr rho(t) = 1 and rho(t)^dag = rho(t) at every time step, dt = 0.01"""
        times = make_times(10, 0.01)
        for name, (ham, jumps, rates, rho0) in get_models().items():
            _, rhos = evolve(ham, jumps, rates, rho0, times)
            for rho in rhos:
                self.assertLess(abs(np.trace(rho) - 1), 1e-12)
                self.assertLess(np.max(np.abs(rho - rho.conj().T)), 1e-12)

    def test_against_exact(self):
        """dephasing and emission match the exact formulas, dt = 0.01"""
        times = make_times(10, 0.01)
        for name, (ham, jumps, rates, rho0) in get_models().items():
            _, rhos = evolve(ham, jumps, rates, rho0, times)
            self.assertLess(worst_error(name, rhos, times), 1e-9)

    def test_timestep(self):
        """the step we use, dt = 0.01, is small enough: worst error over the run below 1e-8"""
        times = make_times(10, 0.01)
        for name, (ham, jumps, rates, rho0) in get_models().items():
            _, rhos = evolve(ham, jumps, rates, rho0, times)
            self.assertLess(worst_error(name, rhos, times), 1e-8)

    def test_positivity(self):
        """no negative eigenvalue at dt = 0.01, and the violation for a too big step (dt = 3) shows up, not clipped"""
        for name, (ham, jumps, rates, rho0) in get_models().items():
            _, rhos = evolve(ham, jumps, rates, rho0, make_times(30, 0.01))
            self.assertGreater(min(min_eig(r) for r in rhos), -1e-12)

            _, rhos = evolve(ham, jumps, rates, rho0, make_times(30, 3.0))
            self.assertLess(min(min_eig(r) for r in rhos), 0)


if __name__ == "__main__":
    unittest.main()
