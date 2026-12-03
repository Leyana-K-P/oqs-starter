# test_g4.py  (group 4)
# run from the repository root: python -m unittest discover -s tests -v

import unittest
import numpy as np

from oqs.dilation import (unitary_from_hermitian, reduced_evolution, kraus_from_unitary,
                          interaction_hamiltonian)
from oqs.channels import apply_kraus      # group 2

TOL = 1e-10


class TestDilation(unittest.TestCase):

    def setUp(self):
        self.g = 1.0
        plus = np.ones(2, dtype=complex) / np.sqrt(2)
        self.plus = plus
        self.rho0 = np.outer(plus, plus.conj())
        self.rhoE = np.outer(plus, plus.conj())
        self.H = interaction_hamiltonian(self.g)
        self.t_rev = np.pi / (2 * self.g)
        self.times = np.linspace(0, 4 * self.t_rev, 201)

    def test_unitarity(self):
        for t in self.times:
            U = unitary_from_hermitian(self.H, t)
            self.assertTrue(np.allclose(U.conj().T @ U, np.eye(4), atol=TOL))

    def test_kraus_completeness(self):
        for t in self.times:
            K = kraus_from_unitary(unitary_from_hermitian(self.H, t), self.plus, 2, 2)
            self.assertTrue(np.allclose(sum(k.conj().T @ k for k in K), np.eye(2), atol=TOL))

    def test_two_routes_agree(self):
        for t in self.times:
            rho_a = reduced_evolution(self.rho0, self.rhoE, self.H, t)
            K = kraus_from_unitary(unitary_from_hermitian(self.H, t), self.plus, 2, 2)
            rho_b = apply_kraus(self.rho0, K)
            self.assertTrue(np.allclose(rho_a, rho_b, atol=TOL))

    def test_initial_state_at_t0(self):
        self.assertTrue(np.allclose(reduced_evolution(self.rho0, self.rhoE, self.H, 0.0),
                                    self.rho0, atol=TOL))

    def test_cos_2gt_law(self):
        for t in self.times:
            r01 = reduced_evolution(self.rho0, self.rhoE, self.H, t)[0, 1]
            self.assertLess(abs(r01 - 0.5 * np.cos(2 * self.g * t)), TOL)

    def test_revivals(self):
        # t = pi/2g gives rho_S = |-><-|, t = pi/g gives rho_S(0) back
        for n in (1, 2):
            r01 = reduced_evolution(self.rho0, self.rhoE, self.H, n * self.t_rev)[0, 1]
            self.assertLess(abs(r01 - 0.5 * (-1) ** n), TOL)

    def test_physical_reduced_state(self):
        for t in self.times:
            r = reduced_evolution(self.rho0, self.rhoE, self.H, t)
            self.assertLess(abs(np.trace(r) - 1), TOL)
            self.assertTrue(np.allclose(r, r.conj().T, atol=TOL))
            self.assertGreater(np.linalg.eigvalsh(r).min(), -TOL)
            self.assertTrue(np.allclose(np.diag(r), [0.5, 0.5], atol=TOL))  # populations fixed

    def test_general_dimensions_random_hamiltonian(self):
        rng = np.random.default_rng(42)
        for dS, dE in [(2, 2), (2, 3), (3, 2)]:
            A = rng.normal(size=(dS * dE,) * 2) + 1j * rng.normal(size=(dS * dE,) * 2)
            H = A + A.conj().T
            psi = rng.normal(size=dS) + 1j * rng.normal(size=dS)
            e = rng.normal(size=dE) + 1j * rng.normal(size=dE)
            psi, e = psi / np.linalg.norm(psi), e / np.linalg.norm(e)
            rS, rE = np.outer(psi, psi.conj()), np.outer(e, e.conj())
            for t in (0.3, 1.7):
                U = unitary_from_hermitian(H, t)
                rho_a = reduced_evolution(rS, rE, H, t)
                rho_b = apply_kraus(rS, kraus_from_unitary(U, e, dS, dE))
                self.assertTrue(np.allclose(rho_a, rho_b, atol=TOL))


if __name__ == "__main__":
    unittest.main()
