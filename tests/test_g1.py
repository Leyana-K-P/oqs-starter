"""
Tests for Group 1 (oqs/states.py).

Run from the oqs-starter/ folder:
    python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oqs import states

DIMS = (2, 2)


class TestOperators(unittest.TestCase):

    def test_basis(self):
        self.assertTrue(np.allclose(states.basis(3, 2), [0, 0, 1]))

    def test_paulis(self):
        for P in (states.sx, states.sy, states.sz):
            self.assertTrue(states.is_hermitian(P))
            self.assertTrue(np.allclose(P @ P, states.I2))

    def test_ladder_convention(self):
        # sigma_- = |0><1| lowers |1> to |0>
        self.assertTrue(np.allclose(states.sm @ states.ket1, states.ket0))
        self.assertTrue(np.allclose(states.sp, states.sm.conj().T))


class TestPartialTrace(unittest.TestCase):

    def test_bell_reduced_state(self):
        for label in ("phi+", "phi-", "psi+", "psi-"):
            rho = states.density(states.bell_state(label))
            for keep in (0, 1):
                rho_red = states.partial_trace(rho, DIMS, keep)
                self.assertTrue(np.allclose(rho_red, states.I2 / 2))

    def test_product_state(self):
        # Tr_B(rho_A x rho_B) = rho_A, for unequal local dimensions too
        for dA, dB in [(2, 2), (2, 3), (3, 4)]:
            rA = states.random_density_matrix(dA, seed=1)
            rB = states.random_density_matrix(dB, seed=2)
            rAB = states.composite_state(rA, rB)
            self.assertTrue(np.allclose(states.partial_trace(rAB, (dA, dB), 0), rA))
            self.assertTrue(np.allclose(states.partial_trace(rAB, (dA, dB), 1), rB))

    def test_reduced_state_is_physical(self):
        rho = states.density(states.parameterized_two_qubit_state(0.4))
        self.assertTrue(states.is_density_matrix(states.partial_trace(rho, DIMS, 0)))


class TestDiagnostics(unittest.TestCase):

    def test_purity_and_entropy(self):
        for theta in np.linspace(0, np.pi / 4, 9):
            rho = states.density(states.parameterized_two_qubit_state(theta))
            rho_A = states.partial_trace(rho, DIMS, 0)
            c2, s2 = np.cos(theta) ** 2, np.sin(theta) ** 2
            S = -sum(p * np.log2(p) for p in (c2, s2) if p > 0)
            self.assertAlmostEqual(states.purity(rho_A), c2**2 + s2**2)
            self.assertAlmostEqual(states.entropy(rho_A), S)

    def test_pure_state_entropy_is_zero(self):
        self.assertEqual(states.entropy(states.density(states.ket0)), 0.0)


class TestPartialTranspose(unittest.TestCase):

    def test_product_state_is_ppt(self):
        rAB = states.composite_state(states.random_density_matrix(2, seed=3),
                                     states.random_density_matrix(3, seed=4))
        eigs = states.partial_transpose_eigenvalues(rAB, (2, 3))
        self.assertGreaterEqual(eigs.min(), -1e-12)

    def test_entangled_state_has_negative_eigenvalue(self):
        for theta in np.linspace(0.05, np.pi / 4, 6):
            rho = states.density(states.parameterized_two_qubit_state(theta))
            eigs = states.partial_transpose_eigenvalues(rho, DIMS)
            self.assertAlmostEqual(eigs[0], -0.5 * np.sin(2 * theta))

    def test_bad_inputs_raise(self):
        with self.assertRaises(ValueError):
            states.partial_trace(states.I2, DIMS, 0)
        with self.assertRaises(ValueError):
            states.partial_transpose(np.eye(4), DIMS, subsystem=2)


if __name__ == "__main__":
    unittest.main()

