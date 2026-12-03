import unittest
import numpy as np

from oqs.driven_qubit import (
    GROUND,
    driven_hamiltonian,
    simulate_drive,
    driven_liouvillian,
    steady_state,
    steady_state_population
)


class TestDrivenQubit(unittest.TestCase):

    def test_hamiltonian(self):
        H = driven_hamiltonian(0.7, 1.2 + 0.3j)
        self.assertTrue(np.allclose(H, H.conj().T))

    def test_rabi_oscillation(self):
        t = np.arange(0, 10, 0.01)
        rhos = simulate_drive(GROUND, t, 0.0, 2.0, 0.0)
        expected = np.sin(t) ** 2
        self.assertTrue(np.allclose(rhos[:, 1, 1].real, expected, atol=1e-7))

    def test_ground_state(self):
        t = np.arange(0, 10, 0.01)
        rhos = simulate_drive(GROUND, t, 1.0, 0.0, 1.0)
        self.assertTrue(np.allclose(rhos, GROUND))

    def test_steady_state(self):
        for delta in [-2.0, 0.0, 2.0]:
            L = driven_liouvillian(delta, 1.0, 1.0)
            rho_ss = steady_state(L, 2)
            expected = steady_state_population(delta, 1.0, 1.0)

            self.assertAlmostEqual(np.trace(rho_ss).real, 1.0)
            self.assertAlmostEqual(rho_ss[1, 1].real, expected)
