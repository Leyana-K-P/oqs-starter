"""Unit tests for oqs/channels.py (Group 2). Run from the repo root:

    python -m unittest tests.test_g2 -v     (or: python -m unittest discover tests)
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oqs import channels as ch  # noqa: E402

TOL = 1e-10
P_VALUES = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
RHO_MIXED = np.array([[0.7, 0.2 - 0.1j], [0.2 + 0.1j, 0.3]], dtype=complex)
STATES = [ch.RHO_0, ch.RHO_1, ch.RHO_PLUS, RHO_MIXED, np.eye(2, dtype=complex) / 2]
CHANNELS = {
    "bit flip": (ch.bit_flip_kraus, ch.analytic_bit_flip),
    "phase damping": (ch.phase_damping_kraus, ch.analytic_phase_damping),
    "amplitude damping": (ch.amplitude_damping_kraus, ch.analytic_amplitude_damping),
}


def random_density(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)


def random_kraus(d_in, d_out, n, rng):
    """Random TP Kraus set: stack n random matrices and orthonormalise via QR."""
    A = rng.normal(size=(n * d_out, d_in)) + 1j * rng.normal(size=(n * d_out, d_in))
    Q, _ = np.linalg.qr(A)                    # isometry, Q† Q = I_in
    return [Q[k * d_out:(k + 1) * d_out, :] for k in range(n)]


class TestKrausAndTP(unittest.TestCase):
    def test_tp_for_all_channels(self):
        for name, (kf, _) in CHANNELS.items():
            for p in P_VALUES:
                self.assertTrue(ch.check_tp(kf(p), TOL), f"{name}, p={p}")

    def test_tp_rejects_bad_set(self):
        self.assertFalse(ch.check_tp([np.sqrt(0.5) * ch.ID2]))

    def test_output_is_density_matrix(self):
        for name, (kf, _) in CHANNELS.items():
            for p in P_VALUES:
                for rho in STATES:
                    out = ch.apply_kraus(rho, kf(p))
                    self.assertAlmostEqual(np.trace(out).real, 1.0, delta=TOL)
                    self.assertLess(np.max(np.abs(out - out.conj().T)), TOL)
                    self.assertGreaterEqual(np.linalg.eigvalsh(out).min(), -TOL)

    def test_matches_closed_forms(self):
        for name, (kf, af) in CHANNELS.items():
            for p in P_VALUES:
                for rho in STATES:
                    self.assertLess(np.max(np.abs(ch.apply_kraus(rho, kf(p)) - af(rho, p))), TOL)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            ch.apply_kraus(RHO_MIXED, [np.eye(3)])
        with self.assertRaises(ValueError):
            ch.apply_kraus(RHO_MIXED, [])
        with self.assertRaises(ValueError):
            ch.apply_kraus(np.ones((2, 3)), [ch.ID2])
        with self.assertRaises(ValueError):
            ch.bit_flip_kraus(1.5)


class TestNoiseChannelPhysics(unittest.TestCase):
    def test_phase_damping_scales_coherence(self):
        for p in P_VALUES:
            for rho in STATES:
                out = ch.apply_kraus(rho, ch.phase_damping_kraus(p))
                self.assertLess(abs(out[0, 1] - (1 - p) * rho[0, 1]), TOL)
                self.assertLess(np.max(np.abs(np.diag(out) - np.diag(rho))), TOL)

    def test_amplitude_damping_excited_state(self):
        for p in P_VALUES:
            out = ch.apply_kraus(ch.RHO_1, ch.amplitude_damping_kraus(p))
            expected = (1 - p) * ch.PROJ_1 + p * ch.PROJ_0
            self.assertLess(np.max(np.abs(out - expected)), TOL)

    def test_amplitude_damping_fixed_point_and_reset(self):
        for p in P_VALUES:
            out = ch.apply_kraus(ch.RHO_0, ch.amplitude_damping_kraus(p))
            self.assertLess(np.max(np.abs(out - ch.RHO_0)), TOL)
        for rho in STATES:
            out = ch.apply_kraus(rho, ch.amplitude_damping_kraus(1.0))
            self.assertLess(np.max(np.abs(out - ch.RHO_0)), TOL)

    def test_bit_flip_limits(self):
        self.assertLess(np.max(np.abs(ch.apply_kraus(RHO_MIXED, ch.bit_flip_kraus(0.0)) - RHO_MIXED)), TOL)
        flipped = ch.SIGMA_X @ RHO_MIXED @ ch.SIGMA_X
        self.assertLess(np.max(np.abs(ch.apply_kraus(RHO_MIXED, ch.bit_flip_kraus(1.0)) - flipped)), TOL)
        for p in P_VALUES:   # |+> is a sigma_x eigenstate
            self.assertLess(np.max(np.abs(ch.apply_kraus(ch.RHO_PLUS, ch.bit_flip_kraus(p)) - ch.RHO_PLUS)), TOL)

    def test_unital(self):
        for p in P_VALUES:
            self.assertTrue(ch.is_unital(ch.bit_flip_kraus(p)))
            self.assertTrue(ch.is_unital(ch.phase_damping_kraus(p)))
        self.assertFalse(ch.is_unital(ch.amplitude_damping_kraus(0.3)))
        self.assertTrue(ch.is_unital(ch.amplitude_damping_kraus(0.0)))


class TestChoi(unittest.TestCase):
    def test_identity_channel(self):
        J = ch.choi_from_kraus([ch.ID2])
        omega = np.array([1, 0, 0, 1], dtype=complex)          # |00> + |11>
        self.assertLess(np.max(np.abs(J - np.outer(omega, omega.conj()))), TOL)
        self.assertAlmostEqual(np.trace(J).real, 2.0, delta=TOL)

    def test_cp_and_tp_for_noise_channels(self):
        for name, (kf, _) in CHANNELS.items():
            for p in P_VALUES:
                diag = ch.choi_diagnostics(ch.choi_from_kraus(kf(p)), 2, TOL)
                self.assertTrue(diag["completely_positive"], f"{name}, p={p}, {diag}")
                self.assertTrue(diag["trace_preserving"], f"{name}, p={p}")
                self.assertAlmostEqual(diag["trace"], 2.0, delta=TOL)

    def test_non_cp_map_detected(self):
        # transpose map E(rho) = rho^T is positive but not completely positive:
        # its Choi operator is the SWAP, with eigenvalue -1
        J = np.zeros((4, 4), dtype=complex)
        for i in range(2):
            for j in range(2):
                E = np.zeros((2, 2), dtype=complex)
                E[j, i] = 1                      # E(|i><j|) = |j><i|
                J[2 * i:2 * i + 2, 2 * j:2 * j + 2] = E
        diag = ch.choi_diagnostics(J, 2)
        self.assertFalse(diag["completely_positive"])
        self.assertAlmostEqual(diag["min_eigenvalue"], -1.0, delta=TOL)
        self.assertTrue(diag["trace_preserving"])

    def test_non_tp_detected(self):
        diag = ch.choi_diagnostics(ch.choi_from_kraus([np.sqrt(0.5) * ch.ID2]), 2)
        self.assertFalse(diag["trace_preserving"])
        self.assertTrue(diag["completely_positive"])

    def test_normalised_choi_has_unit_trace(self):
        J = ch.choi_from_kraus(ch.amplitude_damping_kraus(0.4)) / 2
        self.assertAlmostEqual(np.trace(J).real, 1.0, delta=TOL)
        self.assertLess(np.max(np.abs(np.einsum("iaja->ij", J.reshape(2, 2, 2, 2)) - ch.ID2 / 2)), TOL)

    def test_choi_reconstruction_matches_kraus(self):
        for name, (kf, _) in CHANNELS.items():
            for p in P_VALUES:
                J = ch.choi_from_kraus(kf(p))
                for rho in STATES:
                    err = np.max(np.abs(ch.apply_choi(rho, J, 2) - ch.apply_kraus(rho, kf(p))))
                    self.assertLess(err, TOL, f"{name}, p={p}")

    def test_random_channels_reconstruction_and_kraus_roundtrip(self):
        rng = np.random.default_rng(1234)
        for d_in, d_out, n in [(2, 2, 3), (3, 3, 4), (2, 3, 2), (3, 2, 3)]:
            Ks = random_kraus(d_in, d_out, n, rng)
            self.assertTrue(ch.check_tp(Ks, TOL))
            J = ch.choi_from_kraus(Ks)
            self.assertEqual(J.shape, (d_in * d_out,) * 2)
            diag = ch.choi_diagnostics(J, d_in, TOL)
            self.assertTrue(diag["completely_positive"] and diag["trace_preserving"])
            Ks2 = ch.kraus_from_choi(J, d_in)
            for _ in range(3):
                rho = random_density(d_in, rng)
                self.assertLess(np.max(np.abs(ch.apply_choi(rho, J, d_in) - ch.apply_kraus(rho, Ks))), TOL)
                self.assertLess(np.max(np.abs(ch.apply_kraus(rho, Ks2) - ch.apply_kraus(rho, Ks))), TOL)
            self.assertLess(np.max(np.abs(ch.choi_from_kraus(Ks2) - J)), TOL)

    def test_apply_choi_validation(self):
        J = ch.choi_from_kraus([ch.ID2])
        with self.assertRaises(ValueError):
            ch.apply_choi(np.eye(3) / 3, J, 2)
        with self.assertRaises(ValueError):
            ch.apply_choi(ch.RHO_0, J, 3)


class TestBloch(unittest.TestCase):
    def test_basic_vectors(self):
        np.testing.assert_allclose(ch.bloch_vector(ch.RHO_0), [0, 0, 1], atol=TOL)
        np.testing.assert_allclose(ch.bloch_vector(ch.RHO_1), [0, 0, -1], atol=TOL)
        np.testing.assert_allclose(ch.bloch_vector(ch.RHO_PLUS), [1, 0, 0], atol=TOL)
        np.testing.assert_allclose(ch.bloch_vector(ch.ID2 / 2), [0, 0, 0], atol=TOL)

    def test_roundtrip(self):
        r = np.array([0.3, -0.2, 0.5])
        np.testing.assert_allclose(ch.bloch_vector(ch.density_from_bloch(r)), r, atol=TOL)

    def test_channel_action_on_bloch_vector(self):
        r = np.array([0.4, -0.3, 0.5])
        rho = ch.density_from_bloch(r)
        for p in P_VALUES:
            bf = ch.bloch_vector(ch.apply_kraus(rho, ch.bit_flip_kraus(p)))
            pd = ch.bloch_vector(ch.apply_kraus(rho, ch.phase_damping_kraus(p)))
            ad = ch.bloch_vector(ch.apply_kraus(rho, ch.amplitude_damping_kraus(p)))
            np.testing.assert_allclose(bf, [r[0], (1 - 2 * p) * r[1], (1 - 2 * p) * r[2]], atol=TOL)
            np.testing.assert_allclose(pd, [(1 - p) * r[0], (1 - p) * r[1], r[2]], atol=TOL)
            s = np.sqrt(1 - p)
            np.testing.assert_allclose(ad, [s * r[0], s * r[1], (1 - p) * r[2] + p], atol=TOL)

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            ch.bloch_vector(np.eye(3))


if __name__ == "__main__":
    unittest.main()

