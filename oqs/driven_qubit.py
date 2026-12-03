"""
Driven dissipative qubit (Group 5).

Basis (|0>, |1>): |0> = ground, |1> = excited. sigma_z = diag(1, -1),
sigma_minus = |0><1|. vec stacks columns (order="F"). hbar = 1.
Units: all frequencies in one unit w_u, all times in 1/w_u.
"""

import numpy as np

from oqs.lindblad import liouvillian, evolve


SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SM = np.array([[0, 1], [0, 0]], dtype=complex)

GROUND = np.array([[1, 0], [0, 0]], dtype=complex)


def driven_hamiltonian(detuning, rabi):
    """
    Rotating-frame Hamiltonian H = 1/2(-Delta sigma_z + Omega sigma_x).

    Inputs: detuning Delta = w_L - w_0 (units of w_u); rabi Omega (units of w_u,
            may be complex: then H[1,0] = Omega/2, H[0,1] = conj(Omega)/2).
    Output: Hamiltonian, shape (2, 2).
    """
    sp = SM.conj().T
    return 0.5 * (-detuning * SZ + rabi * sp + np.conj(rabi) * SM)


def driven_liouvillian(detuning, rabi, gamma, kappa=0.0):
    """
    Liouvillian with jumps sigma_minus (rate gamma) and sigma_z (rate kappa/2).

    Inputs: detuning, rabi, gamma, kappa (units of w_u).
    Output: superoperator acting on vec(rho), shape (4, 4).
    """
    H = driven_hamiltonian(detuning, rabi)
    jumps = [SM, SZ]
    rates = [gamma, kappa / 2.0]
    return liouvillian(H, jumps, rates)


def simulate_drive(rho0, times, detuning, rabi, gamma, kappa=0.0):
    """
    Time evolution of the driven qubit (Group 3's RK4 evolve).

    Inputs: rho0, density matrix, shape (2, 2); times, equally spaced, shape (nt,)
            (units of 1/w_u); detuning, rabi, gamma, kappa (units of w_u).
    Output: density matrices rho(t), shape (nt, 2, 2).
    """
    H = driven_hamiltonian(detuning, rabi)
    jumps = [SM, SZ]
    rates = [gamma, kappa / 2.0]
    return evolve(H, jumps, rates, rho0, times)


def expectation(rho, A):
    """
    Expectation value Tr(rho A).

    Inputs: rho, density matrix, shape (2, 2) or (nt, 2, 2); A, operator, shape (2, 2).
    Output: real number, or real array of shape (nt,).
    """
    return np.real(np.trace(rho @ A, axis1=-2, axis2=-1))


def steady_state(L, d):
    """
    Steady state from L vec(rho_ss) = 0 with Tr(rho_ss) = 1 (numpy lstsq).

    Inputs: L, superoperator, shape (d*d, d*d); d, Hilbert-space dimension.
    Output: density matrix rho_ss, shape (d, d).
    """
    trace_row = np.eye(d, dtype=complex).reshape(-1, order="F")
    A = np.vstack([L, trace_row])
    b = np.zeros(d * d + 1, dtype=complex)
    b[-1] = 1.0
    v = np.linalg.lstsq(A, b, rcond=None)[0]
    return v.reshape((d, d), order="F")


def steady_state_population(detuning, rabi, gamma):
    """
    Analytic P_e = |Omega|^2 / (Gamma^2 + 4 Delta^2 + 2 |Omega|^2), for kappa = 0.

    Inputs: detuning (number or array), rabi, gamma (units of w_u).
    Output: P_e (dimensionless), same shape as detuning.
    """
    omega2 = np.abs(rabi) ** 2
    return omega2 / (gamma**2 + 4 * detuning**2 + 2 * omega2)

