# dilation.py  (group 4)
# qubit system S coupled to a qubit environment E, H_SE = g sigma_z (x) sigma_z.
# reduced dynamics of S two ways: (a) joint unitary + partial trace, (b) Kraus operators.
#
# conventions: hbar = 1, arrays are complex, basis (|0>, |1>), sigma_z = diag(1, -1),
# composite systems are ordered system first: operators on S (x) E are np.kron(A_S, B_E)

import numpy as np

from .states import partial_trace          # group 1


def unitary_from_hermitian(H, t):
    """
    U(t) = exp(-iHt) from the spectral decomposition H = V diag(E) V^dag
    H: (d, d) Hermitian matrix in 1/time (hbar = 1), t: time
    returns U: (d, d) unitary operator
    """
    E, V = np.linalg.eigh(H)
    return V @ np.diag(np.exp(-1j * E * t)) @ V.conj().T


def reduced_evolution(rhoS, rhoE, H, t):
    """
    route (a): rho_S(t) = Tr_E[ U(t) (rho_S (x) rho_E) U(t)^dag ]
    rhoS: (dS, dS) initial system density matrix
    rhoE: (dE, dE) initial environment density matrix (pure or mixed)
    H: (dS*dE, dS*dE) joint Hamiltonian, system first, in 1/time; t: time
    returns rho_S(t): (dS, dS) density matrix
    """
    dS, dE = rhoS.shape[0], rhoE.shape[0]
    U = unitary_from_hermitian(H, t)
    rhoSE_t = U @ np.kron(rhoS, rhoE) @ U.conj().T
    return partial_trace(rhoSE_t, [dS, dE], keep=0)


def kraus_from_unitary(U, env_ket, dS, dE):
    """
    route (b): Kraus operators K_j = <j|_E U |e>_E, j = 0, ..., dE-1
    U: (dS*dE, dS*dE) joint unitary, system first
    env_ket: (dE,) normalized pure environment state |e>; dS, dE: dimensions
    returns a list of dE Kraus operators, each (dS, dS)
    """
    U4 = U.reshape(dS, dE, dS, dE)           # indices (s_out, e_out, s_in, e_in)
    return [U4[:, j, :, :] @ env_ket for j in range(dE)]


def interaction_hamiltonian(g):
    """
    H_SE = g sigma_z (x) sigma_z, g in 1/time
    returns (4, 4) matrix, diag(g, -g, -g, g) in the basis |00>, |01>, |10>, |11>
    """
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    return g * np.kron(sz, sz)
