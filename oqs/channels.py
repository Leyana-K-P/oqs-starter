"""Quantum channels, Kraus operators and Choi matrices (Group 2).

Conventions (common framework)
------------------------------
* Qubit basis (|0>, |1>); |0> is the ground state and sigma_- = |0><1|.
* States and operators are ``numpy.ndarray`` with ``dtype=complex``; hbar = 1.
* A channel is stored as a list of Kraus operators ``[K_0, K_1, ...]``, each of
  shape ``(d_out, d_in)``.
* The unnormalised Choi operator is

      J = sum_{i,j} |i><j| (x) E(|i><j|),

  a (d_in*d_out, d_in*d_out) matrix whose row/column index is
  (i, a) -> i*d_out + a (input index slow, output index fast).
  It is positive semidefinite iff E is completely positive, and
  Tr_out J = I_in iff E is trace preserving, so Tr J = d_in.
  The normalised convention is J/d_in.
* Bloch vector of a qubit state: r = (Tr rho sx, Tr rho sy, Tr rho sz), so that
  rho = (I + r.sigma)/2.

  CONTRIBUTORS:
  1. V Keerthana
  2. Athira Chandrashekharan
  3. Vansh Mishra
  4. Keerthan Adiga
  5. Ankita Prasad
  6. Debashis Saikia
"""

import numpy as np

# --------------------------------------------------------------------------
# Constants (shape (2,) kets and (2, 2) operators in the basis (|0>, |1>))
# --------------------------------------------------------------------------
KET_0 = np.array([1, 0], dtype=complex)
KET_1 = np.array([0, 1], dtype=complex)
KET_PLUS = (KET_0 + KET_1) / np.sqrt(2)

ID2 = np.eye(2, dtype=complex)
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
PROJ_0 = np.outer(KET_0, KET_0.conj())         # |0><0|
PROJ_1 = np.outer(KET_1, KET_1.conj())         # |1><1|
SIGMA_MINUS = np.outer(KET_0, KET_1.conj())    # |0><1|, lowers |1> -> |0>

RHO_0 = PROJ_0.copy()
RHO_1 = PROJ_1.copy()
RHO_PLUS = np.outer(KET_PLUS, KET_PLUS.conj())


# --------------------------------------------------------------------------
# Kraus representation
# --------------------------------------------------------------------------
def apply_kraus(rho, Ks):
    """Apply a channel in Kraus form, E(rho) = sum_k K_k rho K_k†.

    Parameters
    ----------
    rho : array_like, shape (d_in, d_in)
        Input density matrix in the computational basis.
    Ks : sequence of array_like, each of shape (d_out, d_in)
        Kraus operators.

    Returns
    -------
    numpy.ndarray, shape (d_out, d_out), dtype complex
        Output density matrix (a density matrix, not a ket or superoperator).

    Raises
    ------
    ValueError
        If rho is not square, Ks is empty, or operator shapes are inconsistent.
    """
    rho = np.asarray(rho, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
        raise ValueError(f"rho must be a square matrix, got shape {rho.shape}.")
    if len(Ks) == 0:
        raise ValueError("Ks must contain at least one Kraus operator.")
    d_in = rho.shape[0]
    d_out = np.asarray(Ks[0]).shape[0]
    out = np.zeros((d_out, d_out), dtype=complex)
    for k, K in enumerate(Ks):
        K = np.asarray(K, dtype=complex)
        if K.shape != (d_out, d_in):
            raise ValueError(f"Kraus operator {k} has shape {K.shape}; expected {(d_out, d_in)}.")
        out += K @ rho @ K.conj().T
    return out


def kraus_completeness_sum(Ks):
    """Return S = sum_k K_k† K_k, shape (d_in, d_in), dtype complex."""
    Ks = [np.asarray(K, dtype=complex) for K in Ks]
    d_in = Ks[0].shape[1]
    S = np.zeros((d_in, d_in), dtype=complex)
    for K in Ks:
        S += K.conj().T @ K
    return S


def check_tp(Ks, tol=1e-10):
    """Check trace preservation, sum_k K_k† K_k = I.

    Parameters
    ----------
    Ks : sequence of array_like, each of shape (d_out, d_in)
    tol : float
        Largest allowed absolute deviation of any element of S from I.

    Returns
    -------
    bool
        True if max_ij |(S - I)_ij| <= tol.
    """
    S = kraus_completeness_sum(Ks)
    return bool(np.max(np.abs(S - np.eye(S.shape[0]))) <= tol)


check_trace_preservation = check_tp   # longer alias


# --------------------------------------------------------------------------
# The three noise channels (Kraus operators), p in [0, 1]
# --------------------------------------------------------------------------
def _check_p(p):
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p}.")


def bit_flip_kraus(p):
    """Bit-flip channel: K0 = sqrt(1-p) I, K1 = sqrt(p) sigma_x.

    p : float in [0, 1], probability of a NOT error (dimensionless).
    Returns [K0, K1], each (2, 2) complex in the basis (|0>, |1>).
    """
    _check_p(p)
    return [np.sqrt(1 - p) * ID2, np.sqrt(p) * SIGMA_X]


def phase_damping_kraus(p):
    """Phase-damping channel: K0 = sqrt(1-p) I, K1 = sqrt(p)|0><0|, K2 = sqrt(p)|1><1|.

    p : float in [0, 1]; off-diagonal elements are multiplied by 1 - p.
    Returns [K0, K1, K2], each (2, 2) complex.
    """
    _check_p(p)
    return [np.sqrt(1 - p) * ID2, np.sqrt(p) * PROJ_0, np.sqrt(p) * PROJ_1]


def amplitude_damping_kraus(p):
    """Amplitude-damping channel: K0 = |0><0| + sqrt(1-p)|1><1|, K1 = sqrt(p)|0><1|.

    p : float in [0, 1], probability that |1> decays to |0> (|0> is the ground state).
    Returns [K0, K1], each (2, 2) complex.
    """
    _check_p(p)
    return [PROJ_0 + np.sqrt(1 - p) * PROJ_1, np.sqrt(p) * SIGMA_MINUS]


# Closed-form outputs, written element by element (independent of apply_kraus)
def analytic_bit_flip(rho, p):
    """Closed-form bit-flip output [[(1-p)r00+p r11, (1-p)r01+p r10], [.., (1-p)r11+p r00]]."""
    r00, r01, r10, r11 = rho[0, 0], rho[0, 1], rho[1, 0], rho[1, 1]
    return np.array([[(1 - p) * r00 + p * r11, (1 - p) * r01 + p * r10],
                     [(1 - p) * r10 + p * r01, (1 - p) * r11 + p * r00]], dtype=complex)


def analytic_phase_damping(rho, p):
    """Closed-form phase-damping output [[r00, (1-p) r01], [(1-p) r10, r11]]."""
    return np.array([[rho[0, 0], (1 - p) * rho[0, 1]],
                     [(1 - p) * rho[1, 0], rho[1, 1]]], dtype=complex)


def analytic_amplitude_damping(rho, p):
    """Closed-form amplitude-damping output [[r00+p r11, sqrt(1-p) r01], [.., (1-p) r11]]."""
    s = np.sqrt(1 - p)
    return np.array([[rho[0, 0] + p * rho[1, 1], s * rho[0, 1]],
                     [s * rho[1, 0], (1 - p) * rho[1, 1]]], dtype=complex)


# --------------------------------------------------------------------------
# Choi matrix
# --------------------------------------------------------------------------
def choi_from_kraus(Ks):
    """Unnormalised Choi operator J = sum_{ij} |i><j| (x) E(|i><j|).

    Parameters
    ----------
    Ks : sequence of array_like, each of shape (d_out, d_in)

    Returns
    -------
    numpy.ndarray, shape (d_in*d_out, d_in*d_out), complex.
        Row/column index (i, a) -> i*d_out + a. Equivalent to
        J = sum_k |K_k>><<K_k| with |K>> = sum_i |i> (x) K|i>.
        Divide by d_in for the normalised convention (trace one).
    """
    Ks = [np.asarray(K, dtype=complex) for K in Ks]
    d_out, d_in = Ks[0].shape
    J = np.zeros((d_in * d_out, d_in * d_out), dtype=complex)
    for i in range(d_in):
        for j in range(d_in):
            Eij = np.zeros((d_in, d_in), dtype=complex)
            Eij[i, j] = 1.0
            J[i * d_out:(i + 1) * d_out, j * d_out:(j + 1) * d_out] = apply_kraus(Eij, Ks)
    return J


def apply_choi(rho, J, d):
    """Recover E(rho) = Tr_in[(rho^T (x) I) J] from the unnormalised Choi operator.

    Parameters
    ----------
    rho : array_like, shape (d, d)   input density matrix
    J : array_like, shape (d*d_out, d*d_out)   unnormalised Choi operator
    d : int   input dimension d_in (d_out is inferred from J)

    Returns
    -------
    numpy.ndarray, shape (d_out, d_out), complex.
    """
    rho = np.asarray(rho, dtype=complex)
    J = np.asarray(J, dtype=complex)
    if rho.shape != (d, d):
        raise ValueError(f"rho must have shape {(d, d)}, got {rho.shape}.")
    if J.ndim != 2 or J.shape[0] != J.shape[1] or J.shape[0] % d != 0:
        raise ValueError(f"J has shape {J.shape}, incompatible with input dimension {d}.")
    d_out = J.shape[0] // d
    J4 = J.reshape(d, d_out, d, d_out)                 # indices (i, a, j, b)
    # (rho^T (x) I) J, then trace over the input index:  sum_{k,i} rho[k,i] J[k,a,i,b]
    return np.einsum("ki,kaib->ab", rho, J4)


def choi_diagnostics(J, d_in, tol=1e-10):
    """Check complete positivity and trace preservation from the Choi operator.

    Returns a dict: 'min_eigenvalue' (float, of the Hermitian part of J),
    'hermitian', 'completely_positive' (min eigenvalue >= -tol),
    'trace_preserving' (Tr_out J = I_in within tol), 'trace' (Tr J; equals d_in
    for a TP map).
    """
    J = np.asarray(J, dtype=complex)
    d_out = J.shape[0] // d_in
    herm = bool(np.max(np.abs(J - J.conj().T)) <= tol)
    min_eig = float(np.linalg.eigvalsh(0.5 * (J + J.conj().T)).min())
    tr_out = np.einsum("iaja->ij", J.reshape(d_in, d_out, d_in, d_out))
    return {
        "min_eigenvalue": min_eig,
        "hermitian": herm,
        "completely_positive": herm and min_eig >= -tol,
        "trace_preserving": bool(np.max(np.abs(tr_out - np.eye(d_in))) <= tol),
        "trace": float(np.trace(J).real),
    }


def kraus_from_choi(J, d_in, tol=1e-12):
    """Kraus operators from a CP Choi operator by eigendecomposition.

    J = sum_k lam_k |v_k><v_k|  gives K_k = sqrt(lam_k) * reshape(v_k, (d_in, d_out)).T,
    keeping eigenvalues lam_k > tol. Returns a list of (d_out, d_in) complex arrays
    (not unique: any unitary mixing of the Kraus operators gives the same J).
    """
    J = np.asarray(J, dtype=complex)
    d_out = J.shape[0] // d_in
    lam, V = np.linalg.eigh(0.5 * (J + J.conj().T))
    return [np.sqrt(l) * V[:, k].reshape(d_in, d_out).T
            for k, l in enumerate(lam) if l > tol]


# --------------------------------------------------------------------------
# Bloch vector and unitality
# --------------------------------------------------------------------------
def bloch_vector(rho):
    """Bloch vector r = (Tr rho sx, Tr rho sy, Tr rho sz) of a qubit density matrix.

    rho : (2, 2) array. Returns a real array of shape (3,); |r| <= 1 for a
    physical state, and rho = (I + r.sigma)/2.
    """
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != (2, 2):
        raise ValueError(f"bloch_vector needs a (2, 2) matrix, got {rho.shape}.")
    return np.array([np.trace(rho @ S).real for S in (SIGMA_X, SIGMA_Y, SIGMA_Z)])


def density_from_bloch(r):
    """Qubit density matrix (I + r.sigma)/2 from a real 3-vector r; shape (2, 2)."""
    r = np.asarray(r, dtype=float)
    return 0.5 * (ID2 + r[0] * SIGMA_X + r[1] * SIGMA_Y + r[2] * SIGMA_Z)


def is_unital(Ks, tol=1e-10):
    """True if the channel maps the maximally mixed state to itself, E(I/d) = I/d.

    Equivalent to sum_k K_k K_k† = I when d_out = d_in.
    """
    Ks = [np.asarray(K, dtype=complex) for K in Ks]
    d_out, d_in = Ks[0].shape
    if d_out != d_in:
        return False
    out = apply_kraus(np.eye(d_in) / d_in, Ks)
    return bool(np.max(np.abs(out - np.eye(d_in) / d_in)) <= tol)

