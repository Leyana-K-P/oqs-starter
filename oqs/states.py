#group1
"""
Group 1: Quantum states, reduced states, and entanglement diagnostics.

Shared conventions:
- All states (kets) and operators are complex NumPy arrays (dtype=complex).
- Kets are 1D arrays of shape (d,).
- Density matrices and operators are 2D arrays of shape (d, d).
- Matrix multiplication uses @ and Hermitian conjugate uses A.conj().T.
- Units: hbar = 1; entropy is in bits (log base 2).
- Qubit basis is (|0>, |1>) with sigma_- = |0><1| and sigma_+ = |1><0|.
"""

import numpy as np



# 1. Basis states, density matrices, and composite (tensor product) states

def basis(d, i):
    """
    Create the computational basis ket |i> in a d-dimensional space.

    Inputs:
        d (int): dimension of the space (must be >= 1).
        i (int): basis index (must satisfy 0 <= i < d).
    Output:
        1D complex array (ket) of shape (d,), dimensionless,
        in the computational basis {|0>, |1>, ..., |d-1>}.
    """
    if d < 1:
        raise ValueError("Dimension d must be at least 1.")
    if i < 0 or i >= d:
        raise ValueError("Index i must be between 0 and d - 1.")

    ket = np.zeros(d, dtype=complex)
    ket[i] = 1.0
    return ket


def density(psi, normalize=False):
    """
    Build the pure-state density matrix rho = |psi><psi|.

    Inputs:
        psi (array): state vector (ket) of shape (d,) or (d, 1).
        normalize (bool): if True, normalize psi first (default False).
    Output:
        2D complex array (density matrix) of shape (d, d), dimensionless,
        in the same basis as psi.
    """
    ket = np.array(psi, dtype=complex).reshape(-1)

    if normalize:
        norm = np.linalg.norm(ket)
        if norm == 0:
            raise ValueError("Cannot normalize the zero vector.")
        ket = ket / norm

    # Turn ket into a column vector (d, 1) and multiply |psi><psi|
    col = ket.reshape(-1, 1)
    return col @ col.conj().T


def tensor(*objects):
    """
    Compute the Kronecker (tensor) product of two or more kets or matrices.

    Inputs:
        *objects: two or more 1D kets or 2D matrices.
    Output:
        Complex array (composite ket or operator) in the product basis,
        dimensionless.
    """
    if len(objects) < 2:
        raise ValueError("tensor() needs at least two inputs.")

    result = np.array(objects[0], dtype=complex)
    for obj in objects[1:]:
        result = np.kron(result, np.array(obj, dtype=complex))
    return result


def composite_state(rho_a, rho_b):
    """
    Build the product density matrix rho_AB = rho_A (x) rho_B.

    Inputs:
        rho_a (array): density matrix of subsystem A, shape (d_A, d_A).
        rho_b (array): density matrix of subsystem B, shape (d_B, d_B).
    Output:
        2D complex array (density matrix) of shape (d_A * d_B, d_A * d_B),
        dimensionless, in the product computational basis |i_A> (x) |i_B>.
    """
    a = np.array(rho_a, dtype=complex)
    b = np.array(rho_b, dtype=complex)
    return np.kron(a, b)



# 2. Standard single-qubit kets and operators

KET_0 = basis(2, 0)
KET_1 = basis(2, 1)
KET_PLUS = (KET_0 + KET_1) / np.sqrt(2)
KET_MINUS = (KET_0 - KET_1) / np.sqrt(2)

I2 = np.eye(2, dtype=complex)
SIGMA_X = np.array([[0, 1], [1, 0]], dtype=complex)
SIGMA_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
SIGMA_Z = np.array([[1, 0], [0, -1]], dtype=complex)
SIGMA_MINUS = np.outer(KET_0, KET_1.conj())   # sigma_- = |0><1|
SIGMA_PLUS = SIGMA_MINUS.conj().T             # sigma_+ = |1><0|

# Short names for convenience
ket0 = KET_0
ket1 = KET_1
ket_plus = KET_PLUS
ket_minus = KET_MINUS
sx = SIGMA_X
sy = SIGMA_Y
sz = SIGMA_Z
sm = SIGMA_MINUS
sp = SIGMA_PLUS


# 3. Two-qubit entangled states


def bell_state(label="phi+"):
    """
    Return one of the four two-qubit Bell kets.

    Inputs:
        label (str): "phi+", "phi-", "psi+", or "psi-" (default "phi+").
    Output:
        1D complex array (ket) of shape (4,), dimensionless,
        in the basis (|00>, |01>, |10>, |11>).
    """
    ket00 = np.kron(KET_0, KET_0)
    ket01 = np.kron(KET_0, KET_1)
    ket10 = np.kron(KET_1, KET_0)
    ket11 = np.kron(KET_1, KET_1)

    name = label.strip().lower()
    if name == "phi+":
        return (ket00 + ket11) / np.sqrt(2)
    elif name == "phi-":
        return (ket00 - ket11) / np.sqrt(2)
    elif name == "psi+":
        return (ket01 + ket10) / np.sqrt(2)
    elif name == "psi-":
        return (ket01 - ket10) / np.sqrt(2)
    else:
        raise ValueError("label must be 'phi+', 'phi-', 'psi+', or 'psi-'.")


def parameterized_two_qubit_state(theta, phi=0.0):
    """
    Return the two-qubit ket |psi(theta, phi)> = cos(theta)|00> + e^(i*phi)*sin(theta)|11>.

    Inputs:
        theta (float): angle in radians (usually 0 <= theta <= pi/4).
        phi (float): relative phase in radians (default 0.0).
    Output:
        1D complex array (ket) of shape (4,), dimensionless,
        in the basis (|00>, |01>, |10>, |11>).
    """
    ket00 = np.kron(KET_0, KET_0)
    ket11 = np.kron(KET_1, KET_1)
    return np.cos(theta) * ket00 + np.exp(1j * phi) * np.sin(theta) * ket11



# 4. Partial trace and partial transpose (for any local dimensions d_A, d_B)


def partial_trace(rho, dims, keep):
    """
    Compute the reduced density matrix by tracing out one subsystem.

    Inputs:
        rho (array): composite density matrix of shape (d_A * d_B, d_A * d_B).
        dims (tuple): local dimensions (d_A, d_B).
        keep (int): 0 to keep subsystem A (trace out B),
                    1 to keep subsystem B (trace out A).
    Output:
        2D complex array (reduced density matrix) of shape (d_A, d_A) if keep=0,
        or (d_B, d_B) if keep=1, dimensionless, in the computational basis.
    """
    d_a, d_b = dims
    rho = np.array(rho, dtype=complex)

    if rho.shape != (d_a * d_b, d_a * d_b):
        raise ValueError("rho shape does not match dims = (d_A, d_B).")

    # Step 1: Reshape rho into a 4-index array R[i_A, i_B, j_A, j_B]
    rho_4 = rho.reshape(d_a, d_b, d_a, d_b)

    # Step 2: Sum over the repeated index of the subsystem being traced out
    if keep == 0:
        # Keep A, trace out B: rho_A[i, j] = sum_k R[i, k, j, k]
        rho_a = np.zeros((d_a, d_a), dtype=complex)
        for i in range(d_a):
            for j in range(d_a):
                for k in range(d_b):
                    rho_a[i, j] += rho_4[i, k, j, k]
        return rho_a

    elif keep == 1:
        # Keep B, trace out A: rho_B[i, j] = sum_k R[k, i, k, j]
        rho_b = np.zeros((d_b, d_b), dtype=complex)
        for i in range(d_b):
            for j in range(d_b):
                for k in range(d_a):
                    rho_b[i, j] += rho_4[k, i, k, j]
        return rho_b

    else:
        raise ValueError("keep must be 0 (keep A) or 1 (keep B).")


def partial_transpose(rho, dims, subsystem=1):
    """
    Compute the partial transpose of rho on subsystem A (0) or B (1).

    Inputs:
        rho (array): composite density matrix of shape (d_A * d_B, d_A * d_B).
        dims (tuple): local dimensions (d_A, d_B).
        subsystem (int): 0 to transpose A, 1 to transpose B (default 1).
    Output:
        2D complex array (Hermitian operator) of shape (d_A * d_B, d_A * d_B),
        dimensionless, in the product computational basis.
    """
    d_a, d_b = dims
    rho = np.array(rho, dtype=complex)

    if rho.shape != (d_a * d_b, d_a * d_b):
        raise ValueError("rho shape does not match dims = (d_A, d_B).")

    # Step 1: Reshape rho into a 4-index array R[i_A, i_B, j_A, j_B]
    rho_4 = rho.reshape(d_a, d_b, d_a, d_b)
    pt_4 = np.zeros((d_a, d_b, d_a, d_b), dtype=complex)

    # Step 2: Swap bra and ket indices for the chosen subsystem
    if subsystem == 1:
        # Transpose on B: swap i_B (j) and j_B (l)
        for i in range(d_a):
            for j in range(d_b):
                for k in range(d_a):
                    for l in range(d_b):
                        pt_4[i, j, k, l] = rho_4[i, l, k, j]

    elif subsystem == 0:
        # Transpose on A: swap i_A (i) and j_A (k)
        for i in range(d_a):
            for j in range(d_b):
                for k in range(d_a):
                    for l in range(d_b):
                        pt_4[i, j, k, l] = rho_4[k, j, i, l]

    else:
        raise ValueError("subsystem must be 0 (A) or 1 (B).")

    # Step 3: Reshape back into a standard 2D matrix
    return pt_4.reshape(d_a * d_b, d_a * d_b)



# 5. Entanglement diagnostics and validation checks


def purity(rho):
    """
    Compute the purity Tr(rho^2) of a density matrix.

    Inputs:
        rho (array): density matrix of shape (d, d).
    Output:
        float: Tr(rho^2) (dimensionless), between 1/d and 1.
    """
    rho = np.array(rho, dtype=complex)
    return float(np.real(np.trace(rho @ rho)))


def entropy(rho, base=2.0, tol=1e-12):
    """
    Compute the von Neumann entropy S(rho) = -sum_j lambda_j * log_b(lambda_j),
    using the convention 0 * log(0) = 0.

    Inputs:
        rho (array): Hermitian density matrix of shape (d, d).
        base (float): logarithm base (default 2.0 for bits).
        tol (float): ignore eigenvalues <= tol to avoid log(0) (default 1e-12).
    Output:
        float: von Neumann entropy in bits (when base=2.0).
    """
    rho = np.array(rho, dtype=complex)
    # Make sure matrix is exactly Hermitian before finding eigenvalues
    herm = 0.5 * (rho + rho.conj().T)
    eigenvalues = np.linalg.eigvalsh(herm)

    total = 0.0
    for lam in eigenvalues:
        if lam > tol:
            total -= lam * (np.log(lam) / np.log(base))

    if abs(total) < tol:
        return 0.0
    return float(total)


def partial_transpose_eigenvalues(rho, dims, subsystem=1):
    """
    Compute the sorted real eigenvalues of the partial transpose rho^{T_sub}.
    A negative eigenvalue certifies entanglement (Peres-Horodecki criterion).

    Inputs:
        rho (array): composite density matrix of shape (d_A * d_B, d_A * d_B).
        dims (tuple): local dimensions (d_A, d_B).
        subsystem (int): 0 for A, 1 for B (default 1).
    Output:
        1D real float array of shape (d_A * d_B,), sorted from smallest to largest,
        dimensionless.
    """
    rho_pt = partial_transpose(rho, dims, subsystem)
    herm_pt = 0.5 * (rho_pt + rho_pt.conj().T)
    return np.linalg.eigvalsh(herm_pt)


def is_hermitian(operator, atol=1e-10):
    """
    Check if a matrix equals its conjugate transpose (A == A^dagger).

    Inputs:
        operator (array): square matrix of shape (d, d).
        atol (float): numerical tolerance (default 1e-10).
    Output:
        bool: True if Hermitian, False otherwise.
    """
    arr = np.array(operator, dtype=complex)
    return bool(np.allclose(arr, arr.conj().T, atol=atol))


def is_density_matrix(rho, atol=1e-10):
    """
    Check if rho is a valid physical density matrix:
    1. Hermitian (rho == rho^dagger)
    2. Trace equals 1
    3. All eigenvalues are >= 0 (within tolerance)

    Inputs:
        rho (array): candidate density matrix of shape (d, d).
        atol (float): numerical tolerance (default 1e-10).
    Output:
        bool: True if all three conditions hold, False otherwise.
    """
    arr = np.array(rho, dtype=complex)

    if not is_hermitian(arr, atol=atol):
        return False

    if abs(np.trace(arr) - 1.0) > atol:
        return False

    herm = 0.5 * (arr + arr.conj().T)
    min_eig = np.min(np.linalg.eigvalsh(herm))
    return bool(min_eig >= -atol)


def random_density_matrix(d, seed=None):
    """
    Generate a reproducible random valid density matrix of shape (d, d).

    Inputs:
        d (int): Hilbert-space dimension (must be >= 1).
        seed (int or None): random seed for reproducibility.
    Output:
        2D complex array (density matrix) of shape (d, d), dimensionless.
    """
    if d < 1:
        raise ValueError("Dimension d must be at least 1.")

    rng = np.random.default_rng(seed)
    G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = G @ G.conj().T
    return rho / np.real(np.trace(rho))
