# lindblad.py  (group 3)
# vec / unvec, the liouvillian, and rk4 to solve the master equation
#     drho/dt = -i[H, rho] + sum_k g_k (L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho})
#
# conventions: hbar = 1 (so H and the rates are in 1/time), arrays are complex,
# basis (|0>, |1>), sigma_minus = |0><1|, vec stacks columns (same as reshape order="F")
#
# vec, unvec, liouvillian, gkls_rhs
# rk4, evolve

import numpy as np


##############################################################
#VECTORISATION OF A MATRIX
##############################################################
#IDEA
#1. input a mxn matrix
#2. extract number of rows and columns
#3. extract columns, for column stacking
#
#col1 = X[:,1]
#col2 = X[:,2]
#col3 = X[:,3]
#...
#coln = X[:,NC]
#
#4. create a list called "vectorX" with an empty list (since empty list cannot be appended)
#5. In the while loop,
#5.1 extract one column and append it to vectorX list
#5.2 continue this for all columns
#6. Concatenate the vectorX list - also concatenating the blank list makes no difference, since it contains no elements
#6. A check to make sure that all elements have been captured
###############################################################

def vec(X):
    """
    stacks the columns of X one after another (same as X.reshape(-1, order="F"))
    X: (NR, NC) matrix, e.g. a (d,d) density matrix in the (|0>, |1>) basis
    returns a 1d array of length NR*NC. for a qubit rho: (rho00, rho10, rho01, rho11)
    """
    (NR, NC) = np.shape(X)

    if NR!=NC:
        print("Input Matrix No. of Rows not equal to No. of Columns")

    vectorX = np.array([])

    i=0
    while (0<=i<NC):
        vectorX = np.append(vectorX,X[:,i])
        i+=1

    if len(vectorX) != NR*NC:
        raise ValueError("No. of elements in vectorised X not equal to total number of elements in input matrix")

    return(vectorX)


##########################################################
# UNVECTORISATION FUNCTION
##########################################################
# Idea
#
# vec(X) stacks the columns of a matrix one after another
# into a single 1D array. unvec undoes this.
#
# Chunking the array:
#   Suppose x has length N and each column has length d.
#   Then there are N/d columns. The n-th column (n = 0, 1,
#   ..., N/d - 1) starts at index  n*d  and ends at index
#   (n+1)*d - 1  (inclusive).
#
#   Example: N = 20, d = 4  ->  5 columns
#     n = 0:  indices  0 ..  3
#     n = 1:  indices  4 ..  7
#     n = 2:  indices  8 .. 11
#     n = 3:  indices 12 .. 15
#     n = 4:  indices 16 .. 19
#
#   Only n changes; it runs from 0 to N/d - 1.
#
#   Python detail: slices EXCLUDE the end index, so the
#   inclusive range n*d .. (n+1)*d - 1 is written
#   x[n*d : (n+1)*d]. Likewise range(N//d) already stops
#   at N/d - 1, so no extra "- 1" is needed.
#
# Why the transpose:
#   Storing the temp_array in a list and turning it into an
#   array makes each chunk a ROW. But each chunk is meant
#   to be a COLUMN of the matrix, so we transpose at the
#   end (.T).
#
#   Example: x = [1, 3, 2, 4], d = 2
#     temp_array      = [[1, 3], [2, 4]]     (rows)
#     temp_array.T    = [[1, 2], [3, 4]]     (columns)
#
# Check: unvec(vec(A), d) should return A.
##########################################################

def unvec(x, d):
    """
    undoes vec, fills the matrix back column by column (same as x.reshape((d,d), order="F"))
    x: 1d array of length d*d, d: number of rows
    returns a (d, len(x)//d) matrix, so (d,d) for a vectorized density matrix
    """
    N = len(x)

    if N % d != 0:
        raise ValueError("len(x) must be divisible by d")

    temp_array = []
    for n in range(N // d):
        temp_array.append(x[n*d : (n+1)*d])

    return np.array(temp_array).T


######################################################################
# CONSTRUCTING LIOUVILLIAN
######################################################################

def liouvillian(H,jumps,rates):
    """
    builds the liouvillian so that vec(drho/dt) = L @ vec(rho)  (column stacking)
        L = -i(I x H - H^T x I) + sum_k g_k [L* x L - 1/2 (I x Ld L + (Ld L)^T x I)]
    x is np.kron, Ld = L^dag. (Ld L)^T = L^T L*, that's what is used below
    H: (d,d) hamiltonian in 1/time (hbar = 1)
    jumps: list of (d,d) jump operators, e.g. sigma_minus = |0><1|, sigma_z
    rates: list of rates g_k >= 0 in 1/time, one for each jump operator
    returns a (d*d, d*d) complex matrix. it's a superoperator (acts on vec(rho)), not an operator
    """
    HR, HC = np.shape(H)
    if len(jumps)  != len(rates):
        raise ValueError("No. of jumps provided not equal to no.of rates")

    Number_of_jump_ops = len(jumps)

    #Hamiltonian Commutator Part - L1
    I = np.identity(HR)
    L1 = -1j*(np.kron(I,H) - np.kron(H.T, I))

    #Jump operators part - L2
    k=0
    L2 = np.zeros((HR*HR, HR*HR), dtype=complex) #since dim of nxn tensor nxn is n^2 x n^2
    while(0<=k<Number_of_jump_ops):

        L = jumps[k]
        L_conj = np.conjugate(jumps[k])
        L_dagger = L_conj.T

        kth_term = np.kron(L_conj, L) - 0.5*( np.kron(I,L_dagger @ L) + np.kron(L.T @ L_conj, I) )
        total_kth_term = rates[k]*(kth_term)

        L2 += total_kth_term
        k+=1

    Liouv = L1 + L2
    return Liouv


######################################################################
# DRHO/DT DIRECTLY, NO VEC
######################################################################

def gkls_rhs(H, jumps, rates, rho):
    """
    drho/dt done directly with matrix products, no vec:
        -i[H, rho] + sum_k g_k (L rho L^dag - 1/2 {L^dag L, rho})
    used to check the liouvillian, unvec(liouvillian(...) @ vec(rho), d) should give the same
    H: (d,d) hamiltonian (1/time), jumps: list of (d,d), rates: list (1/time)
    rho: (d,d) density matrix in the same basis as H
    returns drho/dt as a (d,d) matrix
    """
    def H_part(H,rho):
        """-i[H, rho]"""
        return -1j*(H@rho - rho@H)

    def Anticommutator_part(L,rho):
        """-1/2 {L^dag L, rho}"""
        return -1*0.5*( (np.conjugate(L).T @ L @ rho ) + (rho@np.conjugate(L).T@L) )

    def Jump_part(L,rho):
        """L rho L^dag"""
        return L @ rho @ np.conjugate(L).T

    decoherent_part = np.zeros(np.shape(rho), dtype=complex)   # same size as rho, so any d works
    for i in range(len(jumps)):
        decoherent_part = decoherent_part + rates[i]*(Jump_part(jumps[i], rho) + Anticommutator_part(jumps[i], rho))

    rho_dot = H_part(H,rho) + decoherent_part
    return rho_dot


######################################################################
# RK4
# dv/dt = L v with v = vec(rho). each step uses the slope at the start,
# twice at the midpoint and at the end, weighted 1, 2, 2, 1 (divided by 6)
######################################################################

def rk4(L, v0, times):
    """
    4th order Runge-Kutta for 'dv/dt = L @ v', with fixed time step 'dt'

    Parameters
    ----------
    L : (d^2, d^2) Liouvillian matrix (superoperator, in 1/time)
    v0: (d^2, ) initial column stacked vectorized density matrix
    times: 1D array of increasing time points (in 1/rate), step = times[i+1] - times[i]

    Returns
    -------
    output: (len(times), d^2) Trajectory of vectorized density matrices
            (still vectors, unvec gives the (d, d) matrices)
    """
    # Converting input/initial conditions to a NumPy array (without unnecessary copying if already an array) for vectorized computations
    L = np.asarray(L, dtype=complex)
    times = np.asarray(times, dtype=float)
    v = np.asarray(v0, dtype=complex).copy()           # here we create an independent working copy to prevent modification of v0

    n_steps = len(times)                               # no. of time points for which solution is stored
    v_size = len(v)                                    # no.of components in the vectorized density matrix

    # Creating a storage array where all RK4 results will be saved
    output = np.zeros((n_steps, v_size), dtype=complex)
    output[0] = v                                      # stores the initial vectorized density matrix

    for i in range(n_steps - 1):
        dt = times[i + 1] - times[i]                   # time step
        k1 = L @ v                                     # slope at beginning of interval
        k2 = L @ (v + (0.5 * dt * k1))                 # slope at midpoint using k1
        k3 = L @ (v + (0.5 * dt * k2))                 # slope at midpoint using k2
        k4 = L @ (v + (dt * k3))                       # slope at the end of interval
        v = v + (dt / 6.0) * (k1 + 2*k2 +2*k3 + k4)    # updating state using RK4 weighted avg. of slopes

        output[i + 1] = v                              # stores the updated vectorized density matrix at each time step

    return output


def evolve(H, jumps, rates, rho0, times):
    """
    Solving GKLS with RK4 and reconstructing density matrices

    Parameters
    ----------
    H : (d, d) system Hamiltonian (note hbar=1, in 1/time)
    jumps: list of (d, d) jump operators L_k (basis (|0>, |1>), sigma_minus = |0><1|)
    rates: non-negative decay rates(gamma_k) corresponding to each L_k (in 1/time)
    rho0: (d, d) initial density matrix (not a ket)
    times: 1D array of time points (in 1/rate)

    Returns
    -------
    times
    rhos: (len(times), d, d) reconstructed density matrices, rhos[i] = rho(times[i])
    """
    rho0 = np.asarray(rho0, dtype=complex)    # Initial density matrix

    # Extracting Hilbert space dimensions from density matrix
    d = rho0.shape[0]

    L = liouvillian(H, jumps, rates)          # constructing Liouvillain superoperator
    v0 = vec(rho0)                            # vectorize the initial density matrix

    # Evolving system using RK4
    v = rk4(L, v0, times)

    n_steps = len(times)
    rhos = np.zeros((n_steps, d, d), dtype=complex)

    for i in range(n_steps):
        v_i = v[i]                           # flattened d^2-length vectorized density matrix at time step i
        rhos[i] = unvec(v_i, d)              # reshaping the flat vector into d x d matrix by inverse vectorization and storing

    return times, rhos
