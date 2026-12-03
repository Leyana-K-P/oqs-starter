# oqs-starter
Building an Open Quantum Systems Python Repository
# OQS Starter — Group 1: Quantum states and entanglement

PH5212/PH6212 Open Quantum Systems 

· Group 1 · Module: `oqs/states.py`

## Folder layout

```
oqs-starter/
├── README.md
├── requirements.txt
├── oqs/
│   ├── __init__.py
│   └── states.py          # Group 1 module
├── examples/
│   └── example_g1.py      # Tasks 3–5: prints results, saves figures
├── tests/
│   └── test_g1.py         # 11 validation tests
└── figures/
    ├── g1_purity_entropy.png
    └── g1_partial_transpose.png
```

Only `numpy` and `matplotlib` are used (no QuTiP or Qiskit).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

From inside `oqs-starter/`:

```bash
python examples/example_g1.py    # prints results, saves the two figures
python -m unittest discover tests -v
```

## Using the module (for other groups)

```python
from oqs import states

rho = states.density(states.ket_plus)                  # |+><+|
rho_bell = states.density(states.bell_state("phi+"))
rho_A = states.partial_trace(rho_bell, dims=(2, 2), keep=0)
```

Conventions: kets have shape `(d,)` and operators have shape `(d, d)`, both with `dtype=complex`.
ħ = 1, entropy is in bits, and σ₋ = |0⟩⟨1|.

| Function | Returns |
|---|---|
| `basis(d, i)` | ket \|i⟩, shape `(d,)` |
| `density(psi)` | \|ψ⟩⟨ψ\|, shape `(d, d)` |
| `tensor(a, b, ...)`, `composite_state(rhoA, rhoB)` | Kronecker product |
| `bell_state(label)` | `"phi+"`, `"phi-"`, `"psi+"`, `"psi-"`, shape `(4,)` |
| `parameterized_two_qubit_state(theta, phi=0)` | cos θ\|00⟩ + e^{iφ} sin θ\|11⟩ |
| `partial_trace(rho, dims, keep)` | reduced state; `keep=0` keeps A, `keep=1` keeps B |
| `partial_transpose(rho, dims, subsystem=1)` | ρ^{T_B} (or ρ^{T_A} with `subsystem=0`) |
| `partial_transpose_eigenvalues(rho, dims)` | sorted real eigenvalues of ρ^{T_B} |
| `purity(rho)`, `entropy(rho)` | Tr ρ², von Neumann entropy in bits |
| `is_hermitian`, `is_density_matrix`, `random_density_matrix(d, seed)` | validation helpers |

Constants: `ket0`, `ket1`, `ket_plus`, `ket_minus`, `I2`, `sx`, `sy`, `sz`, `sm` (σ₋), `sp` (σ₊).

## Results and physics

**Bell state.** Tr_B |Φ⁺⟩⟨Φ⁺| = I/2. The reduced state is maximally mixed, with purity 1/2 and entropy 1 bit.

**|ψ(θ)⟩ = cos θ|00⟩ + sin θ|11⟩.** The reduced state is ρ_A = diag(cos²θ, sin²θ), which gives

- purity Tr ρ_A² = 1 − ½ sin²2θ, falling from 1 to 1/2;
- entropy S(ρ_A) = −cos²θ log₂cos²θ − sin²θ log₂sin²θ, rising from 0 to 1 bit.

The full two-qubit state stays pure, so only the reduced state shows the entanglement.
θ = 0 is the product state |00⟩, and θ = π/4 is the Bell state |Φ⁺⟩.

![purity and entropy](figures/Group-1/g1_purity_entropy.png)

**Partial transpose.** ρ^{T_B} has eigenvalues {cos²θ, sin²θ, ±sin θ cos θ}.
Transposing B moves the coherence |00⟩⟨11| into the {|01⟩, |10⟩} block, which becomes sinθcosθ σₓ with eigenvalues ±sinθcosθ.
So λ_min = −½ sin 2θ < 0 for every 0 < θ ≤ π/4.

Transposition is positive but not completely positive. Every separable state therefore stays positive under T_B, and a negative eigenvalue proves entanglement (Peres–Horodecki).
For 2×2 and 2×3 systems the converse also holds: a positive partial transpose means the state is separable.
A product state such as ρ_A ⊗ ρ_B always has a positive partial transpose, and the tests check this.

![partial transpose](figures/Group-1/g1_partial_transpose.png)

## Numerical accuracy and limitations

- Numerical purity, entropy and λ_min agree with the analytic formulas to within about 10⁻¹⁶.
- `entropy()` ignores eigenvalues ≤ 10⁻¹² so that 0 log 0 = 0 and round-off cannot produce log of a negative number.
- `partial_trace` and `partial_transpose` use explicit loops so the index contraction is easy to read. This is fine for a few qubits but slow for large systems, where `np.einsum` would be faster.
- For dimensions above 2×3, a positive partial transpose does not prove separability, because bound entangled states exist.

## Contributors

Group 1 members:

- Leyana K P
- Pragun Nepal
- Adaith A
- Pranav Guptta V
- Niranjan C A
- M venkadesan

All members worked together on this module and contributed equally.


# oqs-starter: Group 2 — Quantum channels, Kraus operators and Choi matrices

PH5212/PH6212 Open Quantum Systems, collaborative Python assignment.
This folder holds the **Group 2** contribution (`oqs/channels.py`) to the shared repository.
Only `numpy` and `matplotlib` are used.

## Installation (fresh computer)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import numpy, matplotlib; print('Environment ready')"
```

## Run

```powershell
python -m unittest discover tests -v      # automated tests (tests/test_g2.py)
python examples/example_g2.py             # checks + writes figures/group2/g2_*.png
python examples/example_g2.py --show      # same, and open the plot windows
```

## Layout

```
oqs/channels.py        # Group 2 module
examples/example_g2.py # demo of Tasks 1-5, produces the figures
tests/test_g2.py       # 22 unit tests
figures/group2/        # g2_noise_channels.png, g2_bloch_vectors.png, g2_choi_eigenvalues.png
```

## Conventions

Basis (|0>, |1>) with |0> the ground state, sigma_- = |0><1|; `dtype=complex`; hbar = 1.
A channel is a **list of Kraus operators**, each `(d_out, d_in)`. Outputs of the channel functions
are **density matrices** (`(d_out, d_out)`); `choi_from_kraus` returns a **Choi operator**.

* Choi operator (unnormalised): `J = sum_ij |i><j| (x) E(|i><j|)`, index `(i,a) -> i*d_out + a`.
  `J >= 0` iff E is completely positive; `Tr_out J = I_in` iff E is trace preserving, so `Tr J = d_in`
  (identity channel: `J = |Omega><Omega|`, `Tr J = 2`). Normalised convention: `J/d_in` (trace one,
  `Tr_out(J/d_in) = I/d_in`).
* Reconstruction: `E(rho) = Tr_in[(rho^T (x) I) J]`.
* Bloch vector: `r = (Tr rho sx, Tr rho sy, Tr rho sz)`, `rho = (I + r.sigma)/2`.

## Public API (`oqs/channels.py`)

| Function | Input | Output |
|---|---|---|
| `apply_kraus(rho, Ks)` | `rho (d_in,d_in)`, list of `(d_out,d_in)` | `(d_out,d_out)` density matrix |
| `check_tp(Ks, tol=1e-10)` | Kraus list | `bool` (Σ_k K_k† K_k = I) |
| `kraus_completeness_sum(Ks)` | Kraus list | `Σ_k K_k† K_k`, `(d_in,d_in)` |
| `bit_flip_kraus(p)`, `phase_damping_kraus(p)`, `amplitude_damping_kraus(p)` | `p` in [0,1] | lists of 2, 3, 2 `(2,2)` arrays |
| `analytic_bit_flip / _phase_damping / _amplitude_damping(rho, p)` | `(2,2)`, `p` | closed-form `(2,2)` output (independent check) |
| `choi_from_kraus(Ks)` | Kraus list | `J (d_in*d_out, d_in*d_out)` |
| `apply_choi(rho, J, d)` | `rho (d,d)`, `J`, input dim `d` | `(d_out,d_out)` density matrix |
| `choi_diagnostics(J, d_in, tol)` | Choi operator | dict: CP, TP, min eigenvalue, trace |
| `kraus_from_choi(J, d_in)` | Choi operator | list of Kraus operators (eigendecomposition) |
| `bloch_vector(rho)`, `density_from_bloch(r)` | `(2,2)` / `(3,)` | `(3,)` real / `(2,2)` |
| `is_unital(Ks)` | Kraus list | `bool` (E(I/d) = I/d) |

Minimal examples (for the exchange protocol):

```python
import numpy as np
from oqs import channels as ch

rho = np.array([[0, 0], [0, 1]], dtype=complex)                     # |1><1|
ch.apply_kraus(rho, ch.amplitude_damping_kraus(0.3)).real            # diag(0.3, 0.7)

Ks = ch.phase_damping_kraus(0.4)
J = ch.choi_from_kraus(Ks)                                           # (4, 4)
ch.apply_choi(np.array([[.5, .5], [.5, .5]], dtype=complex), J, 2)   # off-diagonals 0.5*(1-0.4)
```

For the integrated demo, Group 5/the integration script can call
`ch.apply_kraus(rho, ch.phase_damping_kraus(p))` with `p = 1 - exp(-kappa t)`; the
off-diagonal elements are multiplied by `1 - p = exp(-kappa t)`.

## Physics summary

| | Bit flip | Phase damping | Amplitude damping |
|---|---|---|---|
| rho_00 | (1-p)rho_00 + p rho_11 | rho_00 | rho_00 + p rho_11 |
| rho_01 | (1-p)rho_01 + p rho_10 | (1-p) rho_01 | sqrt(1-p) rho_01 |
| Bloch vector | (rx, (1-2p)ry, (1-2p)rz) | ((1-p)rx, (1-p)ry, rz) | (sqrt(1-p)rx, sqrt(1-p)ry, (1-p)rz + p) |
| Unital? | yes | yes | **no** (E(I/2) = diag((1+p)/2, (1-p)/2)) |

* **Bit flip** exchanges populations; the Bloch sphere contracts along y and z only, and the x axis
  (e.g. |+>) is untouched.
* **Phase damping** destroys coherence without energy exchange: the sphere shrinks towards the z axis.
* **Amplitude damping** models spontaneous emission at zero temperature: the sphere shrinks and its centre
  is shifted towards the ground state |0> (north pole, r_z = +1), so the channel is non-unital and
  has |0><0| as its fixed point. With `p = 1 - exp(-t/T1)` the coherences decay as `exp(-t/2T1)`
  (T2 = 2 T1).
* Complete positivity is established through the Choi matrix: all three channels have
  `J >= 0` (see `figures/group2/g2_choi_eigenvalues.png`; the Choi rank equals the number of linearly independent Kraus
  operators, which is 2 for all three channels; phase damping's three operators are dependent since
  I = |0><0| + |1><1|, so two eigenvalues are zero in every panel). The transpose map is included
  in the tests as a map that is positive but *not* completely positive (J = SWAP has eigenvalue -1).
* Kraus representations are not unique (e.g. phase damping equals a phase flip with probability p/2);
  `kraus_from_choi` returns one valid set.

## Numerical accuracy and limitations

* All checks use an absolute tolerance of 1e-10; observed deviations are ~1e-16 (machine precision),
  e.g. Choi reconstruction vs Kraus evolution differs by ~1e-16 for all channels, p values and input states.
* Positivity is tested with `eigvalsh` on the Hermitian part and a tolerance of -1e-10, since eigenvalues
  that are exactly zero come out as +-1e-17. Eigenvalues are not clipped.
* Channels are finite-dimensional; the noise-channel helpers are qubit-only, while `apply_kraus`,
  `choi_from_kraus`, `apply_choi`, `choi_diagnostics` and `kraus_from_choi` work for general
  `d_in`, `d_out` (tested on random 2x2, 3x3, 2->3 and 3->2 channels).
* `kraus_from_choi` assumes `J` is (numerically) positive semidefinite.

## Contributors

Group 2 members:

- Debashis Saikia
- V Keerthana
- Athira Chandrasekharan
- Keerthan Adiga
- Vansh Mishra
- Ankita Prasad

All members worked together on this module and contributed equally.

# oqs-starter: Group 3 — Vectorization and numerical Lindblad evolution

PH5212/PH6212 Open Quantum Systems, collaborative Python assignment.


Module: `oqs/lindblad.py`

This builds the GKLS Liouvillian as a matrix and solves the master equation

    dρ/dt = −i[H, ρ] + Σ_k γ_k ( L_k ρ L_k† − ½{L_k† L_k, ρ} )

with a fixed-step fourth-order Runge–Kutta (RK4) integrator. It is tested on pure dephasing
and spontaneous emission. Only numpy and matplotlib are used (no QuTiP, Qiskit or scipy).

## How to run

All commands are run from the repository root (the folder containing `oqs/`):

```bash
python -m pip install -r requirements.txt     # install numpy and matplotlib
python -m unittest tests.test_g3 -v           # Group 3's automated tests (6 tests)
python examples/example_g3.py                 # demonstrations, step size and positivity studies, figures
```

Figures are written to `figures/Group-3/`. No absolute paths are used anywhere.

## Files

| file | contents |
|---|---|
| `oqs/lindblad.py` | `vec`, `unvec`, `liouvillian`, `gkls_rhs`, `rk4`, `evolve` |
| `examples/example_g3.py` | 1. vec(AXB) identity, 2. Liouvillian vs direct GKLS, 3. pure dephasing, 4. spontaneous emission, 5. time step study, 6. positivity study |
| `tests/test_g3.py` | 6 `unittest` tests: the vec(AXB) identity, and the validation checks (Liouvillian vs direct GKLS, trace and Hermiticity, exact solutions, time step, positivity) |
| `figures/Group-3/` | `g3_dephasing.png`, `g3_emission.png`, `g3_timestep.png`, `g3_positivity.png` |

## Conventions

- Operators and states are `numpy.ndarray` with `dtype=complex`, and `@` is matrix multiplication.
- ħ = 1, so H and all rates γ_k are in units of 1/time. In the examples κ = Γ = 1, so time is in units of 1/κ or 1/Γ.
- The qubit basis is (|0⟩, |1⟩), with σ− = |0⟩⟨1| and σz = diag(1, −1).
- Column stacking: `vec(X)` gives the same result as `X.reshape(-1, order="F")`, and `unvec` gives the same as `v.reshape((d, d), order="F")` (they are written with loops, but the output is identical). So vec(AXB) = (Bᵀ ⊗ A) vec(X).
- The Liouvillian is

      L = −i(I ⊗ H − Hᵀ ⊗ I) + Σ_k γ_k [ L_k* ⊗ L_k − ½( I ⊗ L_k†L_k + (L_k†L_k)ᵀ ⊗ I ) ]

## Results

**Task 1: vec identity.** vec(AXB) = (Bᵀ ⊗ A) vec(X) holds for random complex 2×2 and 3×3
matrices with fixed seeds. The largest difference is ~4×10⁻¹⁵ (`example_g3.py`, section 1).

**Liouvillian vs direct GKLS evaluation.** `unvec(L @ vec(rho))` agrees with the master equation
evaluated directly with matrix products. For a random 3×3 case with three random complex jump
operators the difference is ~10⁻¹⁵ (`example_g3.py`, section 2). For the dephasing and emission
models it is checked on a random test density matrix in `test_superop_vs_direct`.

**Pure dephasing** (H = 0, L = σz, γ = κ/2, start |+⟩⟨+|): the coherence follows ½e^(−κt) to within
1.6×10⁻¹¹ at κdt = 0.01. The populations stay at ½. The smallest eigenvalue rises from 0 to ½ as the
state becomes maximally mixed (`figures/Group-3/g3_dephasing.png`).

**Spontaneous emission** (H = 0, L = σ−, γ = Γ, start |1⟩⟨1|): ρ11 = e^(−Γt) and ρ00 = 1 − e^(−Γt) are
reproduced to within 3.1×10⁻¹¹ at Γdt = 0.01 (`figures/Group-3/g3_emission.png`).

**Trace and Hermiticity** stay at machine precision for the whole run: max |Tr ρ − 1| ≈ 10⁻¹⁶, and
max |ρ − ρ†| = 0 (`example_g3.py` sections 3–4; checked at every time step in `test_trace_and_hermiticity`).

## Physics discussion

- **Pure dephasing.** σz ρ σz flips the sign of the off-diagonal elements and leaves the diagonal alone, so
  dρ01/dt = γ(−ρ01 − ρ01) = −2γ ρ01. With γ = κ/2 the coherence decays as e^(−κt). The populations do
  not change. The state tends to I/2: phase information is lost but no energy is exchanged.
- **Spontaneous emission.** The jump term moves population from |1⟩ to |0⟩: dρ11/dt = −Γρ11 and
  dρ00/dt = +Γρ11. The coherences decay at Γ/2 (T2 = 2T1 for pure radiative decay). The ground state
  |0⟩⟨0| is the steady state. In the emission figure the smallest eigenvalue goes 0 → ½ → 0: the state
  starts pure (|1⟩), is maximally mixed at Γt = ln 2, and ends pure again (|0⟩).
- Both are Markovian (GKLS semigroup) dynamics, so the decay is monotonic with no revivals. This is
  different from the finite environment of Group 4.

## Numerical accuracy and limitations

**Step size.** Worst error over 0 ≤ t ≤ 10 (`example_g3.py` section 5, `figures/Group-3/g3_timestep.png`):

| dt | dephasing | emission | observed order |
|---|---|---|---|
| 0.5 | 1.5e-4 | 2.9e-4 | |
| 0.1 | 1.7e-7 | 3.3e-7 | 4.14 |
| 0.05 | 1.0e-8 | 2.0e-8 | 4.06 |
| 0.025 | 6.1e-10 | 1.2e-9 | 4.03 |
| 0.01 | 1.6e-11 | 3.1e-11 | 4.01 |

The error scales as dt⁴, as expected for RK4. dt = 0.025 is enough for errors below 10⁻⁸. We use
dt = 0.01 (in units of 1/rate), which gives errors around 3×10⁻¹¹.

**Positivity** (`example_g3.py` section 6, `figures/Group-3/g3_positivity.png`). RK4 does not
guarantee positivity. Each step multiplies an eigenmode of L (eigenvalue λ) by
R(z) = 1 + z + z²/2 + z³/6 + z⁴/24, with z = λ dt.

| | positivity lost at dt ≥ | RK4 unstable at dt ≥ |
|---|---|---|
| dephasing | 2.79 | 2.79 |
| emission | 2.79 | 2.79 |

- The eigenvalues of L are real here (0, −½, −1 in units of the rate), and R(z) > 0 for real
  negative z. So the decaying parts only shrink by a positive factor, and nothing changes sign until
  |R| > 1 at dt ≈ 2.785. Past that point they grow:
  - emission: ρ11 grows past 1, so ρ00 = 1 − ρ11 < 0
  - dephasing: |ρ01| grows past ½, so the eigenvalue ½ − |ρ01| < 0
- The trace stays exactly 1 (~10⁻¹⁶) even when the smallest eigenvalue is −23. RK4 conserves the
  trace for any dt, so a trace check cannot detect a bad step size. The eigenvalues must be checked.
- At dt = 2 the state is still positive but very inaccurate: one step gives R(−2) = 0.33 instead of
  e^(−2) = 0.14.
- At dt = 0.01 there are no violations.
- Negative eigenvalues are reported and never clipped. If one appears, the fix is a smaller dt.

**Limitations**
- Fixed-step RK4: no error control, and positivity is not guaranteed for large steps.
- L is a dense d² × d² matrix, so each step costs O(d⁴). That is fine for qubits and small systems, but not for large ones.
- `vec` prints a warning for non-square matrices (they are still vectorized correctly).
- Both required test cases have H = 0 and real jump operators, so the tests don't exercise the
  Hamiltonian part of L, and they can't tell L* ⊗ L from L ⊗ L*. Section 2 of `example_g3.py`
  (random Hermitian H and random complex jump operators) covers this: it
  agrees with the direct formula to ~10⁻¹⁵.

## Contributors (Group 3)

| member | contribution |
|---|---|
| Arjun | `vec`, `unvec`, `liouvillian`, the vec(AXB) identity check, the direct-GKLS checker (`gkls_rhs`) |
| Gayatri | `rk4`, `evolve` |
| Harshita | pure dephasing (`example_g3.py` section 3) |
| Aysha | spontaneous emission (`example_g3.py` section 4) |
| Samarth | validation: superoperator check, trace/Hermiticity, time step study, positivity study (tests and `example_g3.py` sections 5–6) |
| Praveen | compiled the code into the final package, README |


# oqs-starter: Group 4 — Microscopic system–environment model and reduced dynamics

PH5212/PH6212 Open Quantum Systems, collaborative Python assignment.
Module: `oqs/dilation.py`.

A qubit system S is coupled to a qubit environment E through H_SE = g σz ⊗ σz, with ρ_S(0) = ρ_E = |+⟩⟨+|.
The reduced dynamics of S is obtained in two independent ways, which agree to machine precision:

- **(a) Joint unitary + partial trace:** ρ_S(t) = Tr_E[ U(t) (ρ_S(0) ⊗ ρ_E) U(t)† ], with U(t) = e^(−iHt) from the spectral decomposition.
- **(b) Kraus operators:** K_j(t) = ⟨j|_E U(t) |+⟩_E, giving ρ_S(t) = Σ_j K_j ρ_S(0) K_j†.

Only `numpy` and `matplotlib` are used (no QuTiP, Qiskit or scipy).

## Folder layout

```
oqs-starter/
├── oqs/
│   └── dilation.py          # Group 4 module
├── examples/
│   └── example_g4.py        # demonstration with command-line parameters, saves 3 figures
├── tests/
│   └── test_g4.py           # 8 validation tests
└── figures/Group-4/
    ├── g4_default_coherence.png
    ├── g4_default_vs_gkls.png
    └── g4_default_errors.png
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

From the repository root (the folder containing `oqs/`):

```bash
python -m unittest tests.test_g4 -v      # Group 4's 8 automated tests
python examples/example_g4.py            # default parameter set; prints accuracy, saves 3 figures
python examples/example_g4.py --help     # all parameters
```

Figures are written to `figures/Group-4/g4_<tag>_*.png`. No absolute paths are used.

## Using the module (for other groups)

**Functions used from other groups.**

- Group 1 (`oqs/states.py`): `partial_trace(rho, dims, keep)`, used for route (a), with `keep=0` to keep the system.
- Group 2 (`oqs/channels.py`): `apply_kraus(rho, Ks)`, used to apply our Kraus operators in route (b).
- Group 3 (`oqs/lindblad.py`): `evolve(H, jumps, rates, rho0, times)`, used for the GKLS comparison in `example_g4.py`.

**Conventions.**

- ħ = 1. g and κ are in units of 1/time. With g = 1, time is in units of 1/g.
- Arrays have `dtype=complex`. The qubit basis is (|0⟩, |1⟩), and σz = diag(1, −1).
- Composite systems are ordered **system first**: operators on S ⊗ E are `np.kron(A_S, B_E)`, and the joint basis state |s⟩|e⟩ has index `s*dE + e`.

**Public functions (`oqs/dilation.py`).**

| Function | Input | Output |
|---|---|---|
| `unitary_from_hermitian(H, t)` | Hermitian matrix `(d,d)`, time (float) | Unitary `(d,d)`: V diag(e^(−iE_n t)) V† |
| `reduced_evolution(rhoS, rhoE, H, t)` | Density matrices `(dS,dS)` and `(dE,dE)`, joint H `(dS·dE, dS·dE)`, time | Reduced density matrix `(dS,dS)` |
| `kraus_from_unitary(U, env_ket, dS, dE)` | Joint unitary, pure environment ket `(dE,)`, dimensions | List of `dE` Kraus matrices, each `(dS,dS)` |
| `interaction_hamiltonian(g)` | Coupling (float) | g σz ⊗ σz, shape `(4,4)` |

Minimal working examples:

```python
import numpy as np
from oqs.dilation import *

plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
rho = np.outer(plus, plus.conj())
H = interaction_hamiltonian(1.0)

print(reduced_evolution(rho, rho, H, t=0.3)[0, 1], 0.5 * np.cos(0.6))   # equal

Ks = kraus_from_unitary(unitary_from_hermitian(H, 0.3), plus, 2, 2)
print(sum(K.conj().T @ K for K in Ks))                                   # identity
```

## Parameter sets for the individual demonstrations

| # | Command | What it shows |
|---|---|---|
| 1 | `python examples/example_g4.py --tag set1` | Baseline: ρ01 = ½cos 2gt, revival at t = π/2g |
| 2 | `python examples/example_g4.py --g 0.5 --tmax 12 --tag set2` | Revival time scales as 1/g (now t = π) |
| 3 | `python examples/example_g4.py --g 2 --tmax 3 --kappa 2 --tag set3` | Strong coupling, fast oscillation; GKLS comparison at κ = 2 |
| 4 | `python examples/example_g4.py --env-theta 0.6 --tag set4` | Environment not in \|+⟩: the coherence never reaches zero, and Im ρ01 ≠ 0 |
| 5 | `python examples/example_g4.py --env-theta 0 --theta 1.0 --phi 0.5 --tag set5` | Environment in \|0⟩ (eigenstate of σz): pure phase rotation, \|ρ01\| constant |
| 6 | `python examples/example_g4.py --theta 1.0 --phi 0.7 --tmax 10 --tag set6` | General system state: populations stay fixed and only the coherences evolve |

## Physics

**Unitary.** H_SE is diagonal in the basis |00⟩, |01⟩, |10⟩, |11⟩, with eigenvalue +g on {|00⟩, |11⟩} and −g on {|01⟩, |10⟩}. With projectors P± onto these two subspaces, H_SE = g(P₊ − P₋), so U(t) = e^(−igt)P₊ + e^(igt)P₋ = diag(e^(−igt), e^(igt), e^(igt), e^(−igt)).

**Partial trace.** Define the environment states |E₀(t)⟩ = (e^(−igt)|0⟩ + e^(igt)|1⟩)/√2 and |E₁(t)⟩ = (e^(igt)|0⟩ + e^(−igt)|1⟩)/√2. The joint state is then |ψ(t)⟩ = (|0⟩|E₀⟩ + |1⟩|E₁⟩)/√2. Tracing out E gives

    ρ_S(t) = ½ [[1, ⟨E₁|E₀⟩], [⟨E₀|E₁⟩, 1]],   ⟨E₁|E₀⟩ = cos 2gt,

so ρ01(t) = ρ01(0) cos 2gt. The populations never change, because H_SE commutes with σz ⊗ I: this is pure dephasing.

**Kraus operators.**

- K₀ = ⟨0|U|+⟩ = diag(e^(−igt), e^(igt))/√2 = e^(−igtσz)/√2
- K₁ = ⟨1|U|+⟩ = diag(e^(igt), e^(−igt))/√2 = e^(+igtσz)/√2

They satisfy Σ_j K_j†K_j = I. Applying them reproduces the same ρ_S(t). The channel is an equal mixture of rotations by ±2gt about z.

**Coherence and revivals.**

- |ρ01(t)| = ½|cos 2gt| first vanishes at t = π/4g. There ρ_S = I/2 is maximally mixed, while the joint S+E state is still pure: the system is mixed only because it is entangled with E, and |E₀⟩ and |E₁⟩ are then orthogonal (perfectly distinguishable).
- At t = π/2g, |ρ01| returns to ½ with the sign of the **off-diagonal** elements flipped, so ρ_S = |−⟩⟨−| is pure again.
- At t = π/g the initial state returns exactly.

The environment is a single, finite-dimensional qubit, not an infinite reservoir. The which-state information that leaks into E is stored coherently and flows back: the loss of coherence is a reversible build-up of system–environment correlations, not irreversible decay.

**Comparison with GKLS dephasing (Group 3).** The Markovian model dρ/dt = (κ/2)(σzρσz − ρ) (L = σz, γ = κ/2) gives ρ01(t) = ρ01(0)e^(−κt), with populations again unchanged. Its dynamics form a semigroup, Φ_{t+s} = Φ_t Φ_s, so the coherence factor must satisfy f(t+s) = f(t)f(s), which forces exponential decay. For the finite environment f(t) = cos 2gt, and cos 2g(t+s) ≠ cos 2gt · cos 2gs. For example, with t = s = π/8g we get f(t+s) = 0 but f(t)f(s) = ½. So the one-qubit environment does not generate a GKLS semigroup.

The two models also differ at short times: cos 2gt ≈ 1 − 2g²t² is quadratic, while e^(−κt) ≈ 1 − κt is linear. No choice of κ makes the two curves coincide. `figures/Group-4/g4_default_vs_gkls.png` compares two **physically different models**. Routes (a) and (b), by contrast, are two **equivalent descriptions** of the same model, and they agree exactly.

## Numerical accuracy and limitations

- U(t) is computed by exact diagonalization, so there is no time-stepping error. Routes (a) and (b), and the analytic cos 2gt, agree to about 2×10⁻¹⁶ (`figures/Group-4/g4_default_errors.png`), far inside the required 10⁻¹⁰.
- The GKLS curve uses Group 3's fixed-step RK4 at dt = 0.01, which matches e^(−κt) to about 10⁻¹¹.
- `kraus_from_unitary` assumes a **pure** initial environment state. `reduced_evolution` accepts any ρ_E.
- The dense joint space has dimension dS·dE, which is trivial here but grows exponentially if more environment qubits are added.

## Contributors

Group 4 members:

- Naman (coordinator: integration with Groups 1–3, validation, final package)
- Raphael Gajetan Sankey
- Sarah Ilias
- Susil Kumar Samal
- Punnya Babu
- Jasleen Walia

All members worked together on this module.


# oqs-starter: Group 5 — Driven dissipative qubit

PH5212/PH6212 Open Quantum Systems, collaborative Python assignment.

This module studies a driven two-level system with spontaneous emission and optional pure dephasing. The Group 5 contribution provides the driven-qubit Hamiltonian, its Lindblad generator, time evolution, expectation values, and steady-state calculations.

The implementation uses `numpy` and the shared `oqs.lindblad` module. No QuTiP or Qiskit is required.

## Folder layout

```text
oqs-starter/
├── README.md
├── requirements.txt
├── oqs/
│   ├── __init__.py
│   ├── driven_qubit.py       # Group 5 driven-qubit functions        
├── examples/
│   └── example_g5.py         # Demonstration and plots
├── tests/
│   └── test_g5.py            # Group 5 validation tests
└── figures/
    └── ...                   # Figures generated by the example
```

The separate `lindblad.py` file supplied by Group 3 . It defines its own vectorization, master-equation right-hand side, Liouvillian, RK4 integrator, and test models. It is not imported by `oqs/driven_qubit.py`; that module imports `liouvillian` and `evolve` from `oqs.lindblad`.

## Setup

From inside `oqs-starter/`:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Run the example from the main project folder:

```bash
python3 -m examples.example_g5
```

Run the tests:

```bash
python3 -m unittest discover -s tests -v
```

The example demonstrates the driven-qubit dynamics and the steady-state excited-state population as a function of detuning. The plots are saved by the example script.

## Conventions

- Basis: \(|0\rangle\) is the ground state and \(|1\rangle\) is the excited state.
- Pauli matrices use \(\sigma_z = \mathrm{diag}(1,-1)\).
- The lowering operator is \(\sigma_- = |0\rangle\langle 1|\), and \(\sigma_+ = \sigma_-^\dagger\).
- \(\hbar = 1\).
- All frequencies (\(\Delta,\Omega,\Gamma,\kappa\)) are measured in one frequency unit \(\omega_u\), and time is measured in \(1/\omega_u\).
- Density matrices and operators are complex NumPy arrays of shape `(2, 2)`.
- Vectorization stacks matrix columns (`order="F"`), so `vec(rho)` is consistent with the Liouvillian convention used by the integrator.

The detuning is \(\Delta = \omega_L-\omega_0\), where \(\omega_L\) is the drive frequency and \(\omega_0\) is the qubit transition frequency.

## Public API (`oqs/driven_qubit.py`)

| Function / constant | Input | Output |
|---|---|---|
| `driven_hamiltonian(detuning, rabi)` | Detuning \(\Delta\), Rabi amplitude \(\Omega\) | Rotating-frame Hamiltonian, shape `(2, 2)` |
| `driven_liouvillian(detuning, rabi, gamma, kappa=0.0)` | \(\Delta,\Omega\), emission rate \(\Gamma\), dephasing parameter \(\kappa\) | Liouvillian superoperator, shape `(4, 4)` |
| `simulate_drive(rho0, times, detuning, rabi, gamma, kappa=0.0)` | Initial state, equally spaced time array, drive and rates | Density matrices at all times, shape `(nt, 2, 2)` |
| `expectation(rho, A)` | Density matrix or time series and operator \(A\) | Real expectation value or array |
| `steady_state(L, d)` | Liouvillian `L` and Hilbert-space dimension `d` | Normalised steady-state density matrix, shape `(d, d)` |
| `steady_state_population(detuning, rabi, gamma)` | Detuning (scalar or array), Rabi amplitude and emission rate; assumes \(\kappa=0\) | Analytic steady-state excited-state population |

Constants defined in the module:

| Constant | Meaning |
|---|---|
| `SX`, `SY`, `SZ` | Pauli matrices \(\sigma_x,\sigma_y,\sigma_z\) |
| `SM` | Lowering operator \(\sigma_- = |0\rangle\langle1|\) |
| `GROUND` | Ground-state density matrix \(|0\rangle\langle0|\) |

## Example usage

```python
import numpy as np
from oqs import driven_qubit as dq

# Initial excited state |1><1|
rho0 = np.array([[0, 0], [0, 1]], dtype=complex)

# Time grid and driven-qubit parameters
times = np.linspace(0.0, 20.0, 1001)
detuning = 0.0
rabi = 1.0
gamma = 0.2
kappa = 0.0

# Evolve the density matrix
rhos = dq.simulate_drive(
    rho0, times, detuning, rabi, gamma, kappa
)

# Excited-state population and a Bloch observable
excited = np.array([[0, 0], [0, 1]], dtype=complex)
P_e = dq.expectation(rhos, excited)
sx_expectation = dq.expectation(rhos, dq.SX)

# Construct the steady state
L = dq.driven_liouvillian(detuning, rabi, gamma, kappa)
rho_ss = dq.steady_state(L, 2)

# Analytic steady-state population for kappa = 0
P_e_ss = dq.steady_state_population(detuning, rabi, gamma)
```

## Physics discussion

### Driven Hamiltonian

In the rotating frame, the driven qubit is described by

\[
H = \frac{1}{2}\left(-\Delta\sigma_z
+\Omega\sigma_+ + \Omega^*\sigma_-\right).
\]

For a real Rabi amplitude, this becomes

\[
H = \frac{1}{2}(-\Delta\sigma_z+\Omega\sigma_x).
\]

The detuning controls how far the drive is from resonance, while the Rabi amplitude controls the strength of the coherent drive. The code also permits a complex Rabi amplitude; the conjugate terms ensure that the Hamiltonian is Hermitian.

### Lindblad master equation

Spontaneous emission and pure dephasing are represented by the jump operators \(\sigma_-\) and \(\sigma_z\), respectively. The evolution is

\[
\frac{d\rho}{dt}
=-i[H,\rho]
+\Gamma\left(\sigma_-\rho\sigma_+
-\frac{1}{2}\{\sigma_+\sigma_-,\rho\}\right)
+\frac{\kappa}{2}(\sigma_z\rho\sigma_z-\rho).
\]

Here \(\Gamma\) is the spontaneous-emission rate and \(\kappa\) is the pure-dephasing rate in the convention used by this module. In the implementation, the jump list is `[SM, SZ]` and the corresponding rates are `[gamma, kappa/2]`.

- **No decay (\(\Gamma=0\)):** on resonance and for an initially ground-state qubit, the excited-state population undergoes Rabi oscillations, \(P_e(t)=\sin^2(\Omega t/2)\). The evolution is coherent rather than dissipative.
- **With spontaneous emission (\(\Gamma>0\)):** the oscillations are damped and the system approaches a steady state. For a nonzero resonant drive, the steady-state excited-state population remains below one half.
- **With pure dephasing (\(\kappa>0\)):** phase coherence is additionally suppressed. This dephasing term does not directly transfer population between the two energy levels.

### Steady-state population and power broadening

For zero pure dephasing (\(\kappa=0\)), the analytic steady-state excited-state population is

\[
P_e^{(\mathrm{ss})}
=\frac{|\Omega|^2}
{\Gamma^2+4\Delta^2+2|\Omega|^2}.
\]

This expression is maximal on resonance, \(\Delta=0\), and symmetric under \(\Delta\rightarrow-\Delta\). Increasing the drive strength broadens the detuning response (power broadening). Far from resonance, the population tends to zero.

The numerical steady state is obtained from

\[
\mathcal{L}\,\mathrm{vec}(\rho_{\mathrm{ss}})=0,
\qquad
\mathrm{Tr}(\rho_{\mathrm{ss}})=1,
\]

where \(\mathcal{L}\) is the Liouvillian. The trace condition fixes the normalisation while a least-squares solve is used to obtain the null-space solution.

### Liouvillian and time evolution

The Liouvillian converts the master equation into a linear equation for the vectorized density matrix,

\[
\frac{d}{dt}\mathrm{vec}(\rho)
=\mathcal{L}\,\mathrm{vec}(\rho).
\]

The shared `oqs.lindblad` module supplies `liouvillian()` and `evolve()`. The supplied independent validation implementation in `my_lindblad.py` also constructs the master-equation right-hand side directly and implements a fixed-step fourth-order Runge–Kutta (RK4) method. Its column-stacking convention is the same as the Group 5 module's convention.

A steady state is a zero-eigenvalue mode of the Liouvillian. When the remaining modes decay, the long-time evolution approaches that steady state. If there is no dissipation (\(\Gamma=\kappa=0\)), a unique steady state is not generally selected by the dynamics.

## Numerical accuracy and limitations

- `steady_state()` solves the Liouvillian null-space condition together with the unit-trace constraint using `numpy.linalg.lstsq`.
- `steady_state_population()` is the analytic expression for \(\kappa=0\); it should not be treated as the general steady-state formula when pure dephasing is enabled.
- `simulate_drive()` expects an equally spaced time array, as required by the RK4 evolution routine.
- The evolution is numerical and uses a finite time step. Accuracy therefore depends on the time step and the duration of the simulation.
- The independent `my_lindblad.py` implementation is useful for cross-checking vectorization, Liouvillian construction and RK4 evolution without reusing the same implementation being tested.
- The supplied source files do not specify numerical error bounds or a test count, so no such values are claimed here.

## Contributors

Group 5:

- Aman Vijay Tallur IMS23031
- Naveen S IMS22178
- Arunachalam V IMS23283
- Muhammed Al Sabith T K IMS23164
- Arya Raj IMS23056
- Ankit Priyadarshi IMS22267
- Latu Kalita PHD261028

All members worked together on this module and contributed equally.
