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
