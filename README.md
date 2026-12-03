# oqs-starter
Building an Open Quantum Systems Python Repository
# OQS Starter — Group 1: Quantum states and entanglement

PH5212/PH6212 Open Quantum Systems 

· Group 1 (Leyana) · Module: `oqs/states.py`

Contributors: Leyana K P, Pragun Nepal, Adaith A, Pranav Guptta V, Niranjan C A, M venkadesan.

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
