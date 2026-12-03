import numpy as np
import matplotlib.pyplot as plt

from oqs.driven_qubit import (
    SX, SY, SZ, GROUND,
    simulate_drive,
    expectation,
    driven_liouvillian,
    steady_state,
    steady_state_population
)

# Question 3

rabi = 2.0
detuning = 0.0
times = np.arange(0, 15, 0.01)

fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)

for ax, gamma in zip(axes, [0.0, 0.5]):
    rhos = simulate_drive(GROUND, times, detuning, rabi, gamma)

    ax.plot(times, rhos[:, 1, 1].real, label="$P_e$")
    ax.plot(times, expectation(rhos, SX), label=r"$\langle\sigma_x\rangle$")
    ax.plot(times, expectation(rhos, SY), label=r"$\langle\sigma_y\rangle$")
    ax.plot(times, expectation(rhos, SZ), label=r"$\langle\sigma_z\rangle$")

    ax.set_title(f"Gamma = {gamma}")
    ax.set_ylabel("population / expectation value")
    ax.legend()

axes[1].set_xlabel(r"time $t$ (units of $1/\omega_u$)")
plt.tight_layout()
plt.savefig("figures/fig1_dynamics.png", dpi=150)
plt.show()

# Questions 4 and 5

rabi = 1.0
gamma = 1.0
deltas = np.linspace(-5, 5, 21)
times = np.arange(0, 40, 0.02)

p_long = []
p_direct = []

for delta in deltas:
    rhos = simulate_drive(GROUND, times, delta, rabi, gamma)
    p_long.append(rhos[-1, 1, 1].real)

    L = driven_liouvillian(delta, rabi, gamma)
    rho_ss = steady_state(L, 2)
    p_direct.append(rho_ss[1, 1].real)

fine = np.linspace(-5, 5, 400)

plt.figure(figsize=(7, 4))
plt.plot(fine, steady_state_population(fine, rabi, gamma), label="analytic")
plt.plot(deltas, p_long, "o", label="time evolution")
plt.plot(deltas, p_direct, "x", label="steady state")

plt.xlabel(r"detuning $\Delta$ (units of $\omega_u$)")
plt.ylabel(r"steady-state population $P_e$")
plt.legend()
plt.tight_layout()
plt.savefig("figures/fig2_detuning.png", dpi=150)
plt.show()
