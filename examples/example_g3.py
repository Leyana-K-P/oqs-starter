# example_g3.py  (group 3)
# 1. vec(AXB) = (B^T kron A) vec(X) for random 2x2 and 3x3 matrices
# 2. liouvillian on vec(rho) vs the master equation done directly
# 3. pure dephasing: H = 0, L = sigma_z, gamma = kappa/2, start |+><+|
# 4. spontaneous emission: H = 0, L = sigma_minus, gamma = Gamma, start |1><1|
# 5. time step study (error vs dt)
# 6. positivity for big time steps
# plots go in figures/Group-3/ (g3_dephasing.png, g3_emission.png, g3_timestep.png, g3_positivity.png)
# hbar = 1, kappa = Gamma = 1 so time is in units of 1/kappa or 1/Gamma. basis (|0>, |1>), sigma_minus = |0><1|
# run from the main folder:  python examples/example_g3.py

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")            # just save the figures, don't open windows
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))    # so python can find the oqs folder
FIG_DIR = ROOT / "figures" / "Group-3"
FIG_DIR.mkdir(parents=True, exist_ok=True)

from oqs.lindblad import vec, unvec, liouvillian, gkls_rhs, evolve


############################################################################
# 1. vec(AXB) = (B^T tensor A) vec(X)   (fixed seed, prints only the difference)
############################################################################
print("1. vec(AXB) = (B^T kron A) vec(X)")

rng = np.random.default_rng(42)          # fixed seed, same matrices every run

def random_complex(m, n):
    """m x n matrix with random complex entries (real and imaginary parts gaussian)"""
    return rng.normal(size=(m, n)) + 1j * rng.normal(size=(m, n))

for d in [2, 3]:
    for trial in range(3):
        A = random_complex(d, d)
        X = random_complex(d, d)
        B = random_complex(d, d)
        LHS = vec(A @ X @ B)
        RHS = np.kron(B.T, A) @ vec(X)
        print(f"   {d}x{d} trial {trial + 1}:  max |LHS - RHS| = {np.max(np.abs(LHS - RHS)):.2e}"
              f"   allclose: {np.allclose(LHS, RHS)}")


############################################################################
# 2. Liouvillian acting on vec(rho) vs direct GKLS evaluation
############################################################################
print("\n2. unvec(L @ vec(rho)) vs direct GKLS right-hand side (random 3x3 test case)")

rho = random_complex(3, 3)
rho = rho @ rho.conj().T
rho = rho / np.trace(rho)                       # test density matrix (positive, trace 1)
H = random_complex(3, 3)
H = 0.5 * (H + H.conj().T)                      # make it hermitian
jumps = [random_complex(3, 3) for _ in range(3)]
rates = [0.2, 0.5, 1.0]

rho_dot_1 = gkls_rhs(H, jumps, rates, rho)
rho_dot_2 = unvec(liouvillian(H, jumps, rates) @ vec(rho), 3)
print(f"   max |difference| = {np.max(np.abs(rho_dot_1 - rho_dot_2)):.2e}"
      f"   allclose: {np.allclose(rho_dot_1, rho_dot_2)}")


############################################################################
# 3. Pure dephasing: H = 0, L = sigma_z, gamma = kappa/2, start |+><+|
############################################################################
print("\n3. Pure dephasing")

state = np.array([1, 1], dtype=complex) / np.sqrt(2)
rho0 = np.outer(state, state.conj())   # |+><+|

sz = np.array([[1, 0],
               [0, -1]], dtype=complex)

def dephase(rates, times):
    """
    runs pure dephasing from |+><+| and prints rho01 from rk4 next to rho01(0) exp(-kappa t),
    every 50th time point. rates = [gamma] with gamma = kappa/2, times in units of 1/kappa
    """
    gamma = rates[0]
    kappa = 2 * gamma
    H = np.zeros((2, 2), dtype=complex)
    jumps = [sz]
    _, rk4_rhos = evolve(H=H, jumps=jumps, rates=rates, rho0=rho0, times=times)   #evolution using RK4

    for i, t in enumerate(times):
        if i % 50 == 0:                                                           # print every 50th point
            direct = rho0[0, 1] * np.exp(-kappa * t)  #directly from the evolution formula
            rk4_val = rk4_rhos[i, 0, 1]
            print(f"   t={t:.2f}  direct={direct.real:.8f}  RK4={rk4_val.real:.8f}  |diff|={abs(direct - rk4_val):.2e}")


kappa = 1.0
gamma = kappa/2
t_max = 5
N = 501                   # number of time points -> dt = 0.01/kappa
times = np.linspace(0, t_max/kappa, N)

H = np.zeros((2, 2), dtype=complex)
jumps = [sz]
rates = [gamma]

dephase(rates, times)

_, rhos = evolve(H=H, jumps=jumps, rates=rates, rho0=rho0, times=times)

pop0  = rhos[:, 0, 0].real                      # populations
pop1  = rhos[:, 1, 1].real
coh   = np.abs(rhos[:, 0, 1])                   # coherence
trace = np.array([np.trace(r).real for r in rhos])
lam_min = np.array([np.linalg.eigvalsh((r + r.conj().T) / 2)[0] for r in rhos])   # smallest eigenvalue

coh_ana = 0.5 * np.exp(-kappa * times)
lam_ana = 0.5 - coh_ana

print(f"   max |coherence - exact| = {np.max(np.abs(coh - coh_ana)):.2e}")
print(f"   max |Tr rho - 1|        = {np.max(np.abs(trace - 1)):.2e}")
print(f"   smallest eigenvalue     = {lam_min.min():.2e}")

fig, ax = plt.subplots(2, 2, figsize=(10, 7))

ax[0, 0].plot(times, pop0, label=r"$\rho_{00}$")
ax[0, 0].plot(times, pop1, '--', label=r"$\rho_{11}$")
ax[0, 0].set_title("Populations"); ax[0, 0].set_ylabel("population"); ax[0, 0].legend()

ax[0, 1].plot(times, coh, label="RK4")
ax[0, 1].plot(times, coh_ana, 'k--', label=r"$0.5\,e^{-\kappa t}$")
ax[0, 1].set_title(r"Coherence $|\rho_{01}|$"); ax[0, 1].set_ylabel(r"$|\rho_{01}|$"); ax[0, 1].legend()

ax[1, 0].plot(times, trace)
ax[1, 0].set_ylim(0.99, 1.01)
ax[1, 0].set_title("Trace"); ax[1, 0].set_ylabel(r"Tr $\rho$")

ax[1, 1].plot(times, lam_min, label="RK4")
ax[1, 1].plot(times, lam_ana, 'k--', label=r"$0.5(1-e^{-\kappa t})$")
ax[1, 1].set_title("Smallest eigenvalue"); ax[1, 1].set_ylabel("smallest eigenvalue"); ax[1, 1].legend()

for a in ax.flat:
    a.set_xlabel(r"$\kappa t$")
fig.suptitle(r"Pure dephasing: $H=0$, $L=\sigma_z$, $\gamma=\kappa/2$, $\rho(0)=|+\rangle\langle+|$, $\kappa\,dt=0.01$")
plt.tight_layout()
plt.savefig(FIG_DIR / "g3_dephasing.png", dpi=150)
plt.close()


############################################################################
# 4. Spontaneous emission: H = 0, L = sigma-, gamma = Gamma, start |1><1|
############################################################################
print("\n4. Spontaneous emission")

sm   = np.array([[0, 1], [0, 0]], dtype=complex)  # |0><1|
rho0 = np.array([[0, 0], [0, 1]], dtype=complex)  # |1><1|
H    = np.zeros((2, 2), dtype=complex)

Gamma = 1.0
times = np.linspace(0, 5/Gamma, 501)  # dt = 0.01/Gamma

_, rhos = evolve(H, [sm], [Gamma], rho0, times)

rho11_num = rhos[:, 1, 1].real #numerical
rho00_num = rhos[:, 0, 0].real
rho11_ex  = np.exp(-Gamma * times) #exact
rho00_ex  = 1 - np.exp(-Gamma * times)

#validation for emission
tr   = np.array([np.trace(r) for r in rhos])
lam  = np.array([np.linalg.eigvalsh((r + r.conj().T)/2)[0] for r in rhos]) #returns the smallest eigenvalue of the Hermitian part of rho
herm = max(np.abs(r - r.conj().T).max() for r in rhos)

# plot
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].plot(times, rho11_num, label=r"$\rho_{11}$ RK4")
ax[0].plot(times, rho00_num, label=r"$\rho_{00}$ RK4")
ax[0].plot(times, rho11_ex, 'k--', lw=1, label="exact")
ax[0].plot(times, rho00_ex, 'k--', lw=1)
ax[0].set_xlabel(r"$\Gamma t$"); ax[0].set_ylabel("population")
ax[0].set_title("Spontaneous emission"); ax[0].legend()

ax[1].semilogy(times, np.abs(rho11_num - rho11_ex) + 1e-18, label=r"$\rho_{11}$")
ax[1].semilogy(times, np.abs(rho00_num - rho00_ex) + 1e-18, label=r"$\rho_{00}$")
ax[1].set_xlabel(r"$\Gamma t$"); ax[1].set_ylabel("|RK4 - exact|")
ax[1].set_title(r"Absolute error ($\Gamma\,dt = 0.01$)"); ax[1].legend()

ax[2].plot(times, tr.real, label=r"Tr $\rho$")
ax[2].plot(times, lam, label="smallest eigenvalue")
ax[2].set_xlabel(r"$\Gamma t$"); ax[2].set_ylabel("value")
ax[2].set_title("Trace and smallest eigenvalue"); ax[2].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "g3_emission.png", dpi=150)
plt.close()

print("   max |Tr rho - 1|       =", np.abs(tr - 1).max())
print("   max |rho - rho^dag|    =", herm)
print("   min eigenvalue of rho  =", lam.min())

#does the step size matter?
print("\n   dt*Gamma   max error")
for N in [11, 51, 101, 501]:
    t = np.linspace(0, 5/Gamma, N)
    rr = evolve(H, [sm], [Gamma], rho0, t)[1]
    print(f"   {t[1]*Gamma:7.3f}   {np.abs(rr[:,1,1].real - np.exp(-Gamma*t)).max():.2e}")

# what happens if dt is too big
print("\n   Gamma*dt   min eigenvalue")
for gdt in [0.5, 2.0, 2.8, 3.0]:
    t = np.arange(0, 30/Gamma, gdt/Gamma)
    rr = evolve(H, [sm], [Gamma], rho0, t)[1]
    print(f"   {gdt:7.2f}   {min(np.linalg.eigvalsh((r + r.conj().T)/2)[0] for r in rr):.2e}")

"""
with dt = 0.01/Gamma, RK4 reproduces the spontaneous emission solution to about 3e-11 while keeping trace and Hermiticity to machine precision and positivity intact.
Positivity is only lost for Gamma*dt above about 2.785.
For this decay RK4 multiplies rho11 by R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24 each step, with z = -Gamma*dt.
|R| exceeds 1 when Gamma*dt > about 2.785. so rho11 grows.
so rho00 = 1 - rho11 becomes negative.
"""

############################################################################
# 5. time step study
# run both models with different dt and take the worst error over 0 < t < 10.
# rk4 should be 4th order: halving dt should make the error 16 times smaller
############################################################################
print("\n5. Time step study: worst error over 0 < t < 10")


def make_times(t_end, dt):
    """evenly spaced times 0, dt, 2dt, ..., t_end (units of 1/rate)"""
    n = int(round(t_end / dt))
    return np.linspace(0, n * dt, n + 1)


def exact_rho(name, t):
    """
    exact rho(t) for the two cases (rates = 1), (2,2) matrix in the (|0>, |1>) basis
      dephasing: rho00 = rho11 = 1/2, rho01 = rho10 = exp(-t)/2
      emission : rho11 = exp(-t), rho00 = 1 - exp(-t)
    """
    if name == "dephasing":
        c = 0.5 * np.exp(-t)
        return np.array([[0.5, c], [c, 0.5]], dtype=complex)
    if name == "emission":
        p = np.exp(-t)
        return np.array([[1 - p, 0], [0, p]], dtype=complex)


def min_eig(rho):
    """smallest eigenvalue of rho (hermitian part, so eigvalsh works). not clipped"""
    herm = 0.5 * (rho + rho.conj().T)
    return np.linalg.eigvalsh(herm)[0]


# the two cases, each is (ham, jumps, rates, rho0). kappa = gamma = 1
zero = np.zeros((2, 2), dtype=complex)
models = {}
models["dephasing"] = (zero, [sz], [0.5], np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex))
models["emission"] = (zero, [sm], [1.0], np.array([[0, 0], [0, 1]], dtype=complex))

t_end = 10
dts = [0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005]

errs = {}
for name, (ham, jumps, rates, rho0) in models.items():
    errs[name] = []
    for dt in dts:
        times = make_times(t_end, dt)
        _, rhos = evolve(ham, jumps, rates, rho0, times)
        worst = 0
        for n in range(len(times)):
            worst = max(worst, np.max(np.abs(rhos[n] - exact_rho(name, times[n]))))
        errs[name].append(worst)

print("   dt       dephasing   emission    order (deph, emis)")
for i in range(len(dts)):
    line = f"   {dts[i]:<8} {errs['dephasing'][i]:.2e}    {errs['emission'][i]:.2e}"
    if i > 0:
        # order p from err ~ dt^p using two neighbouring dt
        p1 = np.log(errs["dephasing"][i - 1] / errs["dephasing"][i]) / np.log(dts[i - 1] / dts[i])
        p2 = np.log(errs["emission"][i - 1] / errs["emission"][i]) / np.log(dts[i - 1] / dts[i])
        line += f"    {p1:.2f}, {p2:.2f}"
    print(line)

plt.figure()
plt.loglog(dts, errs["dephasing"], "o-", label="dephasing")
plt.loglog(dts, errs["emission"], "s-", label="emission")
plt.loglog(dts, [errs["emission"][0] * (dt / dts[0])**4 for dt in dts], "k--", label="dt^4")
plt.xlabel("dt  [1/rate]")
plt.ylabel("max error")
plt.title("RK4 error vs time step")
plt.legend()
plt.savefig(FIG_DIR / "g3_timestep.png", dpi=120)
plt.close()


############################################################################
# 6. positivity for big time steps
# rk4 doesn't guarantee rho stays positive if dt is too big. take big steps on
# purpose and look at the smallest eigenvalue of rho(t). nothing is clipped.
# one rk4 step multiplies each eigenmode of the liouvillian (eigenvalue lam) by
# R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24, z = lam*dt. if |R| > 1 the mode grows -> unstable
############################################################################
print("\n6. Positivity for big time steps (no clipping)")


def rk4_factor(z):
    """what one rk4 step multiplies a mode exp(lam t) by, z = lam * dt"""
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


def is_unstable(liou, dt):
    """True if |R(lam*dt)| > 1 for any non-zero eigenvalue lam of the (d*d, d*d) liouvillian"""
    lams = np.linalg.eigvals(liou)
    for lam in lams:
        if abs(lam) > 1e-10 and abs(rk4_factor(lam * dt)) > 1 + 1e-10:
            return True
    return False


def run(name, dt, t_end=30):
    """
    runs one model with step dt (units of 1/rate) up to t_end.
    returns times, smallest eigenvalue of rho at each time (not clipped), worst |Tr rho - 1|
    """
    ham, jumps, rates, rho0 = models[name]
    times = make_times(t_end, dt)
    _, rhos = evolve(ham, jumps, rates, rho0, times)
    eigs = np.zeros(len(times))
    tr_err = 0
    for n in range(len(times)):
        eigs[n] = min_eig(rhos[n])
        tr_err = max(tr_err, abs(np.trace(rhos[n]) - 1))
    return times, eigs, tr_err


# scan dt and find where positivity is lost and where rk4 becomes unstable
print("   model        positivity lost at dt   unstable at dt")
for name in models:
    ham, jumps, rates, rho0 = models[name]
    liou = liouvillian(ham, jumps, rates)
    dt_neg = None
    dt_unstable = None
    for dt in np.arange(0.05, 3.2, 0.01):
        dt = round(dt, 2)
        times, eigs, tr_err = run(name, dt)
        if dt_neg is None and eigs.min() < -1e-12:
            dt_neg = dt
        if dt_unstable is None and is_unstable(liou, dt):
            dt_unstable = dt
        if dt_neg is not None and dt_unstable is not None:
            break
    print(f"   {name:<12} {dt_neg:<23} {dt_unstable}")

# a few runs in detail
print()
print("   model        dt     min eigenvalue   max|Tr-1|   unstable?")
for name in models:
    ham, jumps, rates, rho0 = models[name]
    liou = liouvillian(ham, jumps, rates)
    for dt in [0.5, 2.0, 2.8, 3.0]:
        times, eigs, tr_err = run(name, dt)
        print(f"   {name:<12} {dt:<6} {eigs.min():<16.3e} {tr_err:.1e}     {is_unstable(liou, dt)}")

# the dt we actually use
print()
for name in models:
    times, eigs, tr_err = run(name, 0.01)
    print(f"   dt = 0.01, {name}: min eigenvalue = {eigs.min():.2e}")

# plot: smallest eigenvalue vs time
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for dt in [0.5, 2.0, 2.8]:
    times, eigs, tr_err = run("dephasing", dt)
    axes[0].plot(times, eigs, ".-", label=f"dt = {dt}")
    times, eigs, tr_err = run("emission", dt)
    axes[1].plot(times, eigs, ".-", label=f"dt = {dt}")
axes[0].set_title("dephasing")
axes[1].set_title("emission")
for ax in axes:
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylim(-0.3, 0.6)
    ax.set_xlabel("t  [1/rate]")
    ax.set_ylabel("smallest eigenvalue of rho")
    ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "g3_positivity.png", dpi=120)
plt.close()

print(f"\nfigures saved in figures/{FIG_DIR.name}/: g3_dephasing.png, g3_emission.png, g3_timestep.png, g3_positivity.png")
