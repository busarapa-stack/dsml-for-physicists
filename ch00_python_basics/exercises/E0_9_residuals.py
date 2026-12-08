"""E0.9  Residual plots: the right model (T^2 vs L) and a wrong one (T vs L)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
data = np.loadtxt(HERE / "data" / "pendulum.csv", delimiter=",", comments="#")
L_all, t10_all = data[:, 0], data[:, 2]
L = np.unique(L_all)
T = np.array([np.mean(t10_all[L_all == x]) / 10 for x in L])
se_T = np.array([np.std(t10_all[L_all == x] / 10, ddof=1) / np.sqrt(np.sum(L_all == x))
                 for x in L])                        # standard error of each mean
se_T2 = 2 * T * se_T                                 # propagated to T^2

# (a) the physical model: T^2 is a straight line in L
slope, intercept = np.polyfit(L, T**2, 1)
res_a = T**2 - (slope * L + intercept)
# (b) a wrong model: T itself as a straight line in L
m, c = np.polyfit(L, T, 1)
res_b = T - (m * L + c)

print("L [m]               :", L)
print("se of T^2 [s^2]     :", np.round(se_T2, 4))
print("(a) residual [s^2]  :", np.round(res_a, 4))
print("(a) residual / se   :", np.round(res_a / se_T2, 2))
print("(b) residual [s]    :", np.round(res_b, 4))
print("(b) residual / se   :", np.round(res_b / se_T, 2))

fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
ax[0].errorbar(L, res_a, yerr=se_T2, fmt="o", capsize=3)
ax[0].axhline(0, color="gray", lw=1)
ax[0].set_xlabel("length L [m]")
ax[0].set_ylabel("residual of T$^2$ [s$^2$]")
ax[0].set_title("(a) fit T$^2$ = aL + b")
ax[1].errorbar(L, res_b, yerr=se_T, fmt="o", capsize=3)
ax[1].axhline(0, color="gray", lw=1)
ax[1].set_xlabel("length L [m]")
ax[1].set_ylabel("residual of T [s]")
ax[1].set_title("(b) fit T = aL + b")
fig.tight_layout()
fig.savefig(OUT / "E0_9_residuals.png", dpi=150)
