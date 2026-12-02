import numpy as np
import matplotlib.pyplot as plt


TC = 300.0
TN = 280.0
aP = 5e-4
bP = 5e-8
aM = 30.0
bM = 300.0
k  = -1e-3

D = bP * bM - k**2

def alphas(T):
    return aP * (T - TC), aM * (T - TN)

def stable_phase(T):

    aP_, aM_ = alphas(T)
    # МФФ
    P2m = (aM_ * k - aP_ * bM) / D
    M2m = (aP_ * k - bP * aM_) / D
    if (P2m > 0) and (M2m > 0) and (D > 0):
        return P2m, M2m, 'МФФ'
    # СЭФ
    P2 = -aP_ / bP
    if (P2 > 0) and (aM_ - k * aP_ / bP > 0):
        return P2, 0.0, 'СЭФ'
    # МФ
    M2 = -aM_ / bM
    if (M2 > 0) and (aP_ - k * aM_ / bM > 0):
        return 0.0, M2, 'МФ'
    # ПФ
    if (aP_ > 0) and (aM_ > 0):
        return 0.0, 0.0, 'ПФ'
    return 0.0, 0.0, 'ПФ'

def suscept(T):

    aP_, aM_ = alphas(T)
    P2, M2, ph = stable_phase(T)

    if ph == 'ПФ':
        chi_e = 1.0 / aP_
        chi_m = 1.0 / aM_
    elif ph == 'СЭФ':
        chi_e = 1.0 / (-2.0 * aP_)
        chi_m = 1.0 / (aM_ - k * aP_ / bP)
    elif ph == 'МФ':
        chi_e = 1.0 / (aP_ - k * aM_ / bM)
        chi_m = 1.0 / (-2.0 * aM_)
    else:  # МФФ
        chi_e = bM / (2.0 * D * P2)
        chi_m = bP / (2.0 * D * M2)
    return chi_e, chi_m, ph


Ts = np.arange(0.0, 350.0 + 0.5, 0.5)
chi_e = np.zeros_like(Ts)
chi_m = np.zeros_like(Ts)

for i, T in enumerate(Ts):
    ce, cm, _ = suscept(T)
    chi_e[i] = ce
    chi_m[i] = cm


print("Фазы по температуре:")
prev = None
for T in Ts:
    _, _, ph = stable_phase(T)
    if ph != prev:
        print(f"  T = {T:6.1f} K : {ph}")
        prev = ph
fig, ax1 = plt.subplots(figsize=(10, 6))

# chi_e
ax1.plot(Ts, np.abs(chi_e), color='g', lw=1.5, label=r'$\chi_e(T)$')
ax1.set_xlabel('T, K', fontsize=15)
ax1.set_ylabel(r'$\chi_e$, ед. СГСЭ', color='black', fontsize=15, labelpad=10)
ax1.tick_params(axis='y', labelcolor='black', labelsize=14)
ax1.tick_params(axis='x', labelsize=14)
ax1.set_xlim(0, 350)
ax1.set_yscale('log')

# chi_m
ax2 = ax1.twinx()
ax2.plot(Ts, np.abs(chi_m), color='m', lw=1.5, label=r'$\chi_m(T)$')
ax2.set_ylabel(r'$\chi_m$, ед. СГС', color='black', fontsize=15, labelpad=10)
ax2.tick_params(axis='y', labelcolor='black', labelsize=14)
ax2.set_yscale('log')


v_TC = ax1.axvline(TC, color='royalblue', ls='--', lw=2, label=r'$T_C = 300$ K')
v_TN = ax1.axvline(TN, color='crimson', ls='--', lw=2, label=r'$T_N = 280$ K')
v_TNC = ax1.axvline(285.0, color='black', ls='--', lw=2, label=r'$\tilde{T}_{NC} = 285$ K')
v_TCN = ax1.axvline(296.7, color='green', ls='--', lw=2, label=r'$\tilde{T}_{CN} = 296.7$ K')

ax1.set_title(r'Температурные зависимости $\chi_e(T)$ и $\chi_m(T)$', fontsize=14)


line1 = ax1.get_lines()[0]
line2 = ax2.get_lines()[0]
lines = [line1, line2, v_TC, v_TN, v_TNC, v_TCN]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='upper left', bbox_to_anchor=(0.02, 0.98),
           fontsize=12, framealpha=0.9, ncol=2)

ax1.grid(alpha=0.4, linestyle='-', which='both')
plt.tight_layout()
plt.show()