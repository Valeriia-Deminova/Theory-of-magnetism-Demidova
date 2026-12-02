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

def phase_values(T):
    aP_, aM_ = alphas(T)
    res = {}
    res['ПФ'] = (0.0, 0.0)
    P2 = -aP_ / bP
    res['СЭФ'] = (P2 if P2 > 0 else np.nan, 0.0)
    M2 = -aM_ / bM
    res['МФ'] = (0.0, M2 if M2 > 0 else np.nan)
    P2m = (aM_ * k - aP_ * bM) / D
    M2m = (aP_ * k - bP * aM_) / D
    res['МФФ'] = (P2m if P2m > 0 else np.nan,
                  M2m if M2m > 0 else np.nan)
    return res

def is_stable(name, P2, M2, T):
    if np.isnan(P2) or np.isnan(M2):
        return False
    aP_, aM_ = alphas(T)
    if name == 'ПФ':
        return (aP_ > 0) and (aM_ > 0)
    if name == 'СЭФ':
        return (aP_ < 0) and (aM_ - k * aP_ / bP > 0)
    if name == 'МФ':
        return (aM_ < 0) and (aP_ - k * aM_ / bM > 0)
    if name == 'МФФ':
        return (P2 > 0) and (M2 > 0) and (D > 0)
    return False

def stable_phase(T):
    vals = phase_values(T)
    for name in ['МФФ', 'СЭФ', 'МФ', 'ПФ']:
        P2, M2 = vals[name]
        if is_stable(name, P2, M2, T):
            return P2, M2, name
    return 0.0, 0.0, 'ПФ'

Ts = np.arange(0.0, 350.0 + 0.5, 0.5)
Pz = np.zeros_like(Ts)
Mz = np.zeros_like(Ts)

for i, T in enumerate(Ts):
    P2, M2, name = stable_phase(T)
    Pz[i] = np.sqrt(P2) if P2 > 0 else 0.0
    Mz[i] = np.sqrt(M2) if M2 > 0 else 0.0

Pz_uC = Pz / 3000.0


T_NC = (aM * TN * bP - k * aP * TC) / (aM * bP - k * aP)
T_CN = (aP * TC * bM - k * aM * TN) / (aP * bM - k * aM)


fig, ax1 = plt.subplots(figsize=(10, 6))


line1, = ax1.plot(Ts, Pz_uC, color='g', lw=2, label=r'$P_z(T)$')
ax1.set_xlabel('T, K', fontsize=15)
ax1.tick_params(axis='x', labelsize=13)
ax1.set_ylabel(r'$P_z$, мкКл/см$^2$', color='black', fontsize=15, labelpad=10)
ax1.tick_params(axis='y', labelcolor='black', labelsize=13)
ax1.set_xlim(0, 350)
ax1.set_ylim(-0.05, 0.75)

ax2 = ax1.twinx()
line2, = ax2.plot(Ts, Mz, color='m', lw=2, label=r'$M_z(T)$')
ax2.set_ylabel(r'$M_z$, Гс', color='black', fontsize=15, labelpad=10)
ax2.tick_params(axis='y', labelcolor='black', labelsize=13)
ax2.set_ylim(-0.5, 7.5)


vline_TC = ax1.axvline(TC, color='royalblue', ls='--', lw=2, alpha=1, label=r'$T_C = 300$ K')
vline_TN = ax1.axvline(TN, color='crimson', ls='--', lw=2, alpha=1, label=r'$T_N = 280$ K')
vline_TNC = ax1.axvline(T_NC, color='black', ls='--', lw=2, alpha=1, label=r'$\tilde{T}_{NC} = 285$ K')
vline_TCN = ax1.axvline(T_CN, color='green', ls='--', lw=2, alpha=1, label=r'$\tilde{T}_{CN} = 296.7$ K')

ax1.set_title('Параметры порядка мультиферроика: $P_z(T)$ и $M_z(T)$', fontsize=13)

lines = [line1, line2, vline_TC, vline_TN, vline_TNC, vline_TCN]
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='lower left', bbox_to_anchor=(0.02, 0.02),
           fontsize=15, framealpha=0.9, ncol=2)

ax1.grid(alpha=0.4, linestyle='-')
plt.tight_layout()
plt.show()