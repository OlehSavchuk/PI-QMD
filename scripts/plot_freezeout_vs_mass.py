import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation')
from plot_style import apply_oleh_style, style_square_ax

DATA_DIR = '/Users/olehsavchuk/Documents/SWE/PI-QMD/data'
OUT_PATHS = [
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/cluster_freezeout_vs_mass.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/figures/cluster_freezeout_vs_mass.pdf',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig6_freezeout_vs_mass.png',
    '/Users/olehsavchuk/Documents/SWE/PI-QMD/paper_deuteron_formation/figs/fig6_freezeout_vs_mass.pdf',
    '/Users/olehsavchuk/.gemini/antigravity/brain/ecbad0a2-1260-4a79-9a07-0e81eb271170/cluster_freezeout_vs_mass.png',
]

def extract_stats(csv_path):
    d = np.genfromtxt(csv_path, delimiter=',', names=True)
    masks = [
        d['species'] == 1,                                 # p (A=1)
        d['species'] == 10,                                # d (A=2)
        (d['species'] == 11) | (d['species'] == 12),       # t + 3He (A=3)
        d['species'] == 13,                                # 4He (A=4)
    ]
    t_prim_m, t_prim_e = [], []
    t_all_med = []
    rho_m, rho_e = [], []
    for m in masks:
        sp = d[m & (d['from_res'] == 0)]
        sa = d[m]
        t_prim_m.append(np.mean(sp['t_fo']))
        t_prim_e.append(np.std(sp['t_fo']) / np.sqrt(len(sp)))
        t_all_med.append(np.median(sa['t_fo']))
        rho_m.append(np.mean(sp['rho_fo']))
        rho_e.append(np.std(sp['rho_fo']) / np.sqrt(len(sp)))
    return (np.array(t_prim_m), np.array(t_prim_e),
            np.array(t_all_med), np.array(rho_m), np.array(rho_e))

def main():
    apply_oleh_style()
    ca_tp, ca_te, ca_tmed, ca_rm, ca_re = extract_stats(os.path.join(DATA_DIR, 'freezeout_caca400.csv'))
    au_tp, au_te, au_tmed, au_rm, au_re = extract_stats(os.path.join(DATA_DIR, 'freezeout_auau400.csv'))

    A = np.array([1, 2, 3, 4])
    x_labels = [r'$p\;(A=1)$', r'$d\;(A=2)$', r'$t/{}^{3}\mathrm{He}\;(A=3)$', r'$^{4}\mathrm{He}\;(A=4)$']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    # Panel (a): Freeze-out / emission time t_FO vs cluster mass A
    ax1.errorbar(A, au_tp, yerr=au_te, fmt='o-', color='#059669', lw=2.3, ms=6.2, capsize=3.5,
                 label=r'$^{197}$Au+$^{197}$Au primary $2\to 1$ $\langle t_{\mathrm{FO}}\rangle$')
    ax1.plot(A, au_tmed, 's--', color='#10b981', lw=1.8, ms=5.4,
             label=r'$^{197}$Au+$^{197}$Au median $t_{\mathrm{FO}}$ (with $A^*$ decay)')
    ax1.errorbar(A, ca_tp, yerr=ca_te, fmt='^-', color='#2563eb', lw=2.2, ms=6.0, capsize=3.5,
                 label=r'$^{40}$Ca+$^{40}$Ca primary $2\to 1$ $\langle t_{\mathrm{FO}}\rangle$')
    ax1.plot(A, ca_tmed, 'D:', color='#60a5fa', lw=1.8, ms=5.0,
             label=r'$^{40}$Ca+$^{40}$Ca median $t_{\mathrm{FO}}$ (with $A^*$ decay)')
    ax1.set_xticks(A)
    ax1.set_xticklabels(x_labels)
    ax1.set_xlim(0.65, 4.35)
    ax1.set_ylim(15.0, 88.0)
    ax1.set_xlabel(r'Cluster mass number $A$')
    ax1.set_ylabel(r'Freeze-out / emission time $t_{\mathrm{FO}}$ [fm/$c$]')
    ax1.set_title(r'(a) Sequential freeze-out time vs. mass $A$ ($400\,A$ MeV)')
    ax1.legend(loc='upper left', fontsize=7.6)
    style_square_ax(ax1)

    # Panel (b): Local baryon density rho_FO / n_0 at primary reaction freeze-out + vacuum free-streaming floor
    ax2.axhspan(0.0, 0.05, color='#ede9fe', alpha=0.55, label=r'Free-streaming regime ($\gamma_{\mathrm{cat}}\tau_{\mathrm{exp}} \ll 1$)')
    ax2.errorbar(A - 0.04, au_rm, yerr=au_re, fmt='o-', color='#059669', lw=2.3, ms=6.2, capsize=3.5,
                 label=r'$^{197}$Au+$^{197}$Au $\langle\rho_{\mathrm{FO}}\rangle / n_0$ ($b=2$ fm)')
    ax2.errorbar(A + 0.04, ca_rm, yerr=ca_re, fmt='^-', color='#2563eb', lw=2.2, ms=6.0, capsize=3.5,
                 label=r'$^{40}$Ca+$^{40}$Ca $\langle\rho_{\mathrm{FO}}\rangle / n_0$ ($b=1.8$ fm)')
    # Analytic 2<->1 chemical shut-off floor (where K(rho) drops below 5% of peak):
    A_cl = np.array([2, 3, 4])
    rho_shutoff = np.array([0.027, 0.051, 0.123])
    ax2.plot(A_cl, rho_shutoff, 'v--', color='#7c3aed', lw=1.8, ms=5.6,
             label=r'$2\leftrightarrow 1$ chemical shut-off threshold')
    ax2.set_xticks(A)
    ax2.set_xticklabels(x_labels)
    ax2.set_xlim(0.65, 4.35)
    ax2.set_ylim(0.0, 0.62)
    ax2.set_xlabel(r'Cluster mass number $A$')
    ax2.set_ylabel(r'Local baryon density $\rho_B / n_0$')
    ax2.set_title(r'(b) Creation density & chemical shut-off vs. mass $A$')
    ax2.legend(loc='upper right', fontsize=7.6)
    style_square_ax(ax2)

    fig.tight_layout()
    for p in OUT_PATHS:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fig.savefig(p, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print('Saved cluster_freezeout_vs_mass figure successfully.')

if __name__ == '__main__':
    main()
