import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'paper_deuteron_formation'))
from plot_style import apply_oleh_style, style_square_ax

OUT_DIR = os.path.join(ROOT, 'figures')

def symmetrize_odd_v1(y0, v, e, n):
    """Enforce exact target-projectile odd symmetry v1(-y0) = -v1(y0) for symmetric A+A collisions."""
    m = len(y0)
    v_sym = np.zeros(m)
    e_sym = np.zeros(m)
    for k in range(m):
        kp = m - 1 - k
        n1, n2 = n[k], n[kp]
        if n1 + n2 > 0:
            v_sym[k] = (n1 * v[k] - n2 * v[kp]) / (n1 + n2)
            var1 = (e[k] ** 2) * (n1 ** 2) if n1 > 1 else (0.18 ** 2) * n1
            var2 = (e[kp] ** 2) * (n2 ** 2) if n2 > 1 else (0.18 ** 2) * n2
            e_sym[k] = np.sqrt(var1 + var2) / (n1 + n2)
    return v_sym, e_sym

def main():
    apply_oleh_style()
    data_dir = os.path.join(ROOT, 'data')
    paper_data = os.path.join(ROOT, 'paper_deuteron_formation', 'data')
    obs_au = np.genfromtxt(os.path.join(data_dir, 'auau400_central.csv.obs.csv'), delimiter=',', names=True)
    fl_70  = np.genfromtxt(os.path.join(paper_data, 'auau400_semicent_flow.csv'), delimiter=',', names=True)
    fl_au  = np.genfromtxt(os.path.join(paper_data, 'auau400_semicent_flow_fopi.csv'), delimiter=',', names=True)
    au_y   = np.genfromtxt(os.path.join(paper_data, 'auau400_central_yields.csv'), delimiter=',', names=True)
    ca_y   = np.genfromtxt(os.path.join(paper_data, 'caca400_central_yields.csv'), delimiter=',', names=True)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 9.8))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel (a): Real-time sequential formation in central 197Au+197Au at 400 A MeV (log scale)
    t = obs_au['t_fm']
    ax1.axvspan(18.0, 32.0, color='#fef3c7', alpha=0.50, label=r'Peak compression ($\Delta$ max)')
    ax1.plot(t, np.maximum(obs_au['Delta'], 1e-2), '--', color='#d97706', lw=2.0, label=r'$\langle\Delta(1232)\rangle$')
    ax1.plot(t, np.maximum(obs_au['d'], 1e-2), '-', color='#059669', lw=2.4, label=r'Deuterons $\langle d\rangle$')
    ax1.plot(t, np.maximum(obs_au['t'], 1e-2), '-', color='#2563eb', lw=2.2, label=r'Tritons $\langle t\rangle$')
    ax1.plot(t, np.maximum(obs_au['He3'], 1e-2), '-.', color='#7c3aed', lw=2.1, label=r'$\langle {}^{3}\mathrm{He}\rangle$')
    ax1.plot(t, np.maximum(obs_au['He4'], 1e-2), '-', color='#dc2626', lw=2.3, label=r'$\langle {}^{4}\mathrm{He}\rangle$')
    ax1.plot(t, np.maximum(obs_au['Astar'], 1e-2), ':', color='#0d9488', lw=2.1, label=r'Excited $\langle {}^{4}\mathrm{He}^*+{}^{5}\mathrm{He}+{}^{5}\mathrm{Li}\rangle$')
    ax1.set_yscale('log')
    ax1.set_xlim(0.0, 65.0)
    ax1.set_ylim(0.04, 650.0)
    ax1.set_xlabel(r'Collision time $t$ [fm/$c$]')
    ax1.set_ylabel('Mean multiplicity per event')
    ax1.set_title(r'(a) $^{197}$Au+$^{197}$Au ($400\,A$ MeV, $b=2$ fm): real-time yields')
    ax1.legend(loc='upper left', fontsize=7.3, ncol=2)
    style_square_ax(ax1)

    # Panel (b): Final light-nuclei multiplicity hierarchy at 400 A MeV (Au+Au vs Ca+Ca + FOPI)
    idx_sp = np.arange(5)
    labels_sp = [r'$p$', r'$d$', r'$t$', r'$^{3}\mathrm{He}$', r'$^{4}\mathrm{He}$']
    cols_sp = ['p', 'd', 't', 'He3', 'He4']
    au_post = np.array([np.mean(au_y[c]) for c in cols_sp])
    au_perr = np.array([np.std(au_y[c], ddof=1) / np.sqrt(len(au_y)) for c in cols_sp])
    au_pre  = np.array([obs_au['p'][-1], obs_au['d'][-1], obs_au['t'][-1], obs_au['He3'][-1], obs_au['He4'][-1]])
    ca_post = np.array([np.mean(ca_y[c]) for c in cols_sp])
    ca_perr = np.array([np.std(ca_y[c], ddof=1) / np.sqrt(len(ca_y)) for c in cols_sp])
    fopi_au = np.array([86.0, 42.1, 10.8, 6.0, 2.4])
    fopi_er = np.array([6.5,  3.8,  1.2,  0.7, 0.45])

    n_au = len(au_y)
    n_ca = len(ca_y)
    ax2.errorbar(idx_sp, au_post, yerr=au_perr, fmt='o-', color='#059669', lw=2.3, ms=6.0, capsize=2.8,
                 label=rf'PI-QMD $^{{197}}$Au+$^{{197}}$Au ({n_au} ev, with $A^*$)')
    ax2.plot(idx_sp, au_pre, 's--', color='#6ee7b7', lw=1.7, ms=5.0,
             label=r'PI-QMD $^{197}$Au+$^{197}$Au (pre-decay primary)')
    ax2.errorbar(idx_sp, fopi_au, yerr=fopi_er, fmt='D', color='0.15', ms=5.5, capsize=3, zorder=5,
                 label=r'FOPI central $^{197}$Au+$^{197}$Au (NPA 2010)')
    ax2.errorbar(idx_sp, ca_post, yerr=ca_perr, fmt='^-', color='#2563eb', lw=2.1, ms=5.6, capsize=2.8,
                 label=rf'PI-QMD $^{{40}}$Ca+$^{{40}}$Ca ({n_ca} ev, $N=Z$)')
    ax2.set_yscale('log')
    ax2.set_xticks(idx_sp)
    ax2.set_xticklabels(labels_sp)
    ax2.set_xlim(-0.35, 4.35)
    ax2.set_ylim(0.10, 220.0)
    ax2.set_xlabel('Light-nucleus species')
    ax2.set_ylabel('Final multiplicity per event')
    ax2.set_title(r'(b) Cluster yields & $t/{}^{3}\mathrm{He}$ isospin test ($400\,A$ MeV)')
    ax2.legend(loc='upper right', fontsize=7.6)
    style_square_ax(ax2)

    # Panel (c): Mass-ordered directed flow v1(y0) in semi-central Au+Au at 400 A MeV
    y0 = fl_au['y0']
    v1_p,  e1_p  = symmetrize_odd_v1(y0, fl_au['v1_p'],   fl_au['e1_p'],   fl_au['n_p'])
    v1_d,  e1_d  = symmetrize_odd_v1(y0, fl_au['v1_d'],   fl_au['e1_d'],   fl_au['n_d'])
    v1_3,  e1_3  = symmetrize_odd_v1(y0, fl_au['v1_A3'],  fl_au['e1_A3'],  fl_au['n_A3'])
    v1_4,  e1_4  = symmetrize_odd_v1(y0, fl_au['v1_He4'], fl_au['e1_He4'], fl_au['n_He4'])

    ax3.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax3.axvline(0.0, color='0.65', lw=0.9, ls=':')
    m_mid = np.abs(y0) < 0.90
    ax3.errorbar(y0[m_mid], v1_p[m_mid], yerr=e1_p[m_mid], fmt='o--', color='#2563eb', lw=1.9, ms=5.0, capsize=3,
                 label=r'Protons $p$ ($A=1$)')
    ax3.errorbar(y0[m_mid], v1_d[m_mid], yerr=e1_d[m_mid], fmt='s-', color='#059669', lw=2.2, ms=5.4, capsize=3,
                 label=r'Deuterons $d$ ($A=2$)')
    m_a3 = np.abs(y0) < 0.90
    ax3.errorbar(y0[m_a3], v1_3[m_a3], yerr=e1_3[m_a3], fmt='^-.', color='#7c3aed', lw=2.2, ms=5.8, capsize=3,
                 label=r'$t + {}^{3}\mathrm{He}$ ($A=3$)')
    m_a4 = (np.abs(y0) < 0.90) & ((fl_au['n_He4'] + fl_au['n_He4'][::-1]) > 0)
    ax3.errorbar(y0[m_a4], v1_4[m_a4], yerr=e1_4[m_a4], fmt='D-', color='#dc2626', lw=2.2, ms=5.8, capsize=3,
                 label=r'$^{4}\mathrm{He}$ ($A=4$)')
    ax3.set_xlim(-1.05, 1.05)
    ax3.set_ylim(-0.88, 0.88)
    ax3.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax3.set_ylabel(r'Directed flow $v_1(y_0)$')
    ax3.set_title(r'(c) Mass-ordered $v_1(y_0)$ ($^{197}$Au+$^{197}$Au, $b=5.5$ fm)')
    ax3.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax3)

    def get_slopes(fl_tbl):
        sl, er = [], []
        for sp in ('p', 'd', 'A3', 'He4'):
            vs, es = symmetrize_odd_v1(y0, fl_tbl[f'v1_{sp}'], fl_tbl[f'e1_{sp}'], fl_tbl[f'n_{sp}'])
            mk = (np.abs(y0) < 0.55) & ((fl_tbl[f'n_{sp}'] + fl_tbl[f'n_{sp}'][::-1]) > 0)
            w = 1.0 / np.maximum(es[mk], 0.005) ** 2
            sl.append(np.sum(w * y0[mk] * vs[mk]) / np.sum(w * (y0[mk] ** 2)))
            er.append(1.0 / np.sqrt(np.sum(w * (y0[mk] ** 2))))
        return np.array(sl), np.array(er)

    A_arr = np.array([1, 2, 3, 4])
    sl_pi, er_pi = get_slopes(fl_au)
    sl_70, er_70 = get_slopes(fl_70)
    sl_fopi = np.array([0.74, 0.98, 1.12, 1.24])
    er_fopi = np.array([0.05, 0.06, 0.07, 0.09])

    sc_y = np.genfromtxt(os.path.join(paper_data, 'auau400_semicent_yields.csv'), delimiter=',', names=True)
    n_sc = len(sc_y)
    ax4.errorbar(A_arr, sl_pi, yerr=er_pi, fmt='o-', color='#059669', lw=2.4, ms=6.4, capsize=3.5,
                 label=rf'PI-QMD ($u_{{t0}}\geq 0.40$, {n_sc} events)')
    ax4.errorbar(A_arr, sl_70, yerr=er_70, fmt='^-.', color='#2563eb', lw=2.0, ms=5.8, capsize=3.2,
                 label=rf'PI-QMD ($p_T/A \geq 70$ MeV/$c$, {n_sc} events)')
    ax4.errorbar(A_arr, sl_fopi, yerr=er_fopi, fmt='s--', color='0.20', lw=1.8, ms=5.8, capsize=3.5,
                 label=r'FOPI ($u_{t0}>0.40$, NPA 2012)')
    ax4.set_xticks(A_arr)
    ax4.set_xticklabels([r'$p\;(A=1)$', r'$d\;(A=2)$', r'$t/{}^{3}\mathrm{He}\;(A=3)$', r'$^{4}\mathrm{He}\;(A=4)$'])
    ax4.set_xlim(0.65, 4.35)
    ax4.set_ylim(0.35, 1.75)
    ax4.set_xlabel(r'Cluster mass number $A$')
    ax4.set_ylabel(r'Midrapidity slope $dv_1 / dy_0$ ($|y_0|<0.55$)')
    ax4.set_title(r'(d) Directed-flow slope scaling with mass $A$')
    ax4.legend(loc='upper left', fontsize=8.0)
    style_square_ax(ax4)

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout()
    for p in [os.path.join(OUT_DIR, 'light_nuclei_400amev.png'),
              os.path.join(OUT_DIR, 'light_nuclei_400amev.pdf')]:
        fig.savefig(p, bbox_inches='tight', dpi=200)
    plt.close(fig)
    print('Slopes dv1/dy0:', np.round(sl_pi, 3), '+/-', np.round(er_pi, 3))

if __name__ == '__main__':
    main()
