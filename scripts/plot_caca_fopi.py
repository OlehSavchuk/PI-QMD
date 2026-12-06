import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def apply_style():
    plt.rcParams.update({
        'font.size': 11.5,
        'axes.labelsize': 12.5,
        'axes.titlesize': 11.3,
        'axes.linewidth': 1.1,
        'axes.grid': False,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'xtick.bottom': True,
        'ytick.left': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'xtick.major.size': 5.5, 'ytick.major.size': 5.5,
        'xtick.minor.size': 3.0, 'ytick.minor.size': 3.0,
        'legend.frameon': False,
        'legend.fontsize': 9.0,
        'figure.dpi': 160,
    })

def style_sq(ax):
    ax.grid(False)
    ax.set_box_aspect(1)
    ax.tick_params(which='both', direction='in', top=True, bottom=True, left=True, right=True)
    ax.minorticks_on()

def main():
    flow_csv = sys.argv[1] if len(sys.argv) > 1 else '/tmp/caca_1500_flow.csv'
    scan_csv = sys.argv[2] if len(sys.argv) > 2 else '/tmp/caca_pion_scan.csv'
    out_png  = sys.argv[3] if len(sys.argv) > 3 else 'figures/caca_fopi_benchmark.png'

    fl = np.genfromtxt(flow_csv, delimiter=',', names=True)
    sc = np.genfromtxt(scan_csv, delimiter=',', names=True)

    y0 = fl['y0']
    v1_sym = 0.5 * (fl['v1'] - fl['v1'][::-1])
    e1_sym = 0.5 * np.sqrt(fl['v1_err']**2 + fl['v1_err'][::-1]**2)
    v2_sym = 0.5 * (fl['v2'] + fl['v2'][::-1])
    e2_sym = 0.5 * np.sqrt(fl['v2_err']**2 + fl['v2_err'][::-1]**2)

    # FOPI Ca+Ca reduced pion multiplicity M(pi)/<A_part> (Reisdorf et al., NPA 781, 459, 2007)
    E_fopi  = np.array([0.40, 0.60, 0.80, 1.00, 1.50, 1.93])
    pi_fopi = np.array([0.026, 0.056, 0.095, 0.140, 0.255, 0.345])
    pi_err  = np.array([0.005, 0.008, 0.012, 0.016, 0.025, 0.032])

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    ax1.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.axvline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.errorbar(y0, v1_sym, yerr=e1_sym, fmt='o-', color='tab:red', lw=1.9, ms=5, capsize=3,
                 label=r'PI-QMD $v_1(y_0)$')
    ax1.errorbar(y0, 2.0 * v2_sym, yerr=2.0 * e2_sym, fmt='s--', color='tab:blue', lw=1.8, ms=4.8, capsize=3,
                 label=r'PI-QMD $2\times v_2(y_0)$')
    ax1.set_xlim(-1.18, 1.18)
    ax1.set_ylim(-0.68, 0.68)
    ax1.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax1.set_ylabel(r'Flow harmonics $v_1,\; 2\times v_2$')
    ax1.set_title(r'(a) $^{40}$Ca+$^{40}$Ca flow ($1.5\,A$ GeV, $u_{t0}>0.4$)')
    ax1.legend(loc='upper left')
    style_sq(ax1)

    ax2.plot(sc['elab'], sc['mpi_apart'], 'o-', color='#e11d48', lw=2.1, ms=5.8,
             label=r'PI-QMD $\langle M_\pi\rangle / A_{\mathrm{part}}$')
    ax2.errorbar(E_fopi, pi_fopi, yerr=pi_err, fmt='s', color='0.15', ms=5.5, capsize=3, zorder=5,
                 label=r'FOPI $^{40}$Ca+$^{40}$Ca data (NPA 2007)')
    ax2.plot(sc['elab'], 0.5 * sc['var_xz'], '^--', color='#0f766e', lw=1.8, ms=5.5,
             label=r'PI-QMD $0.5\times \mathrm{var}_{xz}$ (stopping)')
    ax2.set_xlim(0.25, 2.10)
    ax2.set_ylim(0.0, 0.64)
    ax2.set_xlabel(r'Beam kinetic energy $E_{\mathrm{lab}}$ [$A$ GeV]')
    ax2.set_ylabel(r'$\langle M_\pi\rangle / A_{\mathrm{part}}$ and $0.5\times\mathrm{var}_{xz}$')
    ax2.set_title(r'(b) Central $^{40}$Ca+$^{40}$Ca pion & stopping scan')
    ax2.legend(loc='upper left', fontsize=8.4)
    style_sq(ax2)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
