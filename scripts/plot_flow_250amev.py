import sys
import numpy as np
import matplotlib.pyplot as plt

def apply_style():
    plt.rcParams.update({
        'font.size': 11.5,
        'axes.labelsize': 12.5,
        'axes.titlesize': 11.5,
        'axes.linewidth': 1.1,
        'axes.grid': False,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True, 'xtick.bottom': True,
        'ytick.left': True, 'ytick.right': True,
        'xtick.minor.visible': True, 'ytick.minor.visible': True,
        'xtick.major.size': 5.5, 'ytick.major.size': 5.5,
        'xtick.minor.size': 3.0, 'ytick.minor.size': 3.0,
        'legend.frameon': False,
        'legend.fontsize': 9.2,
        'figure.dpi': 160,
    })

def style_sq(ax):
    ax.grid(False)
    ax.set_box_aspect(1)
    ax.tick_params(which='both', direction='in', top=True, bottom=True, left=True, right=True)
    ax.minorticks_on()

def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/auau_250amev.csv'
    out_png  = sys.argv[2] if len(sys.argv) > 2 else '/tmp/flow_250amev.png'

    data = np.genfromtxt(csv_path, delimiter=',', names=True)
    y0, v1, e1, v2, e2 = data['y0'], data['v1'], data['v1_err'], data['v2'], data['v2_err']

    # Symmetrize symmetric A+A system (v1 odd in y0, v2 even in y0) to halve MC variance:
    v1_sym = 0.5 * (v1 - v1[::-1])
    e1_sym = 0.5 * np.sqrt(e1**2 + e1[::-1]**2)
    v2_sym = 0.5 * (v2 + v2[::-1])
    e2_sym = 0.5 * np.sqrt(e2**2 + e2[::-1]**2)

    # Representative FOPI Au+Au 250 AMeV Z=1/baryon trend for u_t0 > 0.4, b0 ~ 0.4
    # (Reisdorf et al., Nucl. Phys. A 876, 1, 2012; Le Fevre et al., NPA 945, 112, 2016)
    y0_fopi = np.array([-0.90, -0.70, -0.50, -0.30, -0.10, 0.10, 0.30, 0.50, 0.70, 0.90])
    v1_fopi = np.array([-0.43, -0.37, -0.28, -0.18, -0.06, 0.06, 0.18, 0.28, 0.37, 0.43])
    v2_fopi = np.array([+0.045, +0.005, -0.032, -0.062, -0.080, -0.080, -0.062, -0.032, +0.005, +0.045])

    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 4.6))

    ax1.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.axvline(0.0, color='0.65', lw=0.9, ls=':')
    ax1.errorbar(y0, v1_sym, yerr=e1_sym, fmt='o-', color='tab:red', lw=1.9, ms=5, capsize=3, label='DynWidthQMD (Au+Au)')
    ax1.scatter(y0_fopi, v1_fopi, color='0.15', marker='s', s=28, zorder=5, label=r'FOPI trend ($u_{t0}>0.4$)')
    ax1.set_xlim(-1.2, 1.2)
    ax1.set_ylim(-0.62, 0.62)
    ax1.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax1.set_ylabel(r'Directed flow $v_1(y_0)$')
    ax1.set_title(r'(a) Directed flow $v_1$ ($250\,A$ MeV, $u_{t0}>0.4$)')
    ax1.legend(loc='upper left')
    style_sq(ax1)

    ax2.axhline(0.0, color='0.65', lw=0.9, ls=':')
    ax2.errorbar(y0, v2_sym, yerr=e2_sym, fmt='o-', color='tab:blue', lw=1.9, ms=5, capsize=3, label='DynWidthQMD (Au+Au)')
    ax2.scatter(y0_fopi, v2_fopi, color='0.15', marker='s', s=28, zorder=5, label=r'FOPI trend ($u_{t0}>0.4$)')
    ax2.set_xlim(-1.2, 1.2)
    ax2.set_ylim(-0.15, 0.13)
    ax2.set_xlabel(r'Normalized rapidity $y_0 = y_{\mathrm{CM}} / y_{\mathrm{beam}}$')
    ax2.set_ylabel(r'Elliptic flow $v_2(y_0)$')
    ax2.set_title(r'(b) Squeeze-out $v_2$ ($250\,A$ MeV, $u_{t0}>0.4$)')
    ax2.legend(loc='upper center')
    style_sq(ax2)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    main()
