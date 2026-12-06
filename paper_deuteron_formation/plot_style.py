import matplotlib.pyplot as plt

def apply_oleh_style():
    plt.rcParams.update({
        'font.size': 11.5,
        'axes.labelsize': 12.5,
        'axes.titlesize': 11.4,
        'axes.linewidth': 1.1,
        'axes.grid': False,
        'xtick.labelsize': 11.0,
        'ytick.labelsize': 11.0,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'xtick.bottom': True,
        'ytick.left': True,
        'ytick.right': True,
        'xtick.minor.visible': True,
        'ytick.minor.visible': True,
        'xtick.major.size': 5.5,
        'ytick.major.size': 5.5,
        'xtick.minor.size': 3.0,
        'ytick.minor.size': 3.0,
        'xtick.major.width': 1.0,
        'ytick.major.width': 1.0,
        'xtick.minor.width': 0.8,
        'ytick.minor.width': 0.8,
        'legend.frameon': False,
        'legend.fontsize': 9.2,
        'figure.dpi': 160,
    })

def style_square_ax(ax):
    ax.grid(False)
    ax.set_box_aspect(1)
    ax.tick_params(which='both', direction='in', top=True, bottom=True, left=True, right=True)
    ax.minorticks_on()
