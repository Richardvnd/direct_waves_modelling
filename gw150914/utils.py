import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


def plot_whitened_data(event, 
                       fit, 
                       wd, 
                       out_root='../results/'):
    """ 
    Plot the whitened data.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    wd: dict
        a dictionary of whitened data for each interferometer
    out_root: str
        the root directory for output results (default: '../results/')
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    offset = 12.0
    count = 0
    for i, d in wd.items():
        ax.plot(d.time, d.values + count*offset, label=i)
        ax.axvline(fit.start_times[i], ls='--', alpha=0.5, lw=3, c='gray')
        count += 1
    ax.set_xlabel(r'$t_\mathrm{GPS} / \mathrm{s}$')
    ax.set_ylabel(r'whitened $h(t)$')
    ax.set_ylim(-5, 12*len(fit.ifos)-5)
    yticks = np.array([np.arange(-4+offset*i, 4.1+offset*i, 2) 
                    for i, ifo in enumerate(fit.ifos)]).flatten()
    ylabels = np.array([np.arange(-4, 4.1, 2) 
                    for i, ifo in enumerate(fit.ifos)]).flatten()
    ax.set_yticks(yticks, ylabels)
    ax.legend(loc='best')
    ax.set_title(f'Whitened data for {event}')
    #plt.savefig(os.path.join(out_root, event, 'whitened_data.png'), dpi=300)
    #plt.close()
    plt.show()


def plot_acfs(event, 
              fit, 
              duration, 
              f_min, 
              f_max,
              out_root='../results/'):
    """ 
    Plot the autocorrelation functions (ACFs).

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    duration: float
        the duration [s] of the analysis data
    f_min: float
        the minimum frequency [Hz]
    f_max: float
        the maximum frequency [Hz]
    out_root: str
        the root directory for output results (default: '../results/')
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, a in fit.acfs.items():
        ax.plot(a.time, a.values, label=i)
    ax.set_xlabel(r'$t / \mathrm{s}$')
    ax.set_ylabel(r'ACF $h(t)$')
    ax.set_xlim(0.0, duration)
    ax.legend(loc='best')
    ax.set_title(f'ACF for {event}')
    #plt.savefig(os.path.join(out_root, event, 'acfs.png'), dpi=300)
    #plt.close()
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, S in fit.psds.items():
        ax.loglog(S.freq, S.values, label=i)
    ax.set_xlabel(r'$f / \mathrm{Hz}$')
    ax.set_ylabel(r'PSD $S(f) / \mathrm{Hz}^{-1}$')
    ax.set_xlim(f_min, f_max)
    ax.legend(loc='best')
    ax.set_title(f'PSD for {event}')
    #plt.savefig(os.path.join(out_root, event, 'psds.png'), dpi=300)
    #plt.close()
    plt.show()


def plot_traces(event, 
                fit,
                suffix='t0',
                out_root='../results/'):
    """
    Plot the trace plots for the parameters of interest.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    suffix: str
        filename name suffix (default: 't0')
    out_root: str
        the root directory for output results (default: '../results/')
    """
    pc = fit.result.plot_trace(var_names=['m', 'chi', 'a', 'phi'])
    #pc.savefig(os.path.join(out_root, event, 
    #                        'trace_plot_'+suffix+'.png'), dpi=300)
    plt.show()


def plot_mass_spin_posterior(event, 
                             fit,
                             out_root='../results/'):
    """
    Plot the posterior distribution of remnant mass and spin.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    out_root: str
        the root directory for output results (default: '../results/')
    """
    df = fit.result.get_parameter_dataframe()
    sns.jointplot(data=df, x='m', y='chi', 
                  kind='kde', fill=True, height=4, space=0.,
                  ylim=(0.0, 1.0), levels=np.linspace(0.05, 1.0, 20))
    plt.xlabel(r'$M_f / M_\odot$')
    plt.ylabel(r'$\chi_f$')

    fname = os.path.join(out_root, event, 'mass_spin_posterior.png')
    #plt.savefig(fname, dpi=300)
    #plt.close()
    plt.show()


def plot_mode_reconstructions(event, 
                              fit,
                              out_root='../results/'):
    """
    Plot the waveform reconstructions.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    out_root: str
        the root directory for output results (default: '../results/')
    """
    offset = 0
    for mode_idx, mode in enumerate(fit.result.modes):
        hdet_mode_cls = [fit.result.get_strain_quantile(q, mode=mode) 
                         for q in [0.5, 0.05, 0.95]]
        for i, ifo in enumerate(fit.ifos):
            m, l, h = [hcl[ifo] for hcl in hdet_mode_cls]
            offset = max(offset, max(np.abs(m)))
            offset = max(offset, max(np.abs(h)))
    offset *= 2.05
    
    fig, ax = plt.subplots(figsize=(6, 4))

    for i, ifo in enumerate(fit.ifos):
        ax.axvline(fit.start_times[ifo], ls='--', alpha=0.5, lw=3, c='gray')

    for mode_idx, mode in enumerate(fit.result.modes):
        hdet_mode_cls = [fit.result.get_strain_quantile(q, mode=mode) 
                         for q in [0.5, 0.05, 0.95]]
        for i, ifo in enumerate(fit.ifos):
            m, l, h = [hcl[ifo] for hcl in hdet_mode_cls]
            ax.plot(m+i*offset, label=mode.get_label() if i == 0 else None,
                    color=f'C{mode_idx}', alpha=0.8)
            ax.fill_between(m.index, l+i*offset, h+i*offset, alpha=0.5)

    ylim = 2.0e-21
    yticks = np.array([np.arange(-ylim+offset*i, ylim*1.1+offset*i, ylim/2) 
                        for i, ifo in enumerate(fit.ifos)]).flatten()
    ylabels = np.array([np.arange(-ylim, ylim*1.1, ylim/2) 
                    for i, ifo in enumerate(fit.ifos)]).flatten()
    ax.set_yticks(yticks, ylabels)

    ax.set_xlabel(r'$t_\mathrm{GPS} / \mathrm{s}$')
    ax.set_ylabel(r'strain $h(t)$')
    ax.legend(loc='best')

    fname = os.path.join(out_root, event, 'mode_reconstructions.png')
    #plt.savefig(fname, dpi=300)
    #plt.close()
    plt.show()


def plot_snr_dist(event, 
                  fit,
                  out_root='../results/'):
    """
    Plot the signal-to-noise ratio (SNR) distribution.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    out_root: str
        the root directory for output results (default: '../results/')
    """
    snrs = fit.result.compute_posterior_snrs(optimal=False, network=True)

    median = np.median(snrs)
    lower, upper = np.quantile(snrs, 0.05), np.quantile(snrs, 0.95)
    label = r'$\rho = ' + f"{median:.2f}" + '^{' + \
            f'+{upper-median:.2f}' + \
            '}_{' + f'-{median-lower:.2f}' + '}$'

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(snrs, ax=ax, fill=True)
    ax.axvline(median, ls='-', color='gray', label=label)
    ax.axvline(lower, ls=':', color='gray')
    ax.axvline(upper, ls=':', color='gray')
    ax.set_xlabel('matched-filter network SNR')
    ax.set_ylabel('Probability density')
    ax.set_xlim(0.9*min(snrs), 1.1*max(snrs))
    ax.legend(loc='best')

    fname = os.path.join(out_root, event, 'snr_distribution.png')
    #plt.savefig(fname, dpi=300)
    #plt.close()
    plt.show()


def plot_mode_frequencies(event, 
                          fit,
                          out_root='../results/'):
    """
    Plot the mode frequencies, real and imag parts.

    Parameters
    ----------
    event: str
        the name of the event, e.g., 'GW150914'
    fit: ringdown.Fit
        the ringdown fit object containing the data and analysis parameters
    out_root: str
        the root directory for output results (default: '../results/')
    """
    df = fit.result.get_parameter_dataframe()

    g = sns.JointGrid(height=4, space=0.0)

    for m, mode in enumerate(fit.modes):

        lmn = str(mode.l) + str(mode.m) + str(mode.n)

        sns.kdeplot(data=df, x="f_"+lmn, y="g_"+lmn, 
                    levels=np.linspace(0.05, 1.0, 20),
                    ax=g.ax_joint, fill=True, color=f'C{m}')

        g.ax_joint.plot([], [], 
                        label=lmn if mode.n >=0 else 'DW', color=f'C{m}')

        sns.kdeplot(data=df, x="f_"+lmn, ax=g.ax_marg_x, fill=True)
        sns.kdeplot(data=df, y="g_"+lmn, ax=g.ax_marg_y, fill=True)

    g.ax_joint.set_xlabel(r'$f / \mathrm{Hz}$')
    g.ax_joint.set_ylabel(r'$\gamma / \mathrm{Hz}$')

    g.ax_joint.legend(loc='best')

    fname = os.path.join(out_root, event, 
                         'frequency_posterior.png')
    #plt.savefig(fname, dpi=300, bbox_inches='tight')
    #plt.close()
    plt.show()
