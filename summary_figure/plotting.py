"""
Plotting some quantities of the SXS simulation 1155.

This script provides functions to visualize various aspects of the
SXS:BBH:1155 binary black hole simulation, including gravitational wave strain,
orbital frequency, horizon trajectories, and 3D horizon surfaces.
"""

import os
import urllib.request

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
import sxs


def load_sim():
    """
    Load the SXS:BBH:1155 binary black hole simulation.

    Returns
    -------
    sxs.Simulation
        The loaded simulation object containing waveform and horizon data.
    """
    sim = sxs.load("SXS:BBH:1155")
    return sim


def plot_strain(sim):
    """
    Plot the gravitational wave strain h_22 mode vs time.

    The dominant (2,2) mode of the gravitational wave strain is plotted,
    showing the real part (solid line) and amplitude envelope (dotted lines).
    Time is aligned so that t=0 corresponds to peak amplitude (merger).

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object containing waveform data.
    """
    waveform = sim.h

    # Get the (2,2) mode index
    idx_22 = waveform.index(2, 2)

    t = waveform.t
    h22 = waveform.data[:, idx_22]

    # Align time to merger (peak amplitude)
    t = t - t[np.argmax(np.abs(h22))]

    fig, ax = plt.subplots(figsize=(5, 3))

    # Plot real part and amplitude envelope
    ax.plot(t, h22.real, ls='-', lw=2, c='k', label='Re($h_{22}$)')
    ax.plot(t, np.abs(h22), ls=':', lw=1, c='k', label='$|h_{22}|$')
    ax.plot(t, -np.abs(h22), ls=':', lw=1, c='k')

    ax.set_xlim(-120, 80)
    ax.set_xlabel(r"Time $t\,[M]$")
    ax.set_ylabel(r"Strain $h_{22}$")
    ax.legend()

    plt.tight_layout()
    plt.savefig("strain.pdf")
    plt.close()


def plot_freq(sim):
    """
    Plot the instantaneous gravitational wave frequency vs time.

    The frequency is computed from the time derivative of the phase of the
    h_22 mode. Shows the characteristic chirp of the binary system as the
    black holes spiral inward and merge.

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object containing waveform data.
    """
    waveform = sim.h

    # Get the (2,2) mode index
    idx_22 = waveform.index(2, 2)

    t = waveform.t
    h22 = waveform.data[:, idx_22]

    # Align time to merger (peak amplitude)
    t = t - t[np.argmax(np.abs(h22))]

    # Get the phase
    phi = np.unwrap(np.angle(h22))

    # Interpolate frequency
    phi_interp = make_interp_spline(t, -phi/(2*np.pi))
    f22 = phi_interp.derivative(nu=1)

    time_grid = np.linspace(-400, 80, 10000)
    freq_grid = f22(time_grid)

    # Plot 
    fig, ax = plt.subplots(figsize=(5, 3))

    ax.plot(time_grid, freq_grid, ls='-', lw=2, c='k')

    ax.set_xlim(-120, 80)
    ax.set_ylim(0, 0.11)
    ax.set_xlabel(r"Time $t\,[M]$")
    ax.set_ylabel(r"Frequency $f\,[M^{-1}]$")

    plt.tight_layout()
    plt.savefig("frequency.pdf")
    plt.close()


def plot_snr(sim):
    """
    Plot the signal-to-noise ratio in the 22 mode.

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object containing waveform data.
    """
    waveform = sim.h

    # Get the (2,2) mode index
    idx_22 = waveform.index(2, 2)

    t = waveform.t
    h22 = waveform.data[:, idx_22]

    rho = h22.real**2 + h22.imag**2 
    rho = np.cumsum(rho[::-1])[::-1]

    # Align time to merger (peak amplitude)
    t = t - t[np.argmax(np.abs(h22))]

    ref_idx = np.argmin(np.abs(t+120.))
    rho = rho/rho[ref_idx]

    fig, ax = plt.subplots(figsize=(5, 3))

    # Plot the SNR
    ax.plot(t, rho, ls='-', lw=2, c='k', label=r'SNR in $h_{22}$')

    ax.set_xlim(-120, 80)
    ax.set_xlabel(r"Time $t\,[M]$")
    ax.set_ylabel(r"SNR $\rho$")
    ax.legend()

    plt.tight_layout()
    plt.savefig("signal_to_noise_ratio.pdf")
    plt.close()


def plot_horizons(sim):
    """
    Plot horizon trajectories and separation vs time.

    Creates two subplots:
    1. The x-y trajectories of both horizon centers showing the orbital motion
    2. The separation distance between horizons as a function of time

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object containing horizon data.
    """
    horizons = sim.horizons

    # Get horizon coordinate centers (convert to numpy arrays)
    time_A = np.array(horizons.A.time)
    coord_A = np.array(horizons.A.coord_center_inertial)

    time_B = np.array(horizons.B.time)
    coord_B = np.array(horizons.B.coord_center_inertial)

    # Align time to merger
    waveform = sim.h
    idx_22 = waveform.index(2, 2)
    h22 = waveform.data[:, idx_22]
    t_merger = waveform.t[np.argmax(np.abs(h22))]

    time_A = time_A - t_merger
    time_B = time_B - t_merger

    # Filter data to time range [-120, 80]
    mask_A = (time_A >= -120) & (time_A <= 80)
    mask_B = (time_B >= -120) & (time_B <= 80)

    time_A_filtered = time_A[mask_A]
    coord_A_filtered = coord_A[mask_A]
    time_B_filtered = time_B[mask_B]
    coord_B_filtered = coord_B[mask_B]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5, 3))

    # Plot x-y trajectory (filtered to time range)
    ax1.plot(coord_A_filtered[:, 0], coord_A_filtered[:, 1], ls='-', lw=2, c='b',
             label='Horizon center A')
    ax1.plot(coord_B_filtered[:, 0], coord_B_filtered[:, 1], ls='-', lw=2, c='r',
             label='Horizon center B')
    ax1.set_xlabel(r"Horizon center $x\,[M]$")
    ax1.set_ylabel(r"Horizon center $y\,[M]$")
    ax1.set_xlim(-4, 4)
    ax1.set_ylim(-4, 4)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal')

    # Plot separation vs time
    # Use original arrays for separation calculation, then filter
    separation = np.sqrt(np.sum((coord_A - coord_B)**2, axis=1))
    min_len = min(len(time_A), len(time_B))
    mask_sep = (time_A[:min_len] >= -120) & (time_A[:min_len] <= 80)
    ax2.plot(time_A[:min_len][mask_sep], separation[:min_len][mask_sep], ls='-', lw=2, c='k')
    ax2.set_xlim(-120, 80)
    ax2.set_xlabel(r"Time $t\,[M]$")
    ax2.set_ylabel(r"Separation $[M]$")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("trajectories.pdf")
    plt.close()


def download_horizons_dump(sim_id="SXS:BBH:1155", lev=3):
    """
    Download the HorizonsDump.h5 file for a simulation.

    The HorizonsDump file contains detailed information about the apparent
    horizons, including their shapes, spins, masses, and other geometric
    properties throughout the simulation.

    Parameters
    ----------
    sim_id : str
        Simulation ID (e.g., "SXS:BBH:1155")
    lev : int
        Resolution level (1=lowest, 2=medium, 3=highest)

    Returns
    -------
    str or None
        Path to the downloaded file, or None if download failed
    """
    cache_dir = os.path.expanduser("~/.sxs/cache")
    sim_version = f"{sim_id}v3.0"
    target_dir = os.path.join(cache_dir, sim_version)
    os.makedirs(target_dir, exist_ok=True)

    filename = f"Lev{lev}:HorizonsDump.h5"
    filepath = os.path.join(target_dir, filename)

    if os.path.exists(filepath):
        print(f"File already exists: {filepath}")
        return filepath

    # Construct download URL (currently only supports SXS:BBH:1155)
    if sim_id == "SXS:BBH:1155":
        url = f"https://zenodo.org/records/2626184/files/Lev{lev}/HorizonsDump.h5?download=1"
    else:
        print(f"Please manually download HorizonsDump.h5 for {sim_id}")
        print(f"Check https://data.black-holes.org/ for the file")
        return None

    print(f"Downloading HorizonsDump.h5 (this is ~1.7 GB, may take a while)...")
    print(f"URL: {url}")
    print(f"Saving to: {filepath}")

    def reporthook(count, block_size, total_size):
        """Display download progress."""
        percent = int(count * block_size * 100 / total_size)
        if count % 100 == 0:  # Update every 100 blocks
            print(f"\rProgress: {percent}%", end='', flush=True)

    try:
        urllib.request.urlretrieve(url, filepath, reporthook)
        print(f"\nDownload complete: {filepath}")
        return filepath
    except Exception as e:
        print(f"\nDownload failed: {e}")
        print(f"You can manually download from: {url}")
        return None


def plot_smooth_horizon_boundary(ax, coords, color, alpha=0.95):
    """
    Plot a filled convex hull boundary for a horizon surface.

    Takes the 3D coordinates of a horizon, finds the convex hull in the xy plane,
    and plots it as a filled polygon.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to plot on
    coords : ndarray
        Coordinates array with shape (n_theta, n_phi, 3)
    color : str
        Color for the filled region
    alpha : float
        Transparency value
    """
    from scipy.spatial import ConvexHull

    # Extract x, y coordinates
    x = coords[:, :, 0].flatten()
    y = coords[:, :, 1].flatten()

    # Create points array
    points = np.column_stack([x, y])

    # Find the convex hull (outer boundary)
    hull = ConvexHull(points)

    # Get the hull vertices in order (they're already ordered by ConvexHull)
    hull_points = points[hull.vertices]

    # Plot filled convex hull
    ax.fill(hull_points[:, 0], hull_points[:, 1], color=color, alpha=alpha, edgecolor='none')


def extract_coords_from_tdm(tdm_group, time_index):
    """
    Extract horizon surface coordinates from a .tdm HDF5 group.

    The TDM (time-dependent mesh) format stores horizon surface coordinates
    on a structured (theta, phi) grid. The data is organized as:
    - index.dat: array [time, data_start_idx, n_theta, n_phi] for each snapshot
    - data.dat: flattened coordinate data [x1,...,xN, y1,...,yN, z1,...,zN]

    Parameters
    ----------
    tdm_group : h5py.Group
        The HDF5 group containing the .tdm dataset
    time_index : int
        Index of time snapshot to extract (negative for indexing from end)

    Returns
    -------
    coords : ndarray
        Coordinates array with shape (n_theta, n_phi, 3)
    time : float
        Simulation time of this snapshot
    n_theta : int
        Number of grid points in theta direction
    n_phi : int
        Number of grid points in phi direction
    """
    index = tdm_group['index.dat'][time_index]
    data_all = tdm_group['data.dat'][:]

    time = index[0]
    start_idx = int(index[1])
    n_theta = int(index[2])
    n_phi = int(index[3])
    n_points = n_theta * n_phi

    # Extract data for this time - data is organized as [all x, all y, all z]
    data_flat = data_all[start_idx:start_idx + n_points * 3].flatten()

    # Split into x, y, z components and reshape to (n_theta, n_phi) grids
    x = data_flat[0:n_points].reshape((n_theta, n_phi))
    y = data_flat[n_points:2*n_points].reshape((n_theta, n_phi))
    z = data_flat[2*n_points:3*n_points].reshape((n_theta, n_phi))

    # Stack into (n_theta, n_phi, 3) array
    coords = np.stack([x, y, z], axis=2)

    return coords, time, n_theta, n_phi


def plot_horizon_surfaces_3d(sim, t_rel=-50.0, lev=3,
                             sim_id="SXS:BBH:1155", fname='horizons.pdf'):
    """
    Plot 2D projections of the apparent horizons from HorizonsDump.h5.

    This function creates 2D visualizations of the black hole horizons in the
    xy plane. If a common horizon exists at the requested time, it plots that.
    Otherwise, it plots the two separate horizons A and B. Time is aligned so
    that t=0 corresponds to peak amplitude (merger).

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object containing waveform data.
    t_rel : float
        Time relative to merger in M units (default: -50.0).
        Negative values are before merger, positive are after.
        t=0 corresponds to peak strain amplitude.
    lev : int
        Resolution level (1=lowest, 2=medium, 3=highest)
    sim_id : str
        Simulation ID (default: "SXS:BBH:1155")
    fname : str
        The output filename (default: "horizons.pdf")
    """
    # Get merger time from waveform
    waveform = sim.h
    idx_22 = waveform.index(2, 2)
    h22 = waveform.data[:, idx_22]
    t_merger = waveform.t[np.argmax(np.abs(h22))]

    # Convert relative time to absolute time
    t_requested = t_merger + t_rel

    # Get the path to the HorizonsDump file
    cache_dir = os.path.expanduser("~/.sxs/cache")
    sim_version = f"{sim_id}v3.0"
    filename = f"Lev{lev}:HorizonsDump.h5"
    horizons_dump_path = os.path.join(cache_dir, sim_version, filename)

    # Download if not present
    if not os.path.exists(horizons_dump_path):
        print(f"HorizonsDump.h5 file not found at: {horizons_dump_path}")
        print("\nAttempting to download...")
        horizons_dump_path = download_horizons_dump(sim_id, lev)
        if horizons_dump_path is None:
            return

    # Read horizon data from HDF5 file
    with h5py.File(horizons_dump_path, 'r') as f:
        print("Available groups in HorizonsDump.h5:")
        print(list(f.keys()))

        coord_dataset = 'CoordsMeasurementFrame.tdm'

        # Check if common horizon exists and if requested time is in its range
        common_horizon_exists = False

        if 'AhC.dir' in f and coord_dataset in f['AhC.dir']:
            times_ahc = f['AhC.dir'][coord_dataset]['index.dat'][:, 0]
            # Check if requested time is after the common horizon first appears
            if t_requested >= times_ahc[0]:
                # Find the closest time index in the common horizon data
                time_index_ahc = np.argmin(np.abs(times_ahc - t_requested))
                try:
                    coords_C, time_C, n_theta_C, n_phi_C = extract_coords_from_tdm(
                        f['AhC.dir'][coord_dataset], time_index_ahc
                    )
                    common_horizon_exists = True
                    print(f"\nRequested time: t={(t_requested - t_merger):.1f}M")
                    print(f"Closest available time: t={(time_C - t_merger):.1f}M (index {time_index_ahc})")
                    print(f"\nExtracted Common Horizon at time t={(time_C - t_merger):.1f}M")
                    print(f"  Shape: {coords_C.shape} " + \
                           f"(n_theta={n_theta_C}, n_phi={n_phi_C})")
                except:
                    pass

        if common_horizon_exists:
            # Plot the common horizon as 2D projection
            fig, ax = plt.subplots(figsize=(8, 8))

            x_C = coords_C[:, :, 0]
            y_C = coords_C[:, :, 1]

            # Flatten and plot all surface points as a dense scatter
            x_flat = x_C.flatten()
            y_flat = y_C.flatten()

            ax.scatter(x_flat, y_flat, c='purple', alpha=0.7, s=5, edgecolors='none')

            ax.set_xlabel('x [M]')
            ax.set_ylabel('y [M]')
            ax.set_title(f'Common Horizon (t={(time_C - t_merger):.1f}M)')
            ax.set_xlim(-12, 12)
            ax.set_ylim(-12, 12)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        else:
            # Common horizon doesn't exist at this time - plot the two separate horizons
            # Find the appropriate time index from AhA data
            if 'AhA.dir' not in f or coord_dataset not in f['AhA.dir']:
                print("Could not find AhA.dir data")
                return

            times_aha = f['AhA.dir'][coord_dataset]['index.dat'][:, 0]
            time_index = np.argmin(np.abs(times_aha - t_requested))

            print(f"\nRequested time: t={(t_requested - t_merger):.1f}M")

            # Extract horizon A coordinates
            aha_group = f['AhA.dir']
            print("\nAvailable datasets in AhA.dir:")
            print(list(aha_group.keys()))

            if coord_dataset in aha_group:
                coords_A, time_A, n_theta_A, n_phi_A = extract_coords_from_tdm(
                    aha_group[coord_dataset], time_index
                )
                print(f"Closest available time: t={(time_A - t_merger):.1f}M (index {time_index})")
                print(f"\nExtracted Horizon A at time t={(time_A - t_merger):.1f}M")
                print(f"  Shape: {coords_A.shape} " + \
                       f"(n_theta={n_theta_A}, n_phi={n_phi_A})")
            else:
                print("Could not find coordinate dataset in AhA.dir")
                return

            # Extract horizon B coordinates
            if 'AhB.dir' in f:
                ahb_group = f['AhB.dir']

                if coord_dataset in ahb_group:
                    coords_B, time_B, n_theta_B, n_phi_B = extract_coords_from_tdm(
                        ahb_group[coord_dataset], time_index
                    )
                    print(f"Extracted Horizon B at time t={(time_B - t_merger):.1f}M")
                    print(f"  Shape: {coords_B.shape} " + \
                           f"(n_theta={n_theta_B}, n_phi={n_phi_B})")
                else:
                    print("Could not find coordinate dataset in AhB.dir")
                    return

            # Create 2D visualization with both horizons in the xy plane
            fig, ax = plt.subplots(figsize=(10, 10))

            x_A = coords_A[:, :, 0]
            y_A = coords_A[:, :, 1]
            x_B = coords_B[:, :, 0]
            y_B = coords_B[:, :, 1]

            # Flatten and plot all surface points as dense scatters
            x_A_flat = x_A.flatten()
            y_A_flat = y_A.flatten()
            x_B_flat = x_B.flatten()
            y_B_flat = y_B.flatten()

            # Plot both horizons as scatter points
            ax.scatter(x_A_flat, y_A_flat, c='blue', alpha=0.7, s=5, edgecolors='none', label='Horizon A')
            ax.scatter(x_B_flat, y_B_flat, c='red', alpha=0.7, s=5, edgecolors='none', label='Horizon B')

            ax.legend()
            ax.set_xlabel('x [M]')
            ax.set_ylabel('y [M]')
            ax.set_title(f'Apparent Horizons (t={(time_A - t_merger):.1f}M)')
            ax.set_xlim(-12, 12)
            ax.set_ylim(-12, 12)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(fname)
    plt.close()


def plot_summary(sim):
    """
    Create a multi-panel summary plot.

    Layout:
    - Row 1: 3 square axes
    - Row 2: 1 wide plot (aspect 1:1.6) left, 1 square plot right
    - Row 3: 1 wide plot (aspect 1:1.6) left, 1 square plot right

    Parameters
    ----------
    sim : sxs.Simulation
        The loaded simulation object.
    """
    from matplotlib.gridspec import GridSpec
    from plot_config import PlotConfig

    # Apply custom style
    config = PlotConfig()
    config.apply_style()

    # Create figure
    fig = plt.figure(figsize=(12, 12))

    # Create grid spec with 3 rows and 3 columns
    # Row 1: 3 equal columns
    # Row 2 & 3: Use column spans for 1.6:1 aspect ratio
    # Use GridSpecFromSubplotSpec to control spacing independently
    from matplotlib.gridspec import GridSpecFromSubplotSpec

    # Main grid: 2 sections (top row + rest)
    gs_main = GridSpec(2, 1, figure=fig, hspace=0.0, height_ratios=[1, 2])

    # Top row: 3 columns
    gs_top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[0], wspace=0.3)

    # Bottom section: 2 rows x 3 columns
    gs_bottom = GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_main[1], hspace=0.3, wspace=0.3)

    # Row 1: 3 square axes
    ax_top_1 = fig.add_subplot(gs_top[0, 0])
    ax_top_2 = fig.add_subplot(gs_top[0, 1])
    ax_top_3 = fig.add_subplot(gs_top[0, 2])

    # Row 2: 1 wide (aspect 1:1.6) left, 1 square right
    ax_mid_left = fig.add_subplot(gs_bottom[0, 0:2])
    ax_mid_right = fig.add_subplot(gs_bottom[0, 2])

    # Row 3: 1 wide (aspect 1:1.6) left, 1 square right
    ax_bot_left = fig.add_subplot(gs_bottom[1, 0:2])
    ax_bot_right = fig.add_subplot(gs_bottom[1, 2])

    # Set equal aspect for square plots
    ax_top_1.set_aspect('equal')
    ax_top_2.set_aspect('equal')
    ax_top_3.set_aspect('equal')
    # Don't set aspect for mid_right to maintain alignment with mid_left
    # ax_mid_right.set_aspect('equal')

    # Define colors and times for vertical lines
    colA = '#1f77b4'  # Blue
    colB = '#ff7f0e'  # Orange
    colC = '#2ca02c'  # Green
    tA = -15
    tB = -7.5
    tC = 0

    # Panel 4: Plot strain (ax_mid_left)
    waveform = sim.h
    idx_22 = waveform.index(2, 2)
    t = waveform.t
    h22 = waveform.data[:, idx_22]
    t = t - t[np.argmax(np.abs(h22))]  # Align time to merger

    ax_mid_left.plot(t, h22.real, ls='-', lw=2, c='k', label='Re($h_{22}$)')
    ax_mid_left.plot(t, np.abs(h22), ls=':', lw=1, c='k', label='$|h_{22}|$')
    ax_mid_left.plot(t, -np.abs(h22), ls=':', lw=1, c='k')
    ax_mid_left.axvline(tA, color=colA, ls='-', lw=1.5)
    ax_mid_left.axvline(tB, color=colB, ls='-', lw=1.5)
    ax_mid_left.axvline(tC, color=colC, ls='-', lw=1.5)
    ax_mid_left.set_xlim(-120, 80)
    ax_mid_left.set_ylabel(r"Strain")
    ax_mid_left.legend()
    ax_mid_left.grid(True, alpha=0.3)

    # Panel 6: Plot frequency (ax_bot_left)
    # Get the phase
    phi = np.unwrap(np.angle(h22))
    # Interpolate frequency
    phi_interp = make_interp_spline(t, -phi/(2*np.pi))
    f22 = phi_interp.derivative(nu=1)
    time_grid = np.linspace(-400, 80, 10000)
    freq_grid = f22(time_grid)

    ax_bot_left.plot(time_grid, freq_grid, ls='-', lw=2, c='k', label=r'$f_{22}$')
    ax_bot_left.axvline(tA, color=colA, ls='-', lw=1.5)
    ax_bot_left.axvline(tB, color=colB, ls='-', lw=1.5)
    ax_bot_left.axvline(tC, color=colC, ls='-', lw=1.5)
    ax_bot_left.legend(loc='upper left')
    ax_bot_left.set_xlim(-120, 80)
    ax_bot_left.set_ylim(0, 0.11)
    ax_bot_left.set_xlabel(r"Time from peak strain $t\,[M]$")
    ax_bot_left.set_ylabel(r"Frequency $f\,[M^{-1}]$")
    ax_bot_left.grid(True, alpha=0.3)

    # Panel 5: Plot horizon trajectories (ax_mid_right)
    horizons = sim.horizons
    time_A_h = np.array(horizons.A.time)
    coord_A_h = np.array(horizons.A.coord_center_inertial)
    time_B_h = np.array(horizons.B.time)
    coord_B_h = np.array(horizons.B.coord_center_inertial)

    # Align time to merger and filter
    t_merger = waveform.t[np.argmax(np.abs(h22))]
    time_A_h = time_A_h - t_merger
    time_B_h = time_B_h - t_merger
    mask_A_h = (time_A_h >= -120) & (time_A_h <= 80)
    mask_B_h = (time_B_h >= -120) & (time_B_h <= 80)
    coord_A_filtered = coord_A_h[mask_A_h]
    coord_B_filtered = coord_B_h[mask_B_h]

    ax_mid_right.plot(coord_A_filtered[:, 0], coord_A_filtered[:, 1], ls='-', lw=2, c='k')
    ax_mid_right.plot(coord_B_filtered[:, 0], coord_B_filtered[:, 1], ls='-', lw=2, c='k')

    # Add colored dots at times tA, tB, tC on both horizon trajectories
    for t_snap, col_snap in [(tA, colA), (tB, colB)]:#, (tC, colC)]:
        # Find the closest index for horizon A
        idx_A = np.argmin(np.abs(time_A_h[mask_A_h] - t_snap))
        ax_mid_right.plot(coord_A_filtered[idx_A, 0], coord_A_filtered[idx_A, 1],
                         'o', color=col_snap, markersize=8, zorder=10)

        # Find the closest index for horizon B
        idx_B = np.argmin(np.abs(time_B_h[mask_B_h] - t_snap))
        ax_mid_right.plot(coord_B_filtered[idx_B, 0], coord_B_filtered[idx_B, 1],
                         'o', color=col_snap, markersize=8, zorder=10)

    for t_snap, col_snap in[(tC, colC)]:
        ax_mid_right.plot([0.], [0.],
                            'o', color=col_snap, markersize=8, zorder=10)

    ax_mid_right.set_xlabel(r"Horizon center $x\,[M]$")
    ax_mid_right.set_ylabel(r"Horizon center $y\,[M]$")
    ax_mid_right.set_xlim(-4, 4)
    ax_mid_right.set_ylim(-4, 4)
    ax_mid_right.grid(True, alpha=0.3)

    # Panel 7: Plot SNR (ax_bot_right)
    # Calculate SNR following plot_snr function
    rho = h22.real**2 + h22.imag**2
    rho = np.cumsum(rho[::-1])[::-1]
    ref_idx = np.argmin(np.abs(t + 120.))
    rho = rho / rho[ref_idx]

    ax_bot_right.plot(t, rho, ls='-', lw=2, c='k', label=r'$\rho_{22}$')
    ax_bot_right.axvline(tA, color=colA, ls='-', lw=1.5)
    ax_bot_right.axvline(tB, color=colB, ls='-', lw=1.5)
    ax_bot_right.axvline(tC, color=colC, ls='-', lw=1.5)
    ax_bot_right.set_xlim(-120, 80)
    ax_bot_right.set_ylim(0, 1)
    ax_bot_right.set_xlabel(r"Time from peak strain $t\,[M]$")
    ax_bot_right.set_ylabel(r"Squared SNR $\int_t^\infty\mathrm{d}t\,|h(t)|^2$")
    ax_bot_right.legend(loc='lower left')
    ax_bot_right.grid(True, alpha=0.3)

    # Panel 1: Plot 2D horizons at time tA (ax_top_1)
    t_requested_A = t_merger + tA

    # Get the path to the HorizonsDump file
    cache_dir = os.path.expanduser("~/.sxs/cache")
    sim_id = "SXS:BBH:1155"
    lev = 3
    sim_version = f"{sim_id}v3.0"
    filename = f"Lev{lev}:HorizonsDump.h5"
    horizons_dump_path = os.path.join(cache_dir, sim_version, filename)

    # Download if not present
    if not os.path.exists(horizons_dump_path):
        print(f"HorizonsDump.h5 file not found, downloading...")
        horizons_dump_path = download_horizons_dump(sim_id, lev)

    if horizons_dump_path is not None and os.path.exists(horizons_dump_path):
        with h5py.File(horizons_dump_path, 'r') as f:
            coord_dataset = 'CoordsMeasurementFrame.tdm'

            # Check if we should plot common horizon or separate horizons
            common_horizon_exists = False

            if 'AhC.dir' in f and coord_dataset in f['AhC.dir']:
                times_ahc = f['AhC.dir'][coord_dataset]['index.dat'][:, 0]
                if t_requested_A >= times_ahc[0]:
                    time_index_ahc = np.argmin(np.abs(times_ahc - t_requested_A))
                    try:
                        coords_C, time_C, n_theta_C, n_phi_C = extract_coords_from_tdm(
                            f['AhC.dir'][coord_dataset], time_index_ahc
                        )
                        common_horizon_exists = True

                        # Plot common horizon
                        x_C = coords_C[:, :, 0]
                        y_C = coords_C[:, :, 1]
                        x_flat = x_C.flatten()
                        y_flat = y_C.flatten()
                        ax_top_1.scatter(x_flat, y_flat, c=colA, alpha=0.7, s=52, edgecolors='none')
                    except:
                        pass

            if not common_horizon_exists:
                # Plot separate horizons A and B
                if 'AhA.dir' in f and coord_dataset in f['AhA.dir']:
                    times_aha = f['AhA.dir'][coord_dataset]['index.dat'][:, 0]
                    time_index = np.argmin(np.abs(times_aha - t_requested_A))

                    coords_A_h, time_A_snap, n_theta_A_h, n_phi_A_h = extract_coords_from_tdm(
                        f['AhA.dir'][coord_dataset], time_index
                    )
                    x_A_h = coords_A_h[:, :, 0]
                    y_A_h = coords_A_h[:, :, 1]
                    x_A_flat = x_A_h.flatten()
                    y_A_flat = y_A_h.flatten()
                    ax_top_1.scatter(x_A_flat, y_A_flat, c=colA, alpha=0.7, s=52, edgecolors='none')

                    if 'AhB.dir' in f and coord_dataset in f['AhB.dir']:
                        coords_B_h, time_B_snap, n_theta_B_h, n_phi_B_h = extract_coords_from_tdm(
                            f['AhB.dir'][coord_dataset], time_index
                        )
                        x_B_h = coords_B_h[:, :, 0]
                        y_B_h = coords_B_h[:, :, 1]
                        x_B_flat = x_B_h.flatten()
                        y_B_flat = y_B_h.flatten()
                        ax_top_1.scatter(x_B_flat, y_B_flat, c=colA, alpha=0.7, s=52, edgecolors='none')

            ax_top_1.set_xlim(-3.5, 3.5)
            ax_top_1.set_ylim(-3.5, 3.5)
            ax_top_1.axis('off')

    # Panel 2: Plot 2D horizons at time tB (ax_top_2)
    # Plot common horizon in gray behind, then separate horizons A and B in colB
    t_requested_B = t_merger + tB

    if horizons_dump_path is not None and os.path.exists(horizons_dump_path):
        with h5py.File(horizons_dump_path, 'r') as f:
            coord_dataset = 'CoordsMeasurementFrame.tdm'

            # First plot common horizon in gray if it exists
            if 'AhC.dir' in f and coord_dataset in f['AhC.dir']:
                times_ahc = f['AhC.dir'][coord_dataset]['index.dat'][:, 0]
                if t_requested_B >= times_ahc[0]:
                    time_index_ahc = np.argmin(np.abs(times_ahc - t_requested_B))
                    try:
                        coords_C, time_C, n_theta_C, n_phi_C = extract_coords_from_tdm(
                            f['AhC.dir'][coord_dataset], time_index_ahc
                        )
                        x_C = coords_C[:, :, 0]
                        y_C = coords_C[:, :, 1]
                        x_flat = x_C.flatten()
                        y_flat = y_C.flatten()
                        ax_top_2.scatter(x_flat, y_flat, c='gray', alpha=0.3, s=52, edgecolors='none')
                    except:
                        pass

            # Then plot separate horizons A and B on top using smooth filled boundaries
            if 'AhA.dir' in f and coord_dataset in f['AhA.dir']:
                times_aha = f['AhA.dir'][coord_dataset]['index.dat'][:, 0]
                time_index = np.argmin(np.abs(times_aha - t_requested_B))

                coords_A_h, time_A_snap, n_theta_A_h, n_phi_A_h = extract_coords_from_tdm(
                    f['AhA.dir'][coord_dataset], time_index
                )
                # Plot horizon A as filled smooth boundary
                plot_smooth_horizon_boundary(ax_top_2, coords_A_h, colB, alpha=0.9)

                if 'AhB.dir' in f and coord_dataset in f['AhB.dir']:
                    coords_B_h, time_B_snap, n_theta_B_h, n_phi_B_h = extract_coords_from_tdm(
                        f['AhB.dir'][coord_dataset], time_index
                    )
                    # Plot horizon B as filled smooth boundary
                    plot_smooth_horizon_boundary(ax_top_2, coords_B_h, colB, alpha=0.9)

            ax_top_2.set_xlim(-3.5, 3.5)
            ax_top_2.set_ylim(-3.5, 3.5)
            ax_top_2.axis('off')

    # Panel 3: Plot 2D horizons at time tC (ax_top_3)
    # Plot common horizon in gray behind, then separate horizons A and B in colC
    t_requested_C = t_merger + tC

    if horizons_dump_path is not None and os.path.exists(horizons_dump_path):
        with h5py.File(horizons_dump_path, 'r') as f:
            coord_dataset = 'CoordsMeasurementFrame.tdm'

            # First plot common horizon in colC (green) if it exists
            if 'AhC.dir' in f and coord_dataset in f['AhC.dir']:
                times_ahc = f['AhC.dir'][coord_dataset]['index.dat'][:, 0]
                if t_requested_C >= times_ahc[0]:
                    time_index_ahc = np.argmin(np.abs(times_ahc - t_requested_C))
                    try:
                        coords_C, time_C, n_theta_C, n_phi_C = extract_coords_from_tdm(
                            f['AhC.dir'][coord_dataset], time_index_ahc
                        )
                        x_C = coords_C[:, :, 0]
                        y_C = coords_C[:, :, 1]
                        x_flat = x_C.flatten()
                        y_flat = y_C.flatten()
                        ax_top_3.scatter(x_flat, y_flat, c=colC, alpha=0.7, s=52, edgecolors='none')
                    except:
                        pass

            # Then plot separate horizons A and B on top (if they exist at this time)
            if 'AhA.dir' in f and coord_dataset in f['AhA.dir']:
                times_aha = f['AhA.dir'][coord_dataset]['index.dat'][:, 0]
                time_index = np.argmin(np.abs(times_aha - t_requested_C))

                try:
                    coords_A_h, time_A_snap, n_theta_A_h, n_phi_A_h = extract_coords_from_tdm(
                        f['AhA.dir'][coord_dataset], time_index
                    )
                    x_A_h = coords_A_h[:, :, 0]
                    y_A_h = coords_A_h[:, :, 1]
                    x_A_flat = x_A_h.flatten()
                    y_A_flat = y_A_h.flatten()
                    ax_top_3.scatter(x_A_flat, y_A_flat, c=colC, alpha=0.7, s=52, edgecolors='none')

                    if 'AhB.dir' in f and coord_dataset in f['AhB.dir']:
                        coords_B_h, time_B_snap, n_theta_B_h, n_phi_B_h = extract_coords_from_tdm(
                            f['AhB.dir'][coord_dataset], time_index
                        )
                        x_B_h = coords_B_h[:, :, 0]
                        y_B_h = coords_B_h[:, :, 1]
                        x_B_flat = x_B_h.flatten()
                        y_B_flat = y_B_h.flatten()
                        ax_top_3.scatter(x_B_flat, y_B_flat, c=colC, alpha=0.7, s=52, edgecolors='none')
                except (ValueError, IndexError):
                    # Separate horizons don't exist at this time (already merged)
                    pass

            ax_top_3.set_xlim(-3.5, 3.5)
            ax_top_3.set_ylim(-3.5, 3.5)
            ax_top_3.axis('off')

    plt.savefig('summary.pdf')
    plt.close()


if __name__ == "__main__":
    # Load the simulation data
    sim = load_sim()

    # Plot gravitational wave strain h_22 mode
    plot_strain(sim)

    # Plot gravitational wave frequency evolution
    plot_freq(sim)

    # Plot the 22 mode SNR
    plot_snr(sim)

    # Plot horizon trajectories and separation
    plot_horizons(sim)

    # Plot 3D horizon surfaces at specific times
    for t in np.arange(-15, 0.5, 1):
        plot_horizon_surfaces_3d(sim, t_rel=t, lev=3, fname=f'horizons_remnant_t{t}.pdf')

    # Create summary plot with layout
    plot_summary(sim)
