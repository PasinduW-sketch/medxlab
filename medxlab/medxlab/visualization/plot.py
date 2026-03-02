"""
Visualization functions with robust error handling and professional styling.
"""

import numpy as np
import warnings

# Try to import matplotlib
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    warnings.warn("Matplotlib not installed. Plotting functions will not work.", ImportWarning)

# Try to import plotly for interactive plots
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


def set_plot_style(style='seaborn-v0_8-darkgrid'):
    """
    Set the global matplotlib style.
    
    Parameters:
    -----------
    style : str, optional
        Matplotlib style name. Default is 'seaborn-v0_8-darkgrid'
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("Matplotlib is required for plotting")
    
    try:
        plt.style.use(style)
    except:
        # Fallback to default if style not found
        plt.style.use('default')


def _downsample_if_needed(data, max_points=10000):
    """
    Downsample data if it exceeds max_points.
    
    Parameters:
    -----------
    data : ndarray
        Input data
    max_points : int
        Maximum number of points to plot
        
    Returns:
    --------
    ndarray
        Downsampled data
    indices : ndarray
        Indices of downsampled points
    """
    if len(data) > max_points:
        step = len(data) // max_points
        indices = np.arange(0, len(data), step)
        return data[indices], indices
    return data, np.arange(len(data))


def plot_signal(signal, time=None, unit='V', title='Signal', 
                interactive=False, downsample_limit=10000, figsize=(10, 6),
                show_grid=True, save_path=None):
    """
    Plot a time-domain signal with professional styling.
    
    Parameters:
    -----------
    signal : array_like
        Input signal (1-D or 2-D array)
    time : array_like, optional
        Time vector. If None, uses sample indices
    unit : str, optional
        Unit label for y-axis. Default is 'V'
    title : str, optional
        Plot title. Default is 'Signal'
    interactive : bool, optional
        Use Plotly for interactive plot. Default is False
    downsample_limit : int, optional
        Maximum points to plot. Default is 10000
    figsize : tuple, optional
        Figure size (width, height). Default is (10, 6)
    show_grid : bool, optional
        Show grid lines. Default is True
    save_path : str, optional
        Path to save figure. If None, figure is displayed
        
    Raises:
    -------
    ValueError
        If input is invalid
    ImportError
        If required plotting library is not installed
    """
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Input signal is empty")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Generate time vector if not provided
    if time is None:
        if signal.ndim == 1:
            time = np.arange(len(signal))
        else:
            time = np.arange(signal.shape[1])
    else:
        time = np.asarray(time)
    
    if interactive and PLOTLY_AVAILABLE:
        # Plotly interactive plot
        fig = go.Figure()
        
        if signal.ndim == 2:
            for i in range(signal.shape[0]):
                ch = signal[i]
                ch_ds, t_ds = _downsample_if_needed(ch, downsample_limit)
                fig.add_trace(go.Scatter(
                    x=time[:len(ch_ds)], 
                    y=ch_ds,
                    mode='lines',
                    name=f'Channel {i}'
                ))
        else:
            sig_ds, t_ds = _downsample_if_needed(signal, downsample_limit)
            fig.add_trace(go.Scatter(
                x=time[:len(sig_ds)], 
                y=sig_ds,
                mode='lines',
                name='Signal'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time' if time is not None else 'Samples',
            yaxis_title=f'Amplitude ({unit})',
            showlegend=signal.ndim == 2
        )
        
        if save_path:
            fig.write_html(save_path)
        else:
            fig.show()
            
    else:
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("Matplotlib is required for plotting. Install with: pip install matplotlib")
        
        if interactive and not PLOTLY_AVAILABLE:
            warnings.warn("Plotly not available, using Matplotlib instead", UserWarning)
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if signal.ndim == 2:
            for i in range(signal.shape[0]):
                ch = signal[i]
                ch_ds, t_ds = _downsample_if_needed(ch, downsample_limit)
                time_ds = time[:len(ch_ds)]
                ax.plot(time_ds, ch_ds, label=f'Channel {i}', linewidth=1.2)
            ax.legend()
        else:
            sig_ds, t_ds = _downsample_if_needed(signal, downsample_limit)
            time_ds = time[:len(sig_ds)]
            ax.plot(time_ds, sig_ds, linewidth=1.2, color='#1f77b4')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time' if time is not None else 'Samples', fontsize=12)
        ax.set_ylabel(f'Amplitude ({unit})', fontsize=12)
        
        if show_grid:
            ax.grid(True, alpha=0.3, linestyle='--')
        
        ax.set_xlim([time_ds[0], time_ds[-1]])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()


def plot_spectrum(freqs, power_db, title='Power Spectrum', 
                  interactive=False, figsize=(10, 6), save_path=None):
    """
    Plot a power spectrum with professional styling.
    
    Parameters:
    -----------
    freqs : array_like
        Frequency bins in Hz
    power_db : array_like
        Power values in dB
    title : str, optional
        Plot title
    interactive : bool, optional
        Use Plotly for interactive plot
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    freqs = np.asarray(freqs)
    power_db = np.asarray(power_db)
    
    if freqs.size == 0 or power_db.size == 0:
        raise ValueError("Frequency or power data is empty")
    
    if len(freqs) != len(power_db):
        raise ValueError("Frequency and power arrays must have same length")
    
    power_db = np.nan_to_num(power_db, nan=-100, posinf=-100, neginf=-100)
    
    if interactive and PLOTLY_AVAILABLE:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=freqs/1e6,  # Convert to MHz
            y=power_db,
            mode='lines',
            line=dict(width=1)
        ))
        fig.update_layout(
            title=title,
            xaxis_title='Frequency (MHz)',
            yaxis_title='Power (dB)'
        )
        if save_path:
            fig.write_html(save_path)
        else:
            fig.show()
    else:
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("Matplotlib is required for plotting")
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.plot(freqs/1e6, power_db, linewidth=1)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Frequency (MHz)', fontsize=12)
        ax.set_ylabel('Power (dB)', fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()


def plot_constellation(iq_signal, title='Constellation Diagram',
                       interactive=False, figsize=(8, 8), save_path=None):
    """
    Plot a constellation diagram for I/Q data.
    
    Parameters:
    -----------
    iq_signal : array_like
        Complex I/Q signal
    title : str, optional
        Plot title
    interactive : bool, optional
        Use Plotly for interactive plot
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    iq_signal = np.asarray(iq_signal)
    
    if iq_signal.size == 0:
        raise ValueError("I/Q signal is empty")
    
    if not np.iscomplexobj(iq_signal):
        raise ValueError("Signal must be complex for constellation plot")
    
    iq_signal = np.nan_to_num(iq_signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Downsample for visualization if needed
    if len(iq_signal) > 10000:
        indices = np.random.choice(len(iq_signal), 10000, replace=False)
        iq_signal = iq_signal[indices]
    
    I = np.real(iq_signal)
    Q = np.imag(iq_signal)
    
    if interactive and PLOTLY_AVAILABLE:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=I, y=Q,
            mode='markers',
            marker=dict(size=3, opacity=0.6)
        ))
        fig.update_layout(
            title=title,
            xaxis_title='In-phase (I)',
            yaxis_title='Quadrature (Q)',
            xaxis=dict(scaleanchor="y", scaleratio=1),
            width=600, height=600
        )
        if save_path:
            fig.write_html(save_path)
        else:
            fig.show()
    else:
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("Matplotlib is required for plotting")
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.scatter(I, Q, s=3, alpha=0.6, c='#1f77b4')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('In-phase (I)', fontsize=12)
        ax.set_ylabel('Quadrature (Q)', fontsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal')
        ax.axhline(y=0, color='k', linewidth=0.5)
        ax.axvline(x=0, color='k', linewidth=0.5)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        else:
            plt.show()


def plot_waterfall(spectrogram_data, freqs, times, title='Spectrogram',
                   figsize=(10, 6), save_path=None):
    """
    Plot a waterfall/spectrogram display.
    
    Parameters:
    -----------
    spectrogram_data : array_like
        2-D array of power values (time x frequency)
    freqs : array_like
        Frequency bins
    times : array_like
        Time bins
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("Matplotlib is required for plotting")
    
    spectrogram_data = np.asarray(spectrogram_data)
    
    if spectrogram_data.size == 0:
        raise ValueError("Spectrogram data is empty")
    
    if spectrogram_data.ndim != 2:
        raise ValueError(f"Spectrogram data must be 2-D, got {spectrogram_data.ndim}D")
    
    spectrogram_data = np.nan_to_num(spectrogram_data, nan=-100)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Convert to dB if not already
    if np.max(spectrogram_data) > 0:
        spectrogram_db = 10 * np.log10(spectrogram_data + 1e-12)
    else:
        spectrogram_db = spectrogram_data
    
    im = ax.imshow(spectrogram_db, aspect='auto', origin='lower', cmap='viridis',
                   extent=[freqs[0]/1e6, freqs[-1]/1e6, times[0], times[-1]])
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Frequency (MHz)', fontsize=12)
    ax.set_ylabel('Time (s)', fontsize=12)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Power (dB)', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_time_frequency(signal, fs, nfft=1024, overlap=512, 
                        title='Time-Frequency Analysis',
                        figsize=(10, 6), save_path=None):
    """
    Compute and plot spectrogram of a signal.
    
    Parameters:
    -----------
    signal : array_like
        Input signal
    fs : float
        Sampling frequency in Hz
    nfft : int, optional
        FFT length. Default is 1024
    overlap : int, optional
        Overlap between segments. Default is 512
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("Matplotlib is required for plotting")
    
    signal = np.asarray(signal)
    
    if signal.size == 0:
        raise ValueError("Signal is empty")
    
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    from scipy import signal as scipy_signal
    
    freqs, times, Sxx = scipy_signal.spectrogram(signal, fs, nperseg=nfft, noverlap=overlap)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Convert to dB
    Sxx_db = 10 * np.log10(Sxx + 1e-12)
    
    im = ax.pcolormesh(times, freqs/1e6, Sxx_db, shading='gouraud', cmap='viridis')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Time (s)', fontsize=12)
    ax.set_ylabel('Frequency (MHz)', fontsize=12)
    
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Power/Frequency (dB/Hz)', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_correlation(data1, data2, title='Cross-Correlation',
                     figsize=(10, 4), save_path=None):
    """
    Plot cross-correlation between two signals.
    
    Parameters:
    -----------
    data1 : array_like
        First signal
    data2 : array_like
        Second signal
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("Matplotlib is required for plotting")
    
    data1 = np.asarray(data1)
    data2 = np.asarray(data2)
    
    if data1.size == 0 or data2.size == 0:
        raise ValueError("Input data is empty")
    
    data1 = np.nan_to_num(data1, nan=0.0, posinf=0.0, neginf=0.0)
    data2 = np.nan_to_num(data2, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Compute cross-correlation
    correlation = np.correlate(data1, data2, mode='full')
    lags = np.arange(-len(data2) + 1, len(data1))
    
    # Downsample if needed
    if len(correlation) > 10000:
        step = len(correlation) // 10000
        correlation = correlation[::step]
        lags = lags[::step]
    
    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(lags, correlation, linewidth=1)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Lag', fontsize=12)
    ax.set_ylabel('Correlation', fontsize=12)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.axvline(x=0, color='r', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()


def plot_iq_data(i_signal, q_signal, time=None, title='I/Q Signals',
                 figsize=(12, 6), save_path=None):
    """
    Plot I and Q components of a signal.
    
    Parameters:
    -----------
    i_signal : array_like
        In-phase component
    q_signal : array_like
        Quadrature component
    time : array_like, optional
        Time vector
    title : str, optional
        Plot title
    figsize : tuple, optional
        Figure size
    save_path : str, optional
        Path to save figure
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("Matplotlib is required for plotting")
    
    i_signal = np.asarray(i_signal)
    q_signal = np.asarray(q_signal)
    
    if i_signal.size == 0 or q_signal.size == 0:
        raise ValueError("I or Q signal is empty")
    
    if len(i_signal) != len(q_signal):
        raise ValueError("I and Q signals must have same length")
    
    i_signal = np.nan_to_num(i_signal, nan=0.0, posinf=0.0, neginf=0.0)
    q_signal = np.nan_to_num(q_signal, nan=0.0, posinf=0.0, neginf=0.0)
    
    if time is None:
        time = np.arange(len(i_signal))
    else:
        time = np.asarray(time)
    
    # Downsample if needed
    if len(i_signal) > 10000:
        step = len(i_signal) // 10000
        i_signal = i_signal[::step]
        q_signal = q_signal[::step]
        time = time[::step]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
    
    ax1.plot(time, i_signal, 'b-', linewidth=1, label='I')
    ax1.set_ylabel('In-phase', fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.legend()
    
    ax2.plot(time, q_signal, 'r-', linewidth=1, label='Q')
    ax2.set_xlabel('Time', fontsize=12)
    ax2.set_ylabel('Quadrature', fontsize=12)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    else:
        plt.show()
