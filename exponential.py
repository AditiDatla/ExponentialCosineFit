import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter
import pandas as pd

# Improved data reading
def read_data(filename):
    """Read pendulum decay data from file"""
    filename = "c:\\Users\\Aditi\\Downloads\\DecayData.txt"
    times = []
    angles = []
    
    with open(filename, 'r') as f:
        for line in f:
            # Skip header lines
            if 'mass_B' in line or 't' in line or 'θ' in line:
                continue
                
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    t = float(parts[0])
                    theta = float(parts[1])
                    times.append(t)
                    angles.append(theta)
                except ValueError:
                    continue
    
    return np.array(times), np.array(angles)

# Exponential decay model
def exponential_decay(t, A, tau, offset):
    return A * np.exp(-t / tau) + offset

def damped_cosine(t, A, gamma, omega, phi, C):
    return A * np.exp(-gamma * t) * np.cos(omega * t + phi) + C


# IMPROVED PEAK DETECTION
def detect_peaks_robust(time, angle, plot_debug=False):
    """
    Robust peak detection for pendulum data
    """
    # 1. First, smooth the data slightly to reduce noise
    if len(angle) > 11:
        angle_smooth = savgol_filter(angle, 11, 3)  # 11-point window, 3rd order polynomial
    else:
        angle_smooth = angle
    
    # 2. Find peaks with adaptive parameters
    peaks_positive, properties_pos = find_peaks(
        angle_smooth, 
        height=0.05,  # Lower height threshold
        distance=3,   # Minimum distance between peaks
        prominence=0.02,  # Minimum prominence
        width=2       # Minimum width
    )
    
    peaks_negative, properties_neg = find_peaks(
        -angle_smooth, 
        height=0.05, 
        distance=3,
        prominence=0.02,
        width=2
    )
    
    # 3. Combine and sort peaks
    all_peaks = np.sort(np.concatenate([peaks_positive, peaks_negative]))
    
    # 4. Filter peaks to ensure they're actual maxima/minima in the original data
    filtered_peaks = []
    for peak in all_peaks:
        if peak < 2 or peak > len(angle) - 3:
            continue
            
        # Check if this is a local extremum in the original data
        window = angle[peak-2:peak+3]
        if peak in peaks_positive:
            # Should be a local maximum
            if angle[peak] == np.max(window):
                filtered_peaks.append(peak)
        else:
            # Should be a local minimum
            if angle[peak] == np.min(window):
                filtered_peaks.append(peak)
    
    filtered_peaks = np.array(filtered_peaks)
    
    # 5. Debug plot if requested
    if plot_debug:
        plt.figure(figsize=(12, 8))
        plt.plot(time, angle, 'b-', alpha=0.5, label='Original data')
        plt.plot(time, angle_smooth, 'g-', alpha=0.7, label='Smoothed data')
        plt.plot(time[filtered_peaks], angle[filtered_peaks], 'ro', 
                markersize=2, label=f'Detected peaks ({len(filtered_peaks)})')
        plt.xlabel('Time (s)')
        plt.ylabel('Angle (rad)')
        plt.title('Peak Detection Debug')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    return filtered_peaks

# Alternative: Zero-crossing based peak detection
def detect_peaks_zero_crossing(time, angle):
    """
    Detect peaks by finding zero crossings and local extrema
    """
    peaks = []
    
    # Find zero crossings
    zero_crossings = np.where(np.diff(np.sign(angle)))[0]
    
    # For each interval between zero crossings, find the extremum
    for i in range(len(zero_crossings) - 1):
        start_idx = zero_crossings[i]
        end_idx = zero_crossings[i + 1]
        
        segment = angle[start_idx:end_idx + 1]
        
        if len(segment) > 0:
            if angle[start_idx] > 0:  # Positive half-cycle
                peak_idx = start_idx + np.argmax(segment)
            else:  # Negative half-cycle
                peak_idx = start_idx + np.argmin(segment)
            
            # Only add if it's a proper peak (not too close to boundaries)
            if 2 < peak_idx < len(angle) - 3:
                peaks.append(peak_idx)
    
    return np.array(peaks)

# Manual peak detection with adjustable parameters
def detect_peaks_manual(time, angle, min_height=0.05, min_distance=5):
    """
    Manual peak detection with adjustable parameters
    """
    peaks = []
    n = len(angle)
    
    for i in range(2, n-2):
        # Check for local maximum
        if (angle[i] > angle[i-1] and angle[i] > angle[i+1] and 
            angle[i] > angle[i-2] and angle[i] > angle[i+2] and
            abs(angle[i]) > min_height):
            
            # Check distance from previous peak
            if len(peaks) == 0 or (time[i] - time[peaks[-1]]) > min_distance * (time[1] - time[0]):
                peaks.append(i)
        
        # Check for local minimum
        elif (angle[i] < angle[i-1] and angle[i] < angle[i+1] and 
              angle[i] < angle[i-2] and angle[i] < angle[i+2] and
              abs(angle[i]) > min_height):
            
            # Check distance from previous peak
            if len(peaks) == 0 or (time[i] - time[peaks[-1]]) > min_distance * (time[1] - time[0]):
                peaks.append(i)
    
    return np.array(peaks)

# Main analysis with improved peak detection
def analyze_pendulum_decay_improved(filename):
    # Read data
    time, angle = read_data(filename)
    
    print("Pendulum Decay Analysis - Improved Peak Detection")
    print("=" * 60)
    print(f"Data points: {len(time)}")
    print(f"Time range: {time[0]:.2f} to {time[-1]:.2f} seconds")
    print(f"Angle range: {angle.min():.4f} to {angle.max():.4f} rad")
    
    # Try different peak detection methods
    print("\nTrying different peak detection methods...")
    
    # Method 1: Robust detection
    peaks1 = detect_peaks_robust(time, angle, plot_debug=True)
    print(f"Method 1 (Robust): {len(peaks1)} peaks")
    
    # Method 2: Zero crossing
    peaks2 = detect_peaks_zero_crossing(time, angle)
    print(f"Method 2 (Zero-crossing): {len(peaks2)} peaks")
    
    # Method 3: Manual with adjustable parameters
    peaks3 = detect_peaks_manual(time, angle, min_height=0.02, min_distance=3)
    print(f"Method 3 (Manual): {len(peaks3)} peaks")
    
    # Let user choose or use the method with most peaks
    peak_methods = [peaks1, peaks2, peaks3]
    method_names = ['Robust', 'Zero-crossing', 'Manual']
    
    # Use the method that found the most peaks
    best_method_idx = np.argmax([len(p) for p in peak_methods])
    best_peaks = peak_methods[best_method_idx]
    best_method_name = method_names[best_method_idx]
    
    # ensure sorted
    best_peaks = np.sort(best_peaks)
    
    print(f"\nSelected method: {best_method_name} with {len(best_peaks)} peaks")
    
    if len(best_peaks) < 4:
        print("WARNING: Very few peaks detected. Trying more sensitive parameters...")
        # Try with more sensitive settings
        best_peaks = detect_peaks_manual(time, angle, min_height=0.01, min_distance=2)
        best_peaks = np.sort(best_peaks)
        print(f"Sensitive method found: {len(best_peaks)} peaks")
    
    # ---------------------
    # KEEP ALL DETECTED POINTS (unchanged)
    # ---------------------
    peak_times_all = time[best_peaks]
    peak_angles_all = angle[best_peaks]   # signed angles (maxima and minima)

    # ---------------------
# DAMPED COSINE FIT (whole signal) - integrated
# ---------------------
    print("\n=== Performing damped cosine fit ===")
    try:
        def damped_cosine(t, A, tau, omega, phi):
            return (A * np.exp(-t/tau)) * np.cos(omega*t + phi)

        # Initial guesses (use exponential + peak spacing)
        A0 = np.max(angle) - np.min(angle)
        tau0 = tau_fit if tau_fit > 0 else 50.0
        omega0 = 2 * np.pi / (np.mean(np.diff(peak_times_all)) * 2) if len(peak_times_all) > 1 else 6.0
        phi0 = 0.0

        p0_cos = [A0, tau0, omega0, phi0]

        popt_cos, pcov_cos = curve_fit(damped_cosine, time, angle, p0=p0_cos, maxfev=20000)
        A_fit_cos, tau_fit_cos, omega_fit, phi_fit = popt_cos
        perr_cos = np.sqrt(np.diag(pcov_cos))
        A_err_cos, tau_err_cos, omega_err, phi_err = perr_cos

        print(f"Damped Cosine Fit Params:")
        print(f"  A      = {A_fit_cos:.4f} ± {A_err_cos:.4f}")
        print(f"  tau    = {tau_fit_cos:.4f} ± {tau_err_cos:.4f}")
        print(f"  omega  = {omega_fit:.4f} ± {omega_err:.4f}")
        print(f"  phi    = {phi_fit:.4f} ± {phi_err:.4f}")

        # Add to Figure 1 (main oscillation graph)
        fit_cos_line = damped_cosine(t_fit_line, *popt_cos)
        plt.plot(t_fit_line, fit_cos_line, 'r--', linewidth=2, label='Damped cosine fit')

    except Exception as e:
        print(f"Damped cosine fit failed: {e}")
        A_fit_cos = tau_fit_cos = omega_fit = phi_fit = 0
        A_err_cos = tau_err_cos = omega_err = phi_err = np.nan


    # ---------------------
    # IDENTIFY MAXIMA among best_peaks (for FIT ONLY) - improved with threshold
    # ---------------------
    neigh = 2               # how many samples on each side to check for a local max
    max_threshold = -1.6    # all maxima used for the fit should be > this (roughly -1.6 rad)

    maxima_mask = []
    for idx in best_peaks:
        # define a small neighborhood around the candidate peak
        left = max(0, idx - neigh)
        right = min(len(angle) - 1, idx + neigh)
        window = angle[left:right+1]

        # Local-max test: candidate must be the maximum in that neighborhood
        is_local_max = angle[idx] >= np.max(window)

        # Amplitude threshold test (user-provided rough cut)
        is_above_thresh = angle[idx] > max_threshold

        maxima_mask.append(bool(is_local_max and is_above_thresh))

    maxima_mask = np.array(maxima_mask, dtype=bool)

    # Build maxima arrays (for the fit)
    peak_times_max = peak_times_all[maxima_mask]
    peak_angles_max = peak_angles_all[maxima_mask]
    envelope_amplitudes_max = peak_angles_max.copy()

    # If we don't have enough maxima, relax the threshold stepwise
    if len(peak_times_max) < 3:
        print(f"Only {len(peak_times_max)} maxima found with threshold {max_threshold:.2f}. Relaxing threshold...")
        relax_steps = [-1.8, -2.0, -2.5, -10.0]  # last step effectively disables threshold
        for t in relax_steps:
            temp_mask = []
            for idx in best_peaks:
                left = max(0, idx - neigh)
                right = min(len(angle) - 1, idx + neigh)
                window = angle[left:right+1]
                is_local_max = angle[idx] >= np.max(window)
                is_above_thresh = angle[idx] > t
                temp_mask.append(bool(is_local_max and is_above_thresh))
            temp_mask = np.array(temp_mask, dtype=bool)
            peak_times_max = peak_times_all[temp_mask]
            peak_angles_max = peak_angles_all[temp_mask]
            if len(peak_times_max) >= 3:
                print(f"Relaxed threshold to {t:.2f}, found {len(peak_times_max)} maxima.")
                envelope_amplitudes_max = peak_angles_max.copy()
                break

    # Final fallback: if still too few maxima, use positive-valued peaks
    if len(peak_times_max) < 3:
        print("Still too few maxima after relaxing thresholds — falling back to positive-valued peaks.")
        pos_mask = peak_angles_all > 0
        peak_times_max = peak_times_all[pos_mask]
        peak_angles_max = peak_angles_all[pos_mask]
        envelope_amplitudes_max = peak_angles_max.copy()

    # envelope amplitudes used for fit (should be positive)
    envelope_amplitudes_max = peak_angles_max if len(peak_angles_max) > 0 else np.array([])
    
    # set defaults
    A_fit = tau_fit = offset_fit = Q_factor = avg_period = 0
    
    # Fit exponential decay only to maxima
    pcov = None
    if len(peak_times_max) >= 3:
        try:
            A_guess = np.max(envelope_amplitudes_max)
            tau_guess = (peak_times_max[-1] - peak_times_max[0]) / 3.0
            p0 = [A_guess, tau_guess, 0.0]
            
            popt, pcov = curve_fit(exponential_decay, peak_times_max, envelope_amplitudes_max, p0=p0, maxfev=10000)
            A_fit, tau_fit, offset_fit = popt

            
            
            print(f"\nExponential Fit Results (using maxima):")
            print(f"Initial amplitude: {A_fit:.4f} rad")
            print(f"Decay constant (τ): {tau_fit:.4f} s")
            
            # Calculate Q factor and period using maxima timing differences
            if len(peak_times_max) >= 3:
                periods = np.diff(peak_times_max)  # maxima -> full periods
                if len(periods) > 0:
                    avg_period = np.mean(periods)
                    Q_factor = np.pi * tau_fit / avg_period
                    perr = np.sqrt(np.diag(pcov))
                    A_err, tau_err, offset_err = perr

    # Period uncertainty (std error of the mean)
                    period_err = np.std(periods, ddof=1) / np.sqrt(len(periods)) if len(periods) > 1 else np.nan

    # Q-factor uncertainty propagation
                    Q_err = Q_factor * np.sqrt((tau_err/tau_fit)**2 + (period_err/avg_period)**2) if tau_fit > 0 and avg_period > 0 else np.nan
                    
                    print(f"\nOscillation Parameters (from maxima):")
                    print(f"Frequency: {1/avg_period:.4f} Hz")
                    print(f"Period: {avg_period:.4f} ± {period_err:.4f} s")
                    print(f"Q factor: {Q_factor:.4f} ± {Q_err:.4f}")
                    print(f"Tau Error: {tau_fit:.45} ± {tau_err: 4f}")
        
        except Exception as e:
            print(f"Curve fitting failed on maxima: {e}")
            # fallback to linear fit of log(amplitude) on maxima
            try:
                valid_mask = envelope_amplitudes_max > 0
                log_amps = np.log(envelope_amplitudes_max[valid_mask])
                times_valid = peak_times_max[valid_mask]
                
                slope, intercept = np.polyfit(times_valid, log_amps, 1)
                tau_fit = -1.0 / slope
                A_fit = np.exp(intercept)
                
                print(f"\nLinear Fit to Log(Amplitude) (maxima fallback):")
                print(f"τ = {tau_fit:.4f} s, A = {A_fit:.4f} rad")
            except Exception as ee:
                print("All fitting methods on maxima failed:", ee)
                tau_fit = A_fit = 0
    
    else:
        print("Insufficient maxima for fitting. No fit performed.")
    
    # ---------------------
    # PLOTTING - polished 3-panel figure
    # ---------------------
    # Fit minima separately (real exponential fit to minima data)
    minima_mask = peak_angles_all < 0  # negative peaks
    peak_times_min = peak_times_all[minima_mask]
    peak_angles_min = peak_angles_all[minima_mask]

    A_fit_min = tau_fit_min = offset_fit_min = 0
    pcov_min = None
    if len(peak_times_min) >= 3:
        try:
            # initial guesses (keep sign consistent with data)
            A_guess_min = np.min(peak_angles_min)
            tau_guess_min = (peak_times_min[-1] - peak_times_min[0]) / 3.0
            p0_min = [A_guess_min, tau_guess_min, 0.0]
            popt_min, pcov_min = curve_fit(exponential_decay, peak_times_min, peak_angles_min, p0=p0_min, maxfev=10000)
            A_fit_min, tau_fit_min, offset_fit_min = popt_min
            print(f"\nExponential Fit Results (using minima):")
            print(f"Initial amplitude (minima fit): {A_fit_min:.4f} rad")
            print(f"Decay constant (τ) minima: {tau_fit_min:.4f} s")
        except Exception as e:
            print("Minima fitting failed:", e)
            pcov_min = None





    # Prepare fit uncertainties if available
    def get_errors(cov):
        if cov is None:
            return (np.nan, np.nan, np.nan)
        with np.errstate(all='ignore'):
            errs = np.sqrt(np.abs(np.diag(cov)))
        # If diag contained zeros or negative due to failure, clip
        errs = [float(e) if np.isfinite(e) else np.nan for e in errs]
        # ensure length 3
        while len(errs) < 3:
            errs.append(np.nan)
        return tuple(errs[:3])

    A_err, tau_err, offset_err = get_errors(pcov)
    A_err_min, tau_err_min, offset_err_min = get_errors(pcov_min)

    # plotting
    plt.figure(figsize=(12, 10))

    # top: full oscillations (black)
    plt.subplot(3, 1, 1)
    plt.plot(time, angle, 'k-', linewidth=1)
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (rad)')
    plt.title('Pendulum Oscillations')
    plt.grid(True, alpha=0.3)

    # middle: peaks (black) with error bars; fits in red
    plt.subplot(3, 1, 2)
    # black points + uncertainties
    yerr_val = 8.7266463e-6
    xerr_val = 0.00833333333
    # use maxima times/amplitudes as the primary envelope scatter
    if len(peak_times_max) > 0:
        plt.errorbar(peak_times_max, envelope_amplitudes_max,
                     xerr=xerr_val, yerr=yerr_val, fmt='ko', capsize=2, label='Peaks ± unc')

    # plot maxima fit (red)
    t_fit = np.linspace(min(time), max(time), 1000)
    if len(peak_times_max) >= 3 and tau_fit != 0:
        fit_max = exponential_decay(t_fit, A_fit, tau_fit, offset_fit)
        plt.plot(t_fit, fit_max, 'r-', linewidth=2, label='Maxima fit')

  
    # === Main Oscillation Graph with Maxima Fit (Figure 1 style) ===
    plt.figure(figsize=(10, 5))
    plt.plot(time, angle, 'b-', alpha=0.7, linewidth=1, label='Pendulum angle (rad)')

    # Exponential fit line
    t_fit_line = np.linspace(min(time), max(time), 1000)
    fit_line = exponential_decay(t_fit_line, A_fit, tau_fit, offset_fit)
    plt.plot(t_fit_line, fit_line, 'k-', linewidth=2, label='Exponential fit')

    plt.errorbar(
    peak_times_max, envelope_amplitudes_max,
    xerr=xerr_val, yerr=yerr_val,
    fmt='ko', markersize=2, capsize=2,
    label='Maxima ± uncertainty'
)

    plt.xlabel("Time (s)", fontsize=20)
    plt.ylabel("Angle (rad)", fontsize=20)
    plt.title("Pendulum Time vs. Angle", fontsize=20)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


    # === Residuals Graph (Figure 2 style, bottom panel) ===
    fitted_vals = exponential_decay(peak_times_max, A_fit, tau_fit, offset_fit)
    residuals = envelope_amplitudes_max - fitted_vals

    plt.figure(figsize=(10, 4))
    plt.errorbar(peak_times_max, residuals,
                xerr=xerr_val, yerr=yerr_val,
                fmt='o', color='purple', markersize=2, capsize=2, label='Residuals ± uncertainty')

    # Connect each point to baseline
    for t, r in zip(peak_times_max, residuals):
        plt.plot([t, t], [0, r], color='gray', linewidth=0.5)

    plt.axhline(0, color='k', linestyle='--')
    plt.xlabel("Time (s)", fontsize=20)
    plt.ylabel("Residual (rad)", fontsize=20)
    plt.title("Residuals of Trend", fontsize=20)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


    # === Final Equation Output (with uncertainties, LaTeX-like form) ===
    print("\nFinal Envelope Equation:")
    print(r"A(t) = ({:.3f} ± {:.3f}) exp[-t / ({:.1f} ± {:.1f})] + ({:.3f} ± {:.3f})".format(
        A_fit, A_err, tau_fit, tau_err, offset_fit, offset_err
    ))


    # Return both all-peaks and maxima info (plus fits)
    return {
        'time': time,
        'angle': angle,
        'peaks': best_peaks,                   # indices of all detected peaks (unchanged)
        'peak_times': peak_times_all,
        'peak_amplitudes': peak_angles_all,    # signed amplitudes
        'upper_peak_times': peak_times_max,    # maxima used for fitting
        'upper_peak_amplitudes': envelope_amplitudes_max,
        'tau': tau_fit,
        'Q_factor': Q_factor,
        'period': avg_period,
        'maxima_fit_params': (A_fit, tau_fit, offset_fit),
        'maxima_fit_errors': (A_err, tau_err, offset_err),
        'minima_fit_params': (A_fit_min, tau_fit_min, offset_fit_min),
        'minima_fit_errors': (A_err_min, tau_err_min, offset_err_min)
    }

# Run the improved analysis
if __name__ == "__main__":
    results = analyze_pendulum_decay_improved('BDatla.txt')
    
    if results and len(results['peaks']) > 0:
        # Save peak data
        output_data = np.column_stack((results['peak_times'], results['peak_amplitudes']))
        np.savetxt('improved_peak_analysis.txt', output_data, 
                   header='Time(s) Amplitude(rad)', fmt='%.6f')
        print(f"\nPeak data saved to 'improved_peak_analysis.txt'")