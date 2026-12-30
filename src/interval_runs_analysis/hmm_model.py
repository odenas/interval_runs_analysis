import pandas as pd
import numpy as np
import glob
from scipy.signal import correlate, find_peaks
import matplotlib.pyplot as plt

import numpy as np
from scipy.signal import correlate
import pandas as pd
import numpy as np
from scipy.signal import find_peaks
import numpy as np
from scipy.signal import find_peaks

import numpy as np
from hmmlearn import hmm
import pandas as pd
import numpy as np
from scipy.signal import medfilt



def read_csv(file):        
    df = pd.read_csv(file, skiprows=2).iloc[:, 1:3]
    if '2025-12-24' in file.stem:
        pad_df = df.head(110)
        df = pd.concat([pad_df, df])
    td = pd.to_timedelta(df['Time'])
    df['Time_sec'] = td.dt.total_seconds()
    return df



def load_preprocess_and_filter(file_paths, kernel_size=11, n_drop=0):
    """
    1. Loads CSVs and drops the first N data points.
    2. Resets time so the first remaining point is t=0.
    3. Interpolates to a common grid and applies a Median Filter.
    """
    processed_dfs = []
    max_duration = 0
    
    # Pass 1: Load, Drop, and find global max time
    for file in file_paths:
        df = read_csv(file)
        
        # --- Constraint: Drop first N points ---
        if n_drop > 0:
            df = df.iloc[n_drop:].reset_index(drop=True)
            
        # Convert Time to seconds
        df['Time_sec'] = pd.to_timedelta(df['Time']).dt.total_seconds()
        
        # Shift Time_sec so that the first point after dropping is t=0
        # This ensures all sessions align at the same relative start point
        df['Time_sec'] = df['Time_sec'] - df['Time_sec'].iloc[0]
        
        if df['Time_sec'].max() > max_duration:
            max_duration = df['Time_sec'].max()
            
        processed_dfs.append(df)
    
    common_time = np.arange(0, int(max_duration) + 1, 1)
    data_list = []
    
    for df in processed_dfs:
        # Interpolate HR onto the common grid
        hr_interp = np.interp(common_time, df['Time_sec'], df['HR (bpm)'])
        
        # Apply Median Filtering to handle Type 1 errors (substantial jitters)
        hr_cleaned = medfilt(hr_interp, kernel_size=kernel_size)
        
        data_list.append(hr_cleaned)
        
    return common_time, np.array(data_list)



# def load_and_preprocess(file_paths, skip_head):
#     """
#     Handles variable-length sessions by finding the global max time 
#     and interpolating each session onto that master grid.
#     """
#     raw_dfs = []
#     max_duration = 0
    
#     # First pass: Load data and find the maximum time across all files
#     for file in file_paths:
#         df = read_csv(file)
#         # Convert hh:mm:ss to total seconds
#         df['Time_sec'] = pd.to_timedelta(df['Time']).dt.total_seconds()
        
#         current_max = df['Time_sec'].max()
#         if current_max > max_duration:
#             max_duration = current_max
            
#         raw_dfs.append(df)
    
#     # Create a master time grid from 0 to the longest session duration
#     # Using 1-second intervals (1Hz)
#     common_time = np.arange(0, int(max_duration) + 1, 1)
    
#     data_list = []
#     for df in raw_dfs:
#         # Interpolate HR onto the common grid. 
#         # For sessions shorter than max_duration, we fill with NaN or 0.
#         # np.interp usually repeats the last value if we don't specify left/right
#         hr_interp = np.interp(common_time, df['Time_sec'], df['HR (bpm)'], left=np.nan, right=np.nan)
#         data_list.append(hr_interp)
    
#     return common_time[skip_head: ], np.array(data_list)[:,skip_head:]


from scipy.signal import medfilt

def clean_heart_rate(hr_matrix, kernel_size=11):
    """
    Applies a median filter to remove large spikes while preserving transitions.
    kernel_size should be an odd integer (e.g., 11 or 15 for 1Hz data).
    """
    cleaned_data = np.zeros_like(hr_matrix)
    
    for i in range(hr_matrix.shape[0]):
        # fillna to prevent medfilt from propagating NaNs
        series = pd.Series(hr_matrix[i]).interpolate(limit_direction='both').values
        # medfilt removes the 10-15 step substantial jitters
        cleaned_data[i] = medfilt(series, kernel_size=kernel_size)
        
    return cleaned_data


import pandas as pd
import numpy as np
from scipy.signal import find_peaks


# Helper from previous step
def linear_shift(arr, shift):
    result = np.full_like(arr, np.nan)
    if shift > 0:
        if shift < len(arr):
            result[shift:] = arr[:-shift]
    elif shift < 0:
        if abs(shift) < len(arr):
            result[:shift] = arr[-shift:]
    else:
        result = arr
    return result



def get_peak_based_shifts(data_matrix, distance=200):
    """
    Finds the first major peak in each session and calculates the shift
    required to align them to a common reference point.
    """
    n_sessions = data_matrix.shape[0]
    first_peak_indices = []

    for i in range(n_sessions):
        series = data_matrix[i]
        # Clean NaNs for peak detection
        clean_series = np.nan_to_num(series, nan=np.nanmin(series))
        
        # Detect peaks: looking for the 4 main interval peaks
        # prominence=10 ensures we ignore small HR jitters
        peaks, _ = find_peaks(clean_series, distance=distance, prominence=10)
        
        if len(peaks) > 0:
            # We use the 1st peak as the anchor point for alignment
            first_peak_indices.append(peaks[-1])
        else:
            # Fallback if no peaks found
            first_peak_indices.append(0)

    # We want to align everyone to the 'average' start time of the first peak
    target_anchor = int(np.mean(first_peak_indices))
    
    # Calculate the shift for each session
    shifts = [target_anchor - p for p in first_peak_indices]
    return shifts

def apply_peak_alignment(common_time, data_matrix):
    """
    Executes the peak-based alignment and returns the shifted matrix.
    """
    shifts = get_peak_based_shifts(data_matrix)
    aligned_matrix = np.full_like(data_matrix, np.nan)
    
    for i in range(data_matrix.shape[0]):
        aligned_matrix[i] = linear_shift(data_matrix[i], shifts[i])
        
    return aligned_matrix, shifts







def build_constrained_hmm(n_components, init_lows=130, init_highs=150, init_cool=100):
    # 9 states: (Low, High, ..., Low, High, Cooldown)
    model = hmm.GaussianHMM(n_components=n_components, covariance_type="full", init_params='')
    
    # --- Constraint: Initialize Means with Intensity Logic ---
    # We set 'Low' states to ~120 and 'High' states to ~160
    initial_means = []
    for i in range(model.n_components - 1):
        if i % 2 == 0: # Low states (0, 2, 4, 6)
            initial_means.append([init_lows])
        else: # High states (1, 3, 5, 7)
            initial_means.append([init_highs])
    initial_means.append([init_cool])
    model.means_ = np.array(initial_means)

    # --- Strict Transition Matrix (Same as before) ---
    stay_p = 0.95
    trans_mat = np.zeros((model.n_components, model.n_components))
    for i in range(model.n_components - 1):
        trans_mat[i, i] = stay_p
        trans_mat[i, i+1] = 1 - stay_p
    trans_mat[model.n_components - 1, model.n_components - 1] = 1.0
    model.transmat_ = trans_mat
    
    start_prob = np.zeros((model.n_components,))
    start_prob[0] = 1
    model.startprob_ = start_prob 
    return model



def fit_and_align_hmm(model, aligned_data):
    # Reshape data for hmmlearn (N_samples, N_features)
    # We concatenate all sessions into one long sequence for training
    observeddata = aligned_data.reshape(-1, 1)
    lengths = [aligned_data.shape[1]] * aligned_data.shape[0]
    
    #model = build_constrained_hmm(aligned_data.shape[0])
    
    # Clean NaNs for training
    observeddata = np.nan_to_num(observeddata, nan=np.nanmean(observeddata))
    
    model.fit(observeddata, lengths=lengths)
    
    # Decode states for each session
    all_states = []
    for session in aligned_data:
        session_clean = np.nan_to_num(session.reshape(-1, 1), nan=np.nanmean(session))
        _, states = model.decode(session_clean)
        all_states.append(states)
        
    return np.array(all_states), model





import matplotlib.pyplot as plt
import matplotlib.cm as cm

def plot_hmm_decoded_analysis(common_time, aligned_data, all_states, n_components, filenames=None):
    """
    Plots the heart rate sessions with background shading based on HMM states.
    """
    n_sessions = aligned_data.shape[0]
    colors = cm.get_cmap('tab10', n_sessions)
    # States: 0, 2, 4, 6 (Low/Cool) vs 1, 3, 5 (High)
    state_colors = (["green", "red"] * int((n_components - 1) / 2)) + ["blue"]

    
    # We will plot a representative session (e.g., the first one) to show states
    fig, axes = plt.subplots(nrows=n_sessions, figsize=(15, 8))

    for session_i, (ax, states) in enumerate(zip(axes, all_states)):
        # 1. Shade the background based on the HMM states
        for i in range(len(states) - 1):
            # Determine color: High Intensity = Red, Low Intensity = Green
            state_color = state_colors[states[i]]
            ax.axvspan(common_time[i], common_time[i+1], color=state_color, alpha=0.05)

        # 2. Plot individual sessions
        ax.plot(common_time, aligned_data[session_i], color=colors(session_i), 
                alpha=0.6, linewidth=1.5, label=filenames[session_i] if filenames else f"S{session_i+1}")
        ax.set_ylabel("Heart Rate (bpm)")
        ax.legend(loc='upper right', ncol=2, fontsize='small')
        ax.grid(True, linestyle=':', alpha=0.4)
    ax.set_xlabel("Time (seconds)")

    # 3. Plot the Mean Line
    # mean_hr = np.nanmean(aligned_data, axis=0)
    # ax.plot(common_time, mean_hr, color='black', linewidth=3, label='Global Mean')

    fig.suptitle("HMM-Decoded Workout Phases", fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.show()



import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as ticker
import numpy as np

def plot_alignment_comparison(common_time, raw_data, aligned_data, filenames):
    """
    Creates a two-panel comparison showing data before and after peak-based alignment.
    """
    n_sessions = raw_data.shape[0]
    colors = cm.get_cmap('tab10', n_sessions)
    
    def apply_workout_grid(ax):
        # Major ticks every 240 seconds (4 minutes)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(240))
        # Minor ticks every 60 seconds (1 minute)
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(60))
        
        # Grid styling
        ax.grid(which='major', color='#333333', linestyle='-', linewidth=1.2, alpha=0.5)
        ax.grid(which='minor', color='#999999', linestyle='--', linewidth=0.7, alpha=0.3)
        
        # Draw vertical lines for intensity transitions (Optional but helpful)
        # 180s = first high intensity starts, 240s = first recovery starts
        for start_sec in range(0, int(common_time.max()), 240):
            ax.axvspan(start_sec + 180, start_sec + 240, color='red', alpha=0.05, label='High Intensity' if start_sec==0 else "")


    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 4), sharex=True)
    
    # --- Subplot 1: Before Alignment ---
    for i in range(n_sessions):
        ax1.plot(common_time, raw_data[i], color=colors(i), alpha=0.6, linewidth=1, label=filenames[i])
    
    # Calculate unaligned mean for comparison
    ax1.plot(common_time, np.nanmean(raw_data, axis=0), color='black', linewidth=2.5, label='Unaligned Mean')
    
    ax1.set_title("Before Alignment: Raw Heart Rate Data (Variable Starts)")
    ax1.set_ylabel("HR (bpm)")
    apply_workout_grid(ax1)
    # ax1.grid(True, linestyle=':', alpha=0.5)
    # ax1.legend(loc='upper right', fontsize='x-small', ncol=2)

    # --- Subplot 2: After Alignment ---
    for i in range(n_sessions):
        ax2.plot(common_time, aligned_data[i], color=colors(i), alpha=0.6, linewidth=1, label=filenames[i])
    
    # Calculate aligned mean (The Consensus Signal)
    ax2.plot(common_time, np.nanmean(aligned_data, axis=0), color='black', linewidth=2.5, label='Aligned Mean')
    
    ax2.set_title("After Alignment: Peak-Synchronized Data")
    ax2.set_xlabel("Time (seconds)")
    ax2.set_ylabel("HR (bpm)")
    apply_workout_grid(ax2)
    # ax2.grid(True, linestyle=':', alpha=0.5)
    # ax2.legend(loc='upper right', fontsize='x-small', ncol=2)
    
    return fig, (ax1, ax2)
