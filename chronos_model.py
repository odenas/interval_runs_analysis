import torch
import numpy as np
import matplotlib.pyplot as plt
from chronos import ChronosPipeline

def plot_chronos_multi_context(time_axis, reference_session, target_session, prediction_seconds=300):
    """
    Uses one full session and the start of another as context to forecast the end.
    """
    # 1. Initialize Pipeline
    pipeline = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-tiny",
        device_map="cpu",
        torch_dtype=torch.float32,
    )

    # 2. Split the Target Session
    split_idx = len(target_session) - prediction_seconds
    target_context = torch.tensor(target_session[:split_idx], dtype=torch.float32)
    ground_truth = target_session[split_idx:]
    
    # 3. Concatenate Historical Session + Current Partial Session
    # This creates a long 'memory' for the transformer
    hist_context = torch.tensor(reference_session, dtype=torch.float32)
    full_context = torch.cat([hist_context, target_context])

    # 4. Generate Forecast
    # Chronos will predict what follows after the end of 'full_context'
    forecast_samples = pipeline.predict(full_context, prediction_length=prediction_seconds, num_samples=25)
    
    forecast_np = forecast_samples[0].numpy()
    low, median, high = np.quantile(forecast_np, [0.1, 0.5, 0.9], axis=0)

    # 5. Visualization
    plt.figure(figsize=(14, 7))
    
    # We plot only the Target Session for visual clarity, 
    # but the model benefited from both.
    plt.plot(time_axis[:split_idx], target_session[:split_idx], 
             color='black', label='Target Session (Partial Context)', linewidth=1.5)
    
    plt.plot(time_axis[split_idx:], ground_truth, 
             color='blue', linestyle='--', label='Actual Reality', alpha=0.7)
    
    plt.plot(time_axis[split_idx:], median, 
             color='darkred', label='Chronos Median (Multi-Context)', linewidth=2.2)
    
    plt.fill_between(time_axis[split_idx:], low, high, 
                     color='red', alpha=0.15, label='80% Confidence Band')

    plt.axvline(time_axis[split_idx], color='gray', linestyle=':', label='Forecast Start')
    plt.title("Chronos Multi-Session Forecast: Historical Context + Current Session", fontsize=15)
    plt.xlabel("Time (seconds)")
    plt.ylabel("Heart Rate (bpm)")
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.2)
    plt.show()

# --- Execution ---
# Using session 0 as history to help predict session 1
# plot_chronos_multi_context(time_axis, aligned_data[1], aligned_data[2])