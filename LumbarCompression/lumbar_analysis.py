# ==========================================================
# Lumbar Compression + Trunk Angle Analysis (FINAL)
# Barefoot vs High Heels
# ==========================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------

BAREFOOT_DIR = "data/Barefoot"
HIGHHEELS_DIR = "data/HighHeels"

GAIT_POINTS = 100      # Normalize to 0–100% gait cycle
TRIM_PERCENT = 0.05    # Remove 5% at start and end of raw signal
STEADY_START = 10      # Use only 10%–90% gait (steady state)
STEADY_END = 90

# ----------------------------------------------------------
# PROCESS SINGLE TRIAL
# ----------------------------------------------------------

def process_trial(file_path):
    """
    Load TXT file and compute:
    - lumbar compression proxy (CV7–LV3 vertical displacement)
    - trunk inclination angle (CV7–LV3 vector vs vertical)
    """

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        engine="python",
        skip_blank_lines=True
    )

    # Remove empty rows
    df = df.dropna(how="all").reset_index(drop=True)

    # Check required columns exist
    required_cols = [
        "CV7_pos_Z", "LV3_pos_Z",
        "CV7_pos_X", "LV3_pos_X",
        "CV7_pos_Y", "LV3_pos_Y"
    ]
    for c in required_cols:
        if c not in df.columns:
            # If any key column missing, skip this trial
            return None

    # ----- Lumbar compression proxy (same idea as before) -----
    cv7_z = df["CV7_pos_Z"]
    lv3_z = df["LV3_pos_Z"]

    displacement = cv7_z - lv3_z
    displacement = displacement - displacement.mean()
    compression = np.abs(displacement.values)

    # ----- Trunk inclination angle (CV7–LV3) -----
    # Vector from LV3 -> CV7
    dx = df["CV7_pos_X"].values - df["LV3_pos_X"].values
    dy = df["CV7_pos_Y"].values - df["LV3_pos_Y"].values
    dz = df["CV7_pos_Z"].values - df["LV3_pos_Z"].values

    # Vertical unit vector ~ (0, 0, 1)
    # Angle between spine vector and vertical in degrees
    spine_norm = np.sqrt(dx**2 + dy**2 + dz**2)
    # Avoid division by zero
    spine_norm[spine_norm == 0] = np.nan
    cos_theta = dz / spine_norm
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    trunk_angle = np.degrees(np.arccos(cos_theta))

    # Skip very short trials
    if len(compression) < 50:
        return None

    # Trim start & end
    trim = int(TRIM_PERCENT * len(compression))
    compression = compression[trim:-trim]
    trunk_angle = trunk_angle[trim:-trim]

    return compression, trunk_angle

# ----------------------------------------------------------
# NORMALIZE TO GAIT CYCLE
# ----------------------------------------------------------

def normalize_gait(signal, points=GAIT_POINTS):
    x_old = np.linspace(0, 1, len(signal))
    x_new = np.linspace(0, 1, points)
    f = interp1d(x_old, signal, kind="linear")
    return f(x_new)

# ----------------------------------------------------------
# SELECT STEADY-STATE GAIT (10–90%)
# ----------------------------------------------------------

def select_steady_state(signal, start=STEADY_START, end=STEADY_END):
    n = len(signal)
    start_idx = int(start / 100 * n)
    end_idx = int(end / 100 * n)
    return signal[start_idx:end_idx]

# ----------------------------------------------------------
# LOAD CONDITION (BAREFOOT / HIGH HEELS)
# ----------------------------------------------------------

def load_condition(folder):
    compression_trials = []
    angle_trials = []

    for file in os.listdir(folder):
        if file.lower().endswith(".txt"):
            path = os.path.join(folder, file)

            result = process_trial(path)
            if result is None:
                continue

            compression, trunk_angle = result

            compression = normalize_gait(compression)
            trunk_angle = normalize_gait(trunk_angle)

            compression = select_steady_state(compression)
            trunk_angle = select_steady_state(trunk_angle)

            compression_trials.append(compression)
            angle_trials.append(trunk_angle)

    if len(compression_trials) == 0:
        return np.array([]), np.array([])

    return np.array(compression_trials), np.array(angle_trials)

# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

if __name__ == "__main__":

    print("Loading Barefoot trials...")
    bf_comp, bf_angle = load_condition(BAREFOOT_DIR)

    print("Loading High-Heel trials...")
    hh_comp, hh_angle = load_condition(HIGHHEELS_DIR)

    # Safety check
    if bf_comp.size == 0 or hh_comp.size == 0:
        print("ERROR: No valid trials after preprocessing.")
        exit()

    print("Barefoot trials used (comp, angle):", bf_comp.shape, bf_angle.shape)
    print("High-Heel trials used (comp, angle):", hh_comp.shape, hh_angle.shape)

    # Mean curves
    bf_comp_mean = bf_comp.mean(axis=0)
    hh_comp_mean = hh_comp.mean(axis=0)

    bf_angle_mean = bf_angle.mean(axis=0)
    hh_angle_mean = hh_angle.mean(axis=0)

    gait_axis = np.linspace(STEADY_START, STEADY_END, len(bf_comp_mean))

    # ------------------------------------------------------
    # PLOT: Lumbar compression
    # ------------------------------------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(gait_axis, bf_comp_mean, label="Barefoot", linewidth=2)
    plt.plot(gait_axis, hh_comp_mean, label="High Heels", linewidth=2)
    plt.xlabel("Gait Cycle (%) (Steady State)")
    plt.ylabel("Lumbar Compression (Normalized Proxy)")
    plt.title("Lumbar Compression: Barefoot vs High Heels")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # PLOT: Trunk inclination angle
    # ------------------------------------------------------
    plt.figure(figsize=(9, 5))
    plt.plot(gait_axis, bf_angle_mean, label="Barefoot", linewidth=2)
    plt.plot(gait_axis, hh_angle_mean, label="High Heels", linewidth=2)
    plt.xlabel("Gait Cycle (%) (Steady State)")
    plt.ylabel("Trunk Inclination Angle (deg)")
    plt.title("Trunk Inclination Angle: Barefoot vs High Heels")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # ------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------
    print("\n========= SUMMARY =========")
    print(f"Barefoot Peak Compression  : {np.nanmax(bf_comp_mean):.3f}")
    print(f"High-Heel Peak Compression : {np.nanmax(hh_comp_mean):.3f}")
    print(f"Barefoot Mean Trunk Angle  : {np.nanmean(bf_angle_mean):.3f} deg")
    print(f"High-Heel Mean Trunk Angle : {np.nanmean(hh_angle_mean):.3f} deg")
    print("===========================")
