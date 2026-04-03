# gait_generator.py
# ----------------------------------------------------------
# Generate a random gait trial TXT (Barefoot or HighHeels)
# ----------------------------------------------------------

import os
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

def generate_synthetic_trial(path, condition="Barefoot", n_frames=200):
    """
    Generate a random gait cycle trial with CV7–LV3 kinematics.
    condition: "Barefoot" or "HighHeels"
    """
    t = np.linspace(0, 2 * np.pi, n_frames)

    base_cv7_z = 1300.0
    base_lv3_z = 950.0

    if condition.lower() == "barefoot":
        amp = 15.0          # larger vertical motion
        forward_shift = 0.0 # less trunk lean
    else:
        amp = 6.0           # smaller vertical motion
        forward_shift = 40.0  # CV7 further forward in X

    # --- Z positions (vertical) ---
    cv7_z = base_cv7_z + amp * np.sin(t) + RNG.normal(0, 1.0, size=n_frames)
    lv3_z = base_lv3_z + 0.3 * amp * np.sin(t + 0.2) + RNG.normal(0, 1.0, size=n_frames)

    # --- X,Y positions ---
    lv3_x = 970 + RNG.normal(0, 2.0, size=n_frames)
    lv3_y = 290 + RNG.normal(0, 1.0, size=n_frames)

    cv7_x = lv3_x + 25 + forward_shift + RNG.normal(0, 2.0, size=n_frames)
    cv7_y = lv3_y + 10 + RNG.normal(0, 1.0, size=n_frames)

    # Other markers (not used in analysis, but keep format)
    tv2_x = cv7_x - 10
    tv2_y = cv7_y + 2
    tv2_z = cv7_z - 20

    mai_x = cv7_x - 60
    mai_y = cv7_y + 6
    mai_z = cv7_z - 140

    lv1_x = lv3_x - 15
    lv1_y = lv3_y + 5
    lv1_z = lv3_z + 20

    lv5_x = lv3_x + 5
    lv5_y = lv3_y + 5
    lv5_z = lv3_z - 20

    df = pd.DataFrame({
        "CV7_pos_X": cv7_x,
        "CV7_pos_Y": cv7_y,
        "CV7_pos_Z": cv7_z,
        "TV2_pos_X": tv2_x,
        "TV2_pos_Y": tv2_y,
        "TV2_pos_Z": tv2_z,
        "MAI_pos_X": mai_x,
        "MAI_pos_Y": mai_y,
        "MAI_pos_Z": mai_z,
        "LV1_pos_X": lv1_x,
        "LV1_pos_Y": lv1_y,
        "LV1_pos_Z": lv1_z,
        "LV3_pos_X": lv3_x,
        "LV3_pos_Y": lv3_y,
        "LV3_pos_Z": lv3_z,
        "LV5_pos_X": lv5_x,
        "LV5_pos_Y": lv5_y,
        "LV5_pos_Z": lv5_z,
    })

    df.to_csv(path, sep="\t", index=False)
    print(f"Synthetic {condition} trial saved to: {path}")

if __name__ == "__main__":
    # change this folder if you want
    out_folder = "generated_trials"
    os.makedirs(out_folder, exist_ok=True)

    condition = "Barefoot"  # or "HighHeels"
    out_path = os.path.join(out_folder, f"synthetic_{condition.lower()}.txt")
    generate_synthetic_trial(out_path, condition)
