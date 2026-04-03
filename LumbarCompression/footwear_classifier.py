# ==========================================================
# Footwear Condition Classifier from Lumbar Kinematics
# - Generates a sample synthetic trial TXT
# - Extracts features from all trials
# - Trains a classifier to predict Barefoot vs HighHeels
# ==========================================================

import os
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# ----------------------------------------------------------
# CONFIG
# ----------------------------------------------------------

BAREFOOT_DIR = "data/Barefoot"
HIGHHEELS_DIR = "data/HighHeels"

GAIT_POINTS = 100
TRIM_PERCENT = 0.05
STEADY_START = 10
STEADY_END = 90

RNG = np.random.default_rng(42)

# ----------------------------------------------------------
# OPTIONAL: GENERATE SYNTHETIC TRIALS FOR TESTING
# ----------------------------------------------------------

def generate_synthetic_trial(path, condition="Barefoot", n_frames=200):
    t = np.linspace(0, 2 * np.pi, n_frames)

    base_cv7_z = 1300.0
    base_lv3_z = 950.0

    if condition.lower() == "barefoot":
        amp = 15.0
        forward_shift = 0.0      # little trunk lean
    else:
        amp = 6.0                 # smaller vertical motion
        forward_shift = 40.0      # trunk more forward in X

    # --- Z positions (vertical) ---
    cv7_z = base_cv7_z + amp * np.sin(t) + RNG.normal(0, 1.0, size=n_frames)
    lv3_z = base_lv3_z + 0.3 * amp * np.sin(t + 0.2) + RNG.normal(0, 1.0, size=n_frames)

    # --- X,Y positions ---
    # LV3 is behind, CV7 is forward; for heels we push CV7 further forward
    lv3_x = 970 + RNG.normal(0, 2.0, size=n_frames)
    lv3_y = 290 + RNG.normal(0, 1.0, size=n_frames)

    cv7_x = lv3_x + 25 + forward_shift + RNG.normal(0, 2.0, size=n_frames)
    cv7_y = lv3_y + 10 + RNG.normal(0, 1.0, size=n_frames)

    # Other markers (not used by analysis)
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

# ----------------------------------------------------------
# CORE SIGNAL PROCESSING (same as earlier)
# ----------------------------------------------------------

def process_trial(file_path):
    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        engine="python",
        skip_blank_lines=True
    )

    df = df.dropna(how="all").reset_index(drop=True)

    required_cols = [
        "CV7_pos_X", "CV7_pos_Y", "CV7_pos_Z",
        "LV3_pos_X", "LV3_pos_Y", "LV3_pos_Z"
    ]
    for c in required_cols:
        if c not in df.columns:
            return None

    cv7_z = df["CV7_pos_Z"]
    lv3_z = df["LV3_pos_Z"]

    displacement = cv7_z - lv3_z
    displacement = displacement - displacement.mean()
    compression = np.abs(displacement.values)

    dx = df["CV7_pos_X"].values - df["LV3_pos_X"].values
    dy = df["CV7_pos_Y"].values - df["LV3_pos_Y"].values
    dz = df["CV7_pos_Z"].values - df["LV3_pos_Z"].values

    spine_norm = np.sqrt(dx**2 + dy**2 + dz**2)
    spine_norm[spine_norm == 0] = np.nan
    cos_theta = dz / spine_norm
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    trunk_angle = np.degrees(np.arccos(cos_theta))

    if len(compression) < 50:
        return None

    trim = int(TRIM_PERCENT * len(compression))
    compression = compression[trim:-trim]
    trunk_angle = trunk_angle[trim:-trim]

    return compression, trunk_angle

def normalize_gait(signal, points=GAIT_POINTS):
    x_old = np.linspace(0, 1, len(signal))
    x_new = np.linspace(0, 1, points)
    f = interp1d(x_old, signal, kind="linear")
    return f(x_new)

def select_steady_state(signal, start=STEADY_START, end=STEADY_END):
    n = len(signal)
    start_idx = int(start / 100 * n)
    end_idx = int(end / 100 * n)
    return signal[start_idx:end_idx]

# ----------------------------------------------------------
# FEATURE EXTRACTION PER TRIAL
# ----------------------------------------------------------

def extract_features_from_trial(path):
    res = process_trial(path)
    if res is None:
        return None
    comp, angle = res

    comp = normalize_gait(comp)
    angle = normalize_gait(angle)

    comp = select_steady_state(comp)
    angle = select_steady_state(angle)

    # Simple summary features (you can add more)
    features = {
        "comp_mean": float(np.nanmean(comp)),
        "comp_std": float(np.nanstd(comp)),
        "comp_max": float(np.nanmax(comp)),
        "comp_min": float(np.nanmin(comp)),
        "angle_mean": float(np.nanmean(angle)),
        "angle_std": float(np.nanstd(angle)),
        "angle_max": float(np.nanmax(angle)),
        "angle_min": float(np.nanmin(angle)),
    }
    return features

def load_dataset():
    X = []
    y = []
    trial_paths = []

    for label, folder in [(0, BAREFOOT_DIR), (1, HIGHHEELS_DIR)]:
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(".txt"):
                continue
            path = os.path.join(folder, fname)
            feats = extract_features_from_trial(path)
            if feats is None:
                continue
            X.append(list(feats.values()))
            y.append(label)
            trial_paths.append(path)

    feature_names = list(feats.keys()) if X else []
    return np.array(X), np.array(y), trial_paths, feature_names

# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------

if __name__ == "__main__":

    os.makedirs(BAREFOOT_DIR, exist_ok=True)
    os.makedirs(HIGHHEELS_DIR, exist_ok=True)

    # Generate one synthetic trial per condition for testing
    syn_barefoot = os.path.join(BAREFOOT_DIR, "synthetic_barefoot.txt")
    syn_heels = os.path.join(HIGHHEELS_DIR, "synthetic_heels.txt")
    generate_synthetic_trial(syn_barefoot, "Barefoot")
    generate_synthetic_trial(syn_heels, "HighHeels")

    # Load dataset
    X, y, paths, feature_names = load_dataset()
    print("Total trials used:", len(paths))
    print("Features:", feature_names)

    if len(np.unique(y)) < 2:
        print("Need at least one trial for each class.")
        exit()

    # Simple train/test split:
    # use all real trials for training and synthetic heels as a test example
    # (you can replace this with sklearn.model_selection.train_test_split)
    test_idx = [paths.index(syn_heels)]
    train_idx = [i for i in range(len(paths)) if i not in test_idx]

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression())
    ])

    clf.fit(X_train, y_train)
    
    # Training performance
    train_pred = clf.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_pred)
    print(f"Training accuracy: {train_accuracy:.3f}")
    
    # Test performance
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)
    
    if len(y_test) > 1:
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        
        print(f"\n=== TEST PERFORMANCE ===")
        print(f"Accuracy:  {accuracy:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall:    {recall:.3f}")
        print(f"F1-Score:  {f1:.3f}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Barefoot", "HighHeels"]))

    label_map = {0: "Barefoot", 1: "HighHeels"}
    print("\nTest trial:", paths[test_idx[0]])
    print("Predicted label:", label_map[int(y_pred[0])])
    print(f"Probabilities [Barefoot, HighHeels]: [{y_prob[0][0]:.3f}, {y_prob[0][1]:.3f}]")

    # Optional: quick report if you change to a larger test set
    else:
        print(f"\nSingle test sample - no detailed metrics available")
