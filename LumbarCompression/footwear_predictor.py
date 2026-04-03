# footwear_predictor.py
# ----------------------------------------------------------
# 1) Load Barefoot / HighHeels TXT dataset
# 2) Compute lumbar compression & trunk angle curves and plot
# 3) Train classifier to predict Barefoot vs HighHeels
# 4) For a chosen trial TXT:
#       - predict condition
#       - call LLM API to generate explanation based on features
# 5) Also call LLM once to explain the dataset-level graphs
# ----------------------------------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import cohere
from dotenv import load_dotenv

load_dotenv()  # read .env in current directory

# ---------------- CONFIG ----------------

BAREFOOT_DIR = "data/Barefoot"
HIGHHEELS_DIR = "data/HighHeels"

GAIT_POINTS = 100
TRIM_PERCENT = 0.05
STEADY_START = 10
STEADY_END = 90

API_KEY = os.environ.get("COHERE_API_KEY")
if not API_KEY:
    raise RuntimeError("COHERE_API_KEY not set in environment")

co_client = cohere.Client(API_KEY)

# ---------------- LLM CALL ----------------

def call_llm_api(prompt: str) -> str:
    """
    Call Cohere Chat API (v1-style client).
    """
    resp = co_client.chat(
        model="command-a-03-2025",   # use a currently supported model
        message=prompt,
        temperature=0.4,
        max_tokens=500,
    )
    return resp.text.strip()

# ------------- CORE PROCESSING ----------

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

def extract_features_from_trial(path):
    res = process_trial(path)
    if res is None:
        return None, None, None
    comp, angle = res

    comp_norm = normalize_gait(comp)
    angle_norm = normalize_gait(angle)

    comp_ss = select_steady_state(comp_norm)
    angle_ss = select_steady_state(angle_norm)

    feats = {
        "comp_mean": float(np.nanmean(comp_ss)),
        "comp_std": float(np.nanstd(comp_ss)),
        "comp_max": float(np.nanmax(comp_ss)),
        "comp_min": float(np.nanmin(comp_ss)),
        "angle_mean": float(np.nanmean(angle_ss)),
        "angle_std": float(np.nanstd(angle_ss)),
        "angle_max": float(np.nanmax(angle_ss)),
        "angle_min": float(np.nanmin(angle_ss)),
    }
    return feats, comp_ss, angle_ss

def load_condition(folder):
    comp_trials = []
    angle_trials = []
    trial_paths = []

    if not os.path.isdir(folder):
        return np.array([]), np.array([]), trial_paths

    for fname in os.listdir(folder):
        if not fname.lower().endswith(".txt"):
            continue
        path = os.path.join(folder, fname)
        res = process_trial(path)
        if res is None:
            continue
        comp, angle = res
        comp = normalize_gait(comp)
        angle = normalize_gait(angle)
        comp = select_steady_state(comp)
        angle = select_steady_state(angle)
        comp_trials.append(comp)
        angle_trials.append(angle)
        trial_paths.append(path)

    if len(comp_trials) == 0:
        return np.array([]), np.array([]), trial_paths

    return np.array(comp_trials), np.array(angle_trials), trial_paths

def load_dataset():
    X, y, paths = [], [], []
    last_feats = None

    for label, folder in [(0, BAREFOOT_DIR), (1, HIGHHEELS_DIR)]:
        if not os.path.isdir(folder):
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(".txt"):
                continue
            path = os.path.join(folder, fname)
            feats, _, _ = extract_features_from_trial(path)
            if feats is None:
                continue
            X.append(list(feats.values()))
            y.append(label)
            paths.append(path)
            last_feats = feats

    feature_names = list(last_feats.keys()) if last_feats else []
    return np.array(X), np.array(y), paths, feature_names

# ------------- PROMPTS ----------

def build_dataset_prompt(bf_comp_mean, hh_comp_mean,
                         bf_angle_mean, hh_angle_mean,
                         gait_axis):
    return f"""
You are a biomechanical and spine-health assistant.

Context:
We analyzed lumbar spine kinematics during walking using markers CV7 (upper trunk) and LV3 (lumbar). For each condition (Barefoot vs High Heels), we computed:
- a lumbar compression proxy curve (absolute vertical motion of CV7–LV3, normalized);
- a trunk inclination angle curve (angle of the LV3->CV7 segment vs vertical, in degrees).

We averaged 10 trials per condition and plotted both metrics across the steady-state portion of the gait cycle from about {gait_axis[0]:.0f}% to {gait_axis[-1]:.0f}% of the gait cycle.

Numerical summary of the mean curves (steady state):
- Barefoot lumbar compression: min={bf_comp_mean.min():.2f}, max={bf_comp_mean.max():.2f}
- High-heel lumbar compression: min={hh_comp_mean.min():.2f}, max={hh_comp_mean.max():.2f}
- Barefoot trunk angle: mean={bf_angle_mean.mean():.2f} deg
- High-heel trunk angle: mean={hh_angle_mean.mean():.2f} deg

Qualitative patterns to respect:
- Early steady stance (~20–30%): high heels show higher compression and higher trunk angle than barefoot.
- Mid-stance (~35–50%): high-heel compression drops below barefoot while trunk angle stays higher.
- Push-off (~55–70%): barefoot compression spikes higher than high heels, while high-heel compression rises more modestly.

Task:
Write a clear, self-contained explanation of these graphs in three short sections with the exact headings:

1) The Full Cycle Breakdown
2) Phase Details
3) Long-term Effects & Precautions

In "The Full Cycle Breakdown", give a 3–4 sentence overview of what the two graphs show across the gait cycle.

In "Phase Details", break the gait into three phases:
- Phase 1: 20–32% (impact and stabilization)
- Phase 2: 35–50% (cautious mid-stance)
- Phase 3: 55–70% (power push-off)
For each phase, compare barefoot vs high heels in terms of lumbar compression and trunk inclination, and explain WHY these differences occur (center of gravity shift, muscle activation, stability, and loss of foot leverage in heels).

In "Long-term Effects & Precautions", explain in 4–6 sentences how repeated high-heel walking with this pattern might affect the lumbar spine and low-back discomfort over time, and give 3–4 practical precautions (heel height, usage time, core strengthening, stretching, footwear choices). Present them as flowing sentences, not bullet points.

Important formatting rules:
- Start as a complete explanation; do NOT continue any previous text.
- Use exactly the three headings above as plain text.
- Do NOT use markdown markup or bullet lists.
- Use short paragraphs and simple language.
- Do NOT give medical diagnoses; talk about risk, posture, and load management only.
"""

def build_prompt(label, prob, features):
    condition = "High Heels" if label == 1 else "Barefoot"
    conf = f"{prob*100:.1f}%"

    return f"""
You are a biomechanical and spine-health assistant.

A single gait trial has been analyzed using lumbar spine markers (CV7 and LV3).
From the kinematics, a model classified the trial as "{condition}"
with confidence {conf}.

For this trial the summary metrics are:
- Lumbar compression proxy: mean={features['comp_mean']:.2f}, std={features['comp_std']:.2f}, max={features['comp_max']:.2f}, min={features['comp_min']:.2f}
- Trunk inclination angle (degrees): mean={features['angle_mean']:.2f}, std={features['angle_std']:.2f}, max={features['angle_max']:.2f}, min={features['angle_min']:.2f}

Write a clear, self-contained explanation with two short sections using these exact headings:

1) What This Gait Pattern Shows
2) Risks and Practical Advice

In the first section, explain in simple language why this gait pattern is consistent with {condition} walking, referring qualitatively to lumbar compression and trunk inclination.

In the second section, describe how repeatedly walking in this condition might affect the lumbar spine and lower back over time (risk of discomfort or low-back pain) and give 3–5 practical precautions or recommendations (footwear choices, posture, strengthening, stretching, usage time) to reduce low-back strain for this pattern.

Important formatting rules:
- Start as a complete explanation; do NOT continue any previous text.
- Use exactly the two headings above as plain text.
- Do NOT use bullet lists or markdown.
- Use short paragraphs and simple language.
- Do NOT give medical diagnosis; focus on biomechanics and risk management only.
"""

# ------------- MAIN PIPELINE -------------

if __name__ == "__main__":
    # 1) Load dataset and train classifier
    X, y, paths, feature_names = load_dataset()
    if len(X) == 0 or len(np.unique(y)) < 2:
        print("Dataset not sufficient: need barefoot and high-heels TXT trials in data/ folders.")
        exit()

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression())
    ])
    clf.fit(X_train, y_train)
    
    # Training accuracy
    train_accuracy = clf.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.3f}")

    # Performance metrics
    y_val_pred = clf.predict(X_val)
    y_val_prob = clf.predict_proba(X_val)
    
    accuracy = accuracy_score(y_val, y_val_pred)
    precision = precision_score(y_val, y_val_pred)
    recall = recall_score(y_val, y_val_pred)
    f1 = f1_score(y_val, y_val_pred)
    cm = confusion_matrix(y_val, y_val_pred)
    
    print(f"\n=== PERFORMANCE METRICS ===")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1-Score:  {f1:.3f}")
    print(f"\nConfusion Matrix:")
    print(f"[[{cm[0,0]:2d} {cm[0,1]:2d}]]  (Barefoot)")
    print(f"[[{cm[1,0]:2d} {cm[1,1]:2d}]]  (HighHeels)")
    print(f"\nClassification Report:")
    print(classification_report(y_val, y_val_pred, target_names=["Barefoot", "HighHeels"]))

    # 2) Recompute curves for entire dataset and plot
    bf_comp, bf_angle, _ = load_condition(BAREFOOT_DIR)
    hh_comp, hh_angle, _ = load_condition(HIGHHEELS_DIR)

    if bf_comp.size > 0 and hh_comp.size > 0:
        bf_comp_mean = bf_comp.mean(axis=0)
        hh_comp_mean = hh_comp.mean(axis=0)
        bf_angle_mean = bf_angle.mean(axis=0)
        hh_angle_mean = hh_angle.mean(axis=0)

        gait_axis = np.linspace(STEADY_START, STEADY_END, len(bf_comp_mean))

        # Lumbar compression plot
        plt.figure(figsize=(9, 5))
        plt.plot(gait_axis, bf_comp_mean, label="Barefoot", linewidth=2)
        plt.plot(gait_axis, hh_comp_mean, label="High Heels", linewidth=2)
        plt.xlabel("Gait Cycle (%) (Steady State)")
        plt.ylabel("Lumbar Compression (Normalized Proxy)")
        plt.title("Lumbar Compression: Barefoot vs High Heels")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("lumbar_compression_comparison.png")
        plt.close()

        # Trunk angle plot
        plt.figure(figsize=(9, 5))
        plt.plot(gait_axis, bf_angle_mean, label="Barefoot", linewidth=2)
        plt.plot(gait_axis, hh_angle_mean, label="High Heels", linewidth=2)
        plt.xlabel("Gait Cycle (%) (Steady State)")
        plt.ylabel("Trunk Inclination Angle (deg)")
        plt.title("Trunk Inclination Angle: Barefoot vs High Heels")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("trunk_angle_comparison.png")
        plt.close()

        print("Updated graphs saved as lumbar_compression_comparison.png and trunk_angle_comparison.png")

        # Dataset-level explanation
        ds_prompt = build_dataset_prompt(
            bf_comp_mean, hh_comp_mean,
            bf_angle_mean, hh_angle_mean,
            gait_axis
        )
        ds_explanation = call_llm_api(ds_prompt)
        print("\n--- Dataset-level Graph Explanation ---")
        print(ds_explanation)

    # 3) Choose a trial to classify
    trial_path = input("\nEnter path to trial TXT to classify: ").strip()
    if not os.path.isfile(trial_path):
        print("File not found.")
        exit()

    feats, comp_ss, angle_ss = extract_features_from_trial(trial_path)
    if feats is None:
        print("Could not process trial (missing columns or too short).")
        exit()

    x_trial = np.array(list(feats.values())).reshape(1, -1)
    prob_vec = clf.predict_proba(x_trial)[0]
    pred_label = int(np.argmax(prob_vec))
    pred_prob = float(prob_vec[pred_label])

    label_map = {0: "Barefoot", 1: "HighHeels"}
    print(f"\nPredicted condition: {label_map[pred_label]} (confidence={pred_prob:.3f})")
    print(f"Probabilities: Barefoot={prob_vec[0]:.3f}, HighHeels={prob_vec[1]:.3f}")

    # 4) Trial-level explanation
    prompt = build_prompt(pred_label, pred_prob, feats)
    llm_response = call_llm_api(prompt)

    print("\n--- Trial-level Explanation ---")
    print(llm_response)
