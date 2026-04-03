"""
Quick test to verify NaN fixes are working
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from optimized_ml_pipeline import OptimizedFootwearClassifier

print("="*60)
print("TESTING NaN FIXES")
print("="*60)

BAREFOOT_DIR = "data/Barefoot"
HIGHHEELS_DIR = "data/HighHeels"

print("\n1. Loading data with augmentation...")
classifier = OptimizedFootwearClassifier(
    use_augmentation=True,
    augmentations_per_trial=2
)

X, y, paths = classifier.load_and_prepare_data(BAREFOOT_DIR, HIGHHEELS_DIR)
print(f"   Loaded {len(X)} samples with {X.shape[1]} features")

print("\n2. Checking for NaN values...")
nan_count = np.isnan(X).sum()
inf_count = np.isinf(X).sum()
print(f"   NaN values: {nan_count}")
print(f"   Inf values: {inf_count}")

if nan_count == 0 and inf_count == 0:
    print("   [SUCCESS] No NaN or Inf values detected!")
else:
    print(f"   [WARNING] Found {nan_count} NaN and {inf_count} Inf values")
    print("   [INFO] Imputer will handle these during training")

print("\n3. Testing Ensemble Model...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

try:
    print("   Creating ensemble model...")
    ensemble = classifier.create_ensemble_model()

    print("   Training ensemble...")
    ensemble.fit(X_train, y_train)

    print("   Making predictions...")
    y_pred = ensemble.predict(X_val)

    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_val, y_pred)

    print(f"\n   [SUCCESS] Ensemble model working!")
    print(f"   Validation Accuracy: {accuracy:.1%}")

    improvement = ((accuracy - 0.60) / 0.60) * 100
    print(f"   Improvement over baseline: +{improvement:.1f}%")

except Exception as e:
    print(f"\n   [ERROR] Ensemble failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("TEST COMPLETE")
print("="*60)
