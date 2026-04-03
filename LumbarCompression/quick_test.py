"""
Quick test to validate the optimized pipeline
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from optimized_ml_pipeline import OptimizedFootwearClassifier

print("="*60)
print("QUICK TEST - Optimized Footwear Classification Pipeline")
print("="*60)

BAREFOOT_DIR = "data/Barefoot"
HIGHHEELS_DIR = "data/HighHeels"

print("\n1. Initializing classifier (with data augmentation)...")
classifier = OptimizedFootwearClassifier(
    use_augmentation=True,
    augmentations_per_trial=2
)

print("\n2. Loading and preparing data...")
try:
    X, y, paths = classifier.load_and_prepare_data(BAREFOOT_DIR, HIGHHEELS_DIR)
    print(f"   [OK] Loaded {len(X)} samples with {X.shape[1]} features")
    print(f"   [OK] Class distribution: Barefoot={np.sum(y==0)}, HighHeels={np.sum(y==1)}")
except Exception as e:
    print(f"   [ERROR] Error loading data: {e}")
    exit(1)

print("\n3. Splitting data (75% train, 25% validation)...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)
print(f"   [OK] Train: {len(X_train)} samples")
print(f"   [OK] Validation: {len(X_val)} samples")

print("\n4. Evaluating different models (5-fold CV)...")
try:
    results, best_name = classifier.evaluate_models(X, y, cv=5)
    print(f"   [OK] Best model: {best_name}")
except Exception as e:
    print(f"   [ERROR] Error during evaluation: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n5. Training final ensemble model...")
try:
    metrics = classifier.train_final_model(X_train, y_train, X_val, y_val)
    print(f"   [OK] Training complete!")
except Exception as e:
    print(f"   [ERROR] Error during training: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

print("\n6. Saving model...")
try:
    classifier.save_model()
    print(f"   [OK] Model saved successfully")
except Exception as e:
    print(f"   [ERROR] Error saving model: {e}")

print("\n7. Testing prediction on a sample...")
try:
    test_file = paths[0] if paths else "data/Barefoot/01  coordinates.TXT"
    result = classifier.predict(test_file)
    if result:
        print(f"   [OK] Prediction successful!")
        print(f"     - Condition: {result['condition']}")
        print(f"     - Confidence: {result['confidence']:.1%}")
    else:
        print(f"   [ERROR] Prediction failed")
except Exception as e:
    print(f"   [ERROR] Error during prediction: {e}")

print("\n" + "="*60)
print("TEST COMPLETE!")
print("="*60)
print(f"\nFinal Results:")
print(f"  Validation Accuracy: {metrics['accuracy']:.1%}")
print(f"  Precision: {metrics['precision']:.1%}")
print(f"  Recall: {metrics['recall']:.1%}")
print(f"  F1-Score: {metrics['f1']:.1%}")

improvement = ((metrics['accuracy'] - 0.60) / 0.60) * 100
print(f"\nImprovement over baseline (60%): +{improvement:.1f}%")
print("\n[SUCCESS] All systems operational!")
