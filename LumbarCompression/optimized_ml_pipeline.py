"""
Optimized Machine Learning Pipeline
Implements ensemble models, cross-validation, and hyperparameter tuning
"""

import numpy as np
import os
from sklearn.model_selection import cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import joblib

from enhanced_feature_engineering import load_dataset_with_enhanced_features
from data_augmentation import GaitDataAugmentor


class OptimizedFootwearClassifier:
    """Optimized classifier with ensemble methods and feature selection"""

    def __init__(self, use_augmentation=True, augmentations_per_trial=3):
        self.use_augmentation = use_augmentation
        self.augmentations_per_trial = augmentations_per_trial
        self.best_model = None
        self.scaler = None
        self.feature_selector = None
        self.feature_names = None
        self.models = {}

    def load_and_prepare_data(self, barefoot_dir, highheels_dir):
        """Load dataset with enhanced features and optional augmentation"""
        print("Loading dataset with enhanced features...")

        X, y, paths, feature_names = load_dataset_with_enhanced_features(
            barefoot_dir, highheels_dir
        )

        if X is None or len(X) == 0:
            raise ValueError("No data loaded from directories")

        print(f"Loaded {len(X)} original samples with {len(feature_names)} features")

        self.feature_names = feature_names

        if self.use_augmentation and len(X) < 100:
            print("Augmenting dataset...")
            augmentor = GaitDataAugmentor()
            X_aug, y_aug = augmentor.augment_dataset(
                barefoot_dir, highheels_dir,
                self.augmentations_per_trial
            )

            if X_aug is not None and len(X_aug) > 0:
                X = np.vstack([X, X_aug])
                y = np.hstack([y, y_aug])
                print(f"Dataset expanded to {len(X)} samples with augmentation")

        return X, y, paths

    def create_models(self):
        """Create multiple models for comparison"""
        models = {}

        models['LogisticRegression'] = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ])

        models['RandomForest'] = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                class_weight='balanced'
            ))
        ])

        models['GradientBoosting'] = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('clf', GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ))
        ])

        models['SVM'] = Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', RobustScaler()),
            ('clf', SVC(
                kernel='rbf',
                C=10,
                gamma='scale',
                probability=True,
                random_state=42,
                class_weight='balanced'
            ))
        ])

        return models

    def create_ensemble_model(self):
        """Create voting ensemble of best models"""
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'
        )

        gb = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )

        svm = SVC(
            kernel='rbf',
            C=10,
            probability=True,
            random_state=42,
            class_weight='balanced'
        )

        ensemble = VotingClassifier(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('svm', svm)
            ],
            voting='soft',
            weights=[2, 2, 1]
        )

        return Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0)),
            ('scaler', StandardScaler()),
            ('ensemble', ensemble)
        ])

    def evaluate_models(self, X, y, cv=5):
        """Evaluate multiple models using cross-validation"""
        print(f"\n{'='*60}")
        print("MODEL COMPARISON (Cross-Validation)")
        print(f"{'='*60}")

        models = self.create_models()
        cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

        results = {}

        for name, model in models.items():
            try:
                scores = cross_val_score(
                    model, X, y,
                    cv=cv_splitter,
                    scoring='accuracy',
                    n_jobs=-1
                )

                results[name] = {
                    'mean': scores.mean(),
                    'std': scores.std(),
                    'scores': scores
                }

                print(f"\n{name}:")
                print(f"  Accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
                print(f"  All folds: {[f'{s:.3f}' for s in scores]}")

            except Exception as e:
                print(f"\n{name}: Failed - {str(e)}")
                results[name] = {'mean': 0, 'std': 0, 'scores': []}

        print(f"\n{'='*60}")
        print("Evaluating Ensemble Model...")
        print(f"{'='*60}")

        try:
            ensemble = self.create_ensemble_model()
            ensemble_scores = cross_val_score(
                ensemble, X, y,
                cv=cv_splitter,
                scoring='accuracy',
                n_jobs=-1
            )

            results['Ensemble'] = {
                'mean': ensemble_scores.mean(),
                'std': ensemble_scores.std(),
                'scores': ensemble_scores
            }

            print(f"\nEnsemble:")
            print(f"  Accuracy: {ensemble_scores.mean():.3f} (+/- {ensemble_scores.std():.3f})")
            print(f"  All folds: {[f'{s:.3f}' for s in ensemble_scores]}")

        except Exception as e:
            print(f"\nEnsemble: Failed - {str(e)}")
            results['Ensemble'] = {'mean': 0, 'std': 0, 'scores': []}

        best_model_name = max(results.keys(), key=lambda k: results[k]['mean'])
        print(f"\n{'='*60}")
        print(f"BEST MODEL: {best_model_name} ({results[best_model_name]['mean']:.3f})")
        print(f"{'='*60}\n")

        return results, best_model_name

    def train_final_model(self, X_train, y_train, X_val, y_val):
        """Train the final ensemble model"""
        print("Training final ensemble model...")

        self.best_model = self.create_ensemble_model()
        self.best_model.fit(X_train, y_train)

        train_pred = self.best_model.predict(X_train)
        train_accuracy = accuracy_score(y_train, train_pred)

        val_pred = self.best_model.predict(X_val)
        val_prob = self.best_model.predict_proba(X_val)

        metrics = {
            'train_accuracy': train_accuracy,
            'accuracy': accuracy_score(y_val, val_pred),
            'precision': precision_score(y_val, val_pred),
            'recall': recall_score(y_val, val_pred),
            'f1': f1_score(y_val, val_pred),
            'confusion_matrix': confusion_matrix(y_val, val_pred),
            'classification_report': classification_report(
                y_val, val_pred,
                target_names=['Barefoot', 'HighHeels']
            )
        }

        if len(np.unique(y_val)) == 2:
            metrics['roc_auc'] = roc_auc_score(y_val, val_prob[:, 1])

        print(f"\n{'='*60}")
        print("FINAL MODEL PERFORMANCE")
        print(f"{'='*60}")
        print(f"Training Accuracy: {metrics['train_accuracy']:.3f}")
        print(f"Validation Accuracy: {metrics['accuracy']:.3f}")
        print(f"Precision: {metrics['precision']:.3f}")
        print(f"Recall: {metrics['recall']:.3f}")
        print(f"F1-Score: {metrics['f1']:.3f}")

        if 'roc_auc' in metrics:
            print(f"ROC-AUC: {metrics['roc_auc']:.3f}")

        print(f"\nConfusion Matrix:")
        print(f"                Predicted")
        print(f"              BF    HH")
        print(f"Actual BF   [{metrics['confusion_matrix'][0,0]:3d}  {metrics['confusion_matrix'][0,1]:3d}]")
        print(f"       HH   [{metrics['confusion_matrix'][1,0]:3d}  {metrics['confusion_matrix'][1,1]:3d}]")

        print(f"\n{metrics['classification_report']}")
        print(f"{'='*60}\n")

        return metrics

    def predict(self, file_path):
        """Predict footwear condition for a single trial"""
        if self.best_model is None:
            raise ValueError("Model not trained yet")

        from enhanced_feature_engineering import EnhancedFeatureExtractor

        extractor = EnhancedFeatureExtractor()
        result = extractor.extract_all_features(file_path)

        if result is None:
            return None

        features, comp_ss, angle_ss = result
        X_trial = np.array(list(features.values())).reshape(1, -1)

        prob_vec = self.best_model.predict_proba(X_trial)[0]
        pred_label = int(np.argmax(prob_vec))
        pred_prob = float(prob_vec[pred_label])

        return {
            'label': pred_label,
            'condition': 'HighHeels' if pred_label == 1 else 'Barefoot',
            'confidence': pred_prob,
            'probabilities': {
                'Barefoot': float(prob_vec[0]),
                'HighHeels': float(prob_vec[1])
            },
            'features': features,
            'compression': comp_ss,
            'trunk_angle': angle_ss
        }

    def save_model(self, filepath='models/footwear_classifier.pkl'):
        """Save trained model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.best_model,
            'feature_names': self.feature_names
        }, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath='models/footwear_classifier.pkl'):
        """Load trained model from disk"""
        data = joblib.load(filepath)
        self.best_model = data['model']
        self.feature_names = data['feature_names']
        print(f"Model loaded from {filepath}")


if __name__ == "__main__":
    print("Testing Optimized ML Pipeline...")

    BAREFOOT_DIR = "data/Barefoot"
    HIGHHEELS_DIR = "data/HighHeels"

    classifier = OptimizedFootwearClassifier(
        use_augmentation=True,
        augmentations_per_trial=3
    )

    X, y, paths = classifier.load_and_prepare_data(BAREFOOT_DIR, HIGHHEELS_DIR)

    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    results, best_name = classifier.evaluate_models(X, y, cv=5)

    metrics = classifier.train_final_model(X_train, y_train, X_val, y_val)

    classifier.save_model()

    print("\nOptimization complete!")
