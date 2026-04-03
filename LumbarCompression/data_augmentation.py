"""
Data Augmentation Module
Generates augmented gait trials to expand the training dataset
"""

import numpy as np
import pandas as pd
import os
from enhanced_feature_engineering import EnhancedFeatureExtractor


class GaitDataAugmentor:
    """Augment gait trial data using various techniques"""

    def __init__(self, random_seed=42):
        self.rng = np.random.default_rng(random_seed)
        self.extractor = EnhancedFeatureExtractor()

    def add_gaussian_noise(self, signal_data, noise_level=0.02):
        """Add Gaussian noise to signal"""
        noise = self.rng.normal(0, noise_level * np.std(signal_data), size=len(signal_data))
        return signal_data + noise

    def time_warp(self, signal_data, warp_factor=0.1):
        """Apply time warping to signal"""
        n = len(signal_data)
        x_old = np.arange(n)

        warp = self.rng.normal(1.0, warp_factor, size=n)
        warp = np.cumsum(warp)
        warp = (warp - warp[0]) / (warp[-1] - warp[0]) * (n - 1)

        from scipy.interpolate import interp1d
        f = interp1d(x_old, signal_data, kind='linear', fill_value='extrapolate')
        return f(warp)

    def magnitude_scaling(self, signal_data, scale_range=(0.9, 1.1)):
        """Scale signal magnitude"""
        scale = self.rng.uniform(scale_range[0], scale_range[1])
        return signal_data * scale

    def baseline_shift(self, signal_data, shift_range=(-0.5, 0.5)):
        """Add baseline shift to signal"""
        shift = self.rng.uniform(shift_range[0], shift_range[1]) * np.std(signal_data)
        return signal_data + shift

    def augment_trial_data(self, comp_data, angle_data, num_augmentations=3):
        """Generate multiple augmented versions of a trial"""
        augmented_trials = []

        for _ in range(num_augmentations):
            aug_comp = comp_data.copy()
            aug_angle = angle_data.copy()

            if self.rng.random() > 0.5:
                aug_comp = self.add_gaussian_noise(aug_comp, noise_level=0.02)

            if self.rng.random() > 0.5:
                aug_comp = self.magnitude_scaling(aug_comp, scale_range=(0.95, 1.05))

            if self.rng.random() > 0.5:
                aug_comp = self.baseline_shift(aug_comp, shift_range=(-0.3, 0.3))

            if self.rng.random() > 0.5:
                aug_angle = self.add_gaussian_noise(aug_angle, noise_level=0.015)

            if self.rng.random() > 0.5:
                aug_angle = self.magnitude_scaling(aug_angle, scale_range=(0.97, 1.03))

            if self.rng.random() > 0.5:
                try:
                    aug_comp = self.time_warp(aug_comp, warp_factor=0.05)
                    aug_angle = self.time_warp(aug_angle, warp_factor=0.05)
                except:
                    pass

            augmented_trials.append((aug_comp, aug_angle))

        return augmented_trials

    def generate_synthetic_trial(self, condition="Barefoot", n_frames=200):
        """Generate synthetic gait trial"""
        t = np.linspace(0, 2 * np.pi, n_frames)

        base_cv7_z = 1300.0
        base_lv3_z = 950.0

        if condition.lower() == "barefoot":
            amp = 15.0 + self.rng.normal(0, 2.0)
            forward_shift = self.rng.normal(0, 5.0)
            angle_offset = self.rng.normal(0, 2.0)
        else:
            amp = 6.0 + self.rng.normal(0, 1.5)
            forward_shift = 40.0 + self.rng.normal(0, 5.0)
            angle_offset = self.rng.normal(5.0, 2.0)

        cv7_z = base_cv7_z + amp * np.sin(t) + self.rng.normal(0, 1.0, size=n_frames)
        lv3_z = base_lv3_z + 0.3 * amp * np.sin(t + 0.2) + self.rng.normal(0, 1.0, size=n_frames)

        lv3_x = 970 + self.rng.normal(0, 2.0, size=n_frames)
        lv3_y = 290 + self.rng.normal(0, 1.0, size=n_frames)

        cv7_x = lv3_x + 25 + forward_shift + self.rng.normal(0, 2.0, size=n_frames)
        cv7_y = lv3_y + 10 + angle_offset + self.rng.normal(0, 1.0, size=n_frames)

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

        return df

    def save_synthetic_trial(self, output_path, condition="Barefoot"):
        """Generate and save a synthetic trial"""
        df = self.generate_synthetic_trial(condition)
        df.to_csv(output_path, sep="\t", index=False)
        return output_path

    def augment_dataset(self, barefoot_dir, highheels_dir, augmentations_per_trial=2):
        """Augment entire dataset"""
        print("Augmenting dataset...")

        X_aug = []
        y_aug = []

        for label, folder in [(0, barefoot_dir), (1, highheels_dir)]:
            if not os.path.isdir(folder):
                continue

            condition_name = "Barefoot" if label == 0 else "HighHeels"

            for fname in os.listdir(folder):
                if not fname.lower().endswith(".txt"):
                    continue

                path = os.path.join(folder, fname)

                result = self.extractor.process_trial(path)
                if result is None:
                    continue

                comp, angle = result
                comp_norm = self.extractor.normalize_gait(comp)
                angle_norm = self.extractor.normalize_gait(angle)
                comp_ss = self.extractor.select_steady_state(comp_norm)
                angle_ss = self.extractor.select_steady_state(angle_norm)

                augmented = self.augment_trial_data(comp_ss, angle_ss, augmentations_per_trial)

                for aug_comp, aug_angle in augmented:
                    from enhanced_feature_engineering import EnhancedFeatureExtractor

                    temp_extractor = EnhancedFeatureExtractor()

                    features = {}
                    features.update(temp_extractor.extract_statistical_features(aug_comp, 'comp'))
                    features.update(temp_extractor.extract_statistical_features(aug_angle, 'angle'))
                    features.update(temp_extractor.extract_frequency_features(aug_comp, 'comp'))
                    features.update(temp_extractor.extract_frequency_features(aug_angle, 'angle'))
                    features.update(temp_extractor.extract_temporal_features(aug_comp, 'comp'))
                    features.update(temp_extractor.extract_temporal_features(aug_angle, 'angle'))
                    features.update(temp_extractor.extract_phase_features(aug_comp, 'comp'))
                    features.update(temp_extractor.extract_phase_features(aug_angle, 'angle'))
                    features.update(temp_extractor.extract_cross_features(aug_comp, aug_angle))

                    for key, value in features.items():
                        if np.isnan(value) or np.isinf(value):
                            features[key] = 0.0

                    X_aug.append(list(features.values()))
                    y_aug.append(label)

        print(f"Generated {len(X_aug)} augmented samples")

        return np.array(X_aug) if X_aug else None, np.array(y_aug) if y_aug else None


if __name__ == "__main__":
    print("Testing data augmentation...")

    augmentor = GaitDataAugmentor()

    os.makedirs("augmented_trials", exist_ok=True)

    for i in range(3):
        path = f"augmented_trials/synthetic_barefoot_{i+1}.txt"
        augmentor.save_synthetic_trial(path, "Barefoot")
        print(f"Generated: {path}")

    for i in range(3):
        path = f"augmented_trials/synthetic_highheels_{i+1}.txt"
        augmentor.save_synthetic_trial(path, "HighHeels")
        print(f"Generated: {path}")

    print("\nData augmentation test complete!")
