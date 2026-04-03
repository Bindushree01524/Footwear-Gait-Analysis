"""
Enhanced Feature Engineering Module
Extracts advanced features from gait biomechanics data to improve classification accuracy
"""

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from scipy.interpolate import interp1d


class EnhancedFeatureExtractor:
    """Extract comprehensive features from gait trial data"""

    def __init__(self, gait_points=100, trim_percent=0.05, steady_start=10, steady_end=90):
        self.gait_points = gait_points
        self.trim_percent = trim_percent
        self.steady_start = steady_start
        self.steady_end = steady_end

    def process_trial(self, file_path):
        """Load and process a single trial"""
        try:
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

            trim = int(self.trim_percent * len(compression))
            compression = compression[trim:-trim] if trim > 0 else compression
            trunk_angle = trunk_angle[trim:-trim] if trim > 0 else trunk_angle

            return compression, trunk_angle

        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return None

    def normalize_gait(self, signal_data):
        """Normalize signal to standard gait cycle length"""
        x_old = np.linspace(0, 1, len(signal_data))
        x_new = np.linspace(0, 1, self.gait_points)
        f = interp1d(x_old, signal_data, kind="linear")
        return f(x_new)

    def select_steady_state(self, signal_data):
        """Select steady-state portion of gait"""
        n = len(signal_data)
        start_idx = int(self.steady_start / 100 * n)
        end_idx = int(self.steady_end / 100 * n)
        return signal_data[start_idx:end_idx]

    def extract_statistical_features(self, signal_data, prefix):
        """Extract basic statistical features"""
        features = {}

        features[f'{prefix}_mean'] = float(np.nanmean(signal_data))
        features[f'{prefix}_std'] = float(np.nanstd(signal_data))
        features[f'{prefix}_max'] = float(np.nanmax(signal_data))
        features[f'{prefix}_min'] = float(np.nanmin(signal_data))
        features[f'{prefix}_median'] = float(np.nanmedian(signal_data))
        features[f'{prefix}_range'] = features[f'{prefix}_max'] - features[f'{prefix}_min']

        if features[f'{prefix}_mean'] != 0:
            features[f'{prefix}_cv'] = features[f'{prefix}_std'] / features[f'{prefix}_mean']
        else:
            features[f'{prefix}_cv'] = 0

        features[f'{prefix}_q25'] = float(np.nanpercentile(signal_data, 25))
        features[f'{prefix}_q75'] = float(np.nanpercentile(signal_data, 75))
        features[f'{prefix}_iqr'] = features[f'{prefix}_q75'] - features[f'{prefix}_q25']

        features[f'{prefix}_skewness'] = float(stats.skew(signal_data, nan_policy='omit'))
        features[f'{prefix}_kurtosis'] = float(stats.kurtosis(signal_data, nan_policy='omit'))

        return features

    def extract_frequency_features(self, signal_data, prefix, sampling_rate=100):
        """Extract frequency domain features using FFT"""
        features = {}

        n = len(signal_data)
        yf = fft(signal_data)
        xf = fftfreq(n, 1/sampling_rate)

        power_spectrum = np.abs(yf[:n//2])**2
        freqs = xf[:n//2]

        if len(power_spectrum) > 0 and np.sum(power_spectrum) > 0:
            features[f'{prefix}_dominant_freq'] = float(freqs[np.argmax(power_spectrum)])
            features[f'{prefix}_spectral_energy'] = float(np.sum(power_spectrum))
            features[f'{prefix}_spectral_entropy'] = float(stats.entropy(power_spectrum + 1e-10))

            total_power = np.sum(power_spectrum)
            features[f'{prefix}_low_freq_power'] = float(np.sum(power_spectrum[freqs < 2]) / total_power)
            features[f'{prefix}_mid_freq_power'] = float(np.sum(power_spectrum[(freqs >= 2) & (freqs < 5)]) / total_power)
            features[f'{prefix}_high_freq_power'] = float(np.sum(power_spectrum[freqs >= 5]) / total_power)
        else:
            features[f'{prefix}_dominant_freq'] = 0
            features[f'{prefix}_spectral_energy'] = 0
            features[f'{prefix}_spectral_entropy'] = 0
            features[f'{prefix}_low_freq_power'] = 0
            features[f'{prefix}_mid_freq_power'] = 0
            features[f'{prefix}_high_freq_power'] = 0

        return features

    def extract_temporal_features(self, signal_data, prefix):
        """Extract temporal/time-series features"""
        features = {}

        peaks, _ = signal.find_peaks(signal_data)
        valleys, _ = signal.find_peaks(-signal_data)

        features[f'{prefix}_num_peaks'] = len(peaks)
        features[f'{prefix}_num_valleys'] = len(valleys)

        if len(peaks) > 0:
            features[f'{prefix}_peak_mean'] = float(np.mean(signal_data[peaks]))
            features[f'{prefix}_peak_std'] = float(np.std(signal_data[peaks]))
        else:
            features[f'{prefix}_peak_mean'] = 0
            features[f'{prefix}_peak_std'] = 0

        if len(valleys) > 0:
            features[f'{prefix}_valley_mean'] = float(np.mean(signal_data[valleys]))
        else:
            features[f'{prefix}_valley_mean'] = 0

        gradient = np.gradient(signal_data)
        features[f'{prefix}_gradient_mean'] = float(np.mean(gradient))
        features[f'{prefix}_gradient_std'] = float(np.std(gradient))
        features[f'{prefix}_gradient_max'] = float(np.max(np.abs(gradient)))

        zero_crossings = np.where(np.diff(np.sign(signal_data - np.mean(signal_data))))[0]
        features[f'{prefix}_zero_crossings'] = len(zero_crossings)

        return features

    def extract_phase_features(self, signal_data, prefix):
        """Extract features from different gait phases"""
        features = {}

        n = len(signal_data)

        early_phase = signal_data[:n//3]
        mid_phase = signal_data[n//3:2*n//3]
        late_phase = signal_data[2*n//3:]

        features[f'{prefix}_early_mean'] = float(np.mean(early_phase))
        features[f'{prefix}_mid_mean'] = float(np.mean(mid_phase))
        features[f'{prefix}_late_mean'] = float(np.mean(late_phase))

        features[f'{prefix}_early_std'] = float(np.std(early_phase))
        features[f'{prefix}_mid_std'] = float(np.std(mid_phase))
        features[f'{prefix}_late_std'] = float(np.std(late_phase))

        features[f'{prefix}_phase_ratio_early_mid'] = features[f'{prefix}_early_mean'] / (features[f'{prefix}_mid_mean'] + 1e-10)
        features[f'{prefix}_phase_ratio_mid_late'] = features[f'{prefix}_mid_mean'] / (features[f'{prefix}_late_mean'] + 1e-10)

        return features

    def extract_cross_features(self, comp_signal, angle_signal):
        """Extract cross-correlation features between compression and angle"""
        features = {}

        correlation = np.corrcoef(comp_signal, angle_signal)[0, 1]
        features['comp_angle_correlation'] = float(correlation)

        comp_norm = (comp_signal - np.mean(comp_signal)) / (np.std(comp_signal) + 1e-10)
        angle_norm = (angle_signal - np.mean(angle_signal)) / (np.std(angle_signal) + 1e-10)

        cross_corr = np.correlate(comp_norm, angle_norm, mode='same')
        features['cross_corr_max'] = float(np.max(cross_corr))
        features['cross_corr_lag'] = float(np.argmax(cross_corr) - len(cross_corr)//2)

        features['comp_angle_ratio'] = float(np.mean(comp_signal) / (np.mean(angle_signal) + 1e-10))

        comp_range = np.max(comp_signal) - np.min(comp_signal)
        angle_range = np.max(angle_signal) - np.min(angle_signal)
        features['range_ratio'] = float(comp_range / (angle_range + 1e-10))

        return features

    def extract_all_features(self, file_path):
        """Extract all features from a trial file"""
        result = self.process_trial(file_path)
        if result is None:
            return None

        comp, angle = result

        comp_norm = self.normalize_gait(comp)
        angle_norm = self.normalize_gait(angle)

        comp_ss = self.select_steady_state(comp_norm)
        angle_ss = self.select_steady_state(angle_norm)

        features = {}

        features.update(self.extract_statistical_features(comp_ss, 'comp'))
        features.update(self.extract_statistical_features(angle_ss, 'angle'))

        features.update(self.extract_frequency_features(comp_ss, 'comp'))
        features.update(self.extract_frequency_features(angle_ss, 'angle'))

        features.update(self.extract_temporal_features(comp_ss, 'comp'))
        features.update(self.extract_temporal_features(angle_ss, 'angle'))

        features.update(self.extract_phase_features(comp_ss, 'comp'))
        features.update(self.extract_phase_features(angle_ss, 'angle'))

        features.update(self.extract_cross_features(comp_ss, angle_ss))

        for key, value in features.items():
            if np.isnan(value) or np.isinf(value):
                features[key] = 0.0

        return features, comp_ss, angle_ss


def load_dataset_with_enhanced_features(barefoot_dir, highheels_dir):
    """Load dataset and extract enhanced features"""
    import os

    extractor = EnhancedFeatureExtractor()

    X = []
    y = []
    paths = []

    for label, folder in [(0, barefoot_dir), (1, highheels_dir)]:
        if not os.path.isdir(folder):
            continue

        for fname in os.listdir(folder):
            if not fname.lower().endswith(".txt"):
                continue

            path = os.path.join(folder, fname)
            result = extractor.extract_all_features(path)

            if result is None:
                continue

            feats, _, _ = result
            X.append(list(feats.values()))
            y.append(label)
            paths.append(path)

    if len(X) == 0:
        return None, None, None, None

    feature_names = list(feats.keys()) if X else []
    return np.array(X), np.array(y), paths, feature_names


if __name__ == "__main__":
    import os

    print("Testing enhanced feature extraction...")

    extractor = EnhancedFeatureExtractor()

    test_file = "data/Barefoot/01  coordinates.TXT"
    if os.path.exists(test_file):
        result = extractor.extract_all_features(test_file)
        if result:
            features, _, _ = result
            print(f"\nExtracted {len(features)} features:")
            for i, (key, value) in enumerate(list(features.items())[:10]):
                print(f"  {key}: {value:.4f}")
            print(f"  ... and {len(features) - 10} more features")
    else:
        print(f"Test file not found: {test_file}")
