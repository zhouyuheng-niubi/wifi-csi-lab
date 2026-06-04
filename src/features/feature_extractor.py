#!/usr/bin/env python3
import numpy as np
from scipy import stats
from scipy.fft import fft
import pickle
import os


class FeatureExtractor:
    def __init__(self):
        pass
    
    def extract_time_domain_features(self, data):
        features = {}
        
        features['mean'] = np.mean(data, axis=0)
        features['std'] = np.std(data, axis=0)
        features['max'] = np.max(data, axis=0)
        features['min'] = np.min(data, axis=0)
        features['median'] = np.median(data, axis=0)
        features['skewness'] = stats.skew(data, axis=0)
        features['kurtosis'] = stats.kurtosis(data, axis=0)
        
        diff = np.diff(data, axis=0)
        features['mean_diff'] = np.mean(np.abs(diff), axis=0)
        features['std_diff'] = np.std(diff, axis=0)
        
        return features
    
    def extract_frequency_domain_features(self, data, fs=100):
        features = {}
        n_samples = data.shape[0]
        
        fft_data = fft(data, axis=0)
        magnitude = np.abs(fft_data[:n_samples//2, :])
        freq_bins = np.fft.fftfreq(n_samples, 1/fs)[:n_samples//2]
        
        features['spectral_centroid'] = np.sum(freq_bins[:, np.newaxis] * magnitude, axis=0) / (np.sum(magnitude, axis=0) + 1e-8)
        features['spectral_bandwidth'] = np.sqrt(np.sum(((freq_bins[:, np.newaxis] - features['spectral_centroid'][np.newaxis, :])**2) * magnitude, axis=0) / (np.sum(magnitude, axis=0) + 1e-8))
        features['spectral_rolloff'] = self._spectral_rolloff(magnitude, freq_bins)
        features['spectral_flatness'] = stats.gmean(magnitude + 1e-8, axis=0) / (np.mean(magnitude, axis=0) + 1e-8)
        
        return features
    
    def _spectral_rolloff(self, magnitude, freq_bins, percentile=0.85):
        rolloff = []
        total_energy = np.sum(magnitude, axis=0)
        
        for i in range(magnitude.shape[1]):
            cumulative_energy = np.cumsum(magnitude[:, i])
            rolloff_idx = np.where(cumulative_energy >= percentile * total_energy[i])[0]
            if len(rolloff_idx) > 0:
                rolloff.append(freq_bins[rolloff_idx[0]])
            else:
                rolloff.append(freq_bins[-1])
        
        return np.array(rolloff)
    
    def extract_features(self, processed_data):
        amplitude = processed_data['amplitude']
        phase = processed_data['phase']
        
        time_features_amp = self.extract_time_domain_features(amplitude)
        freq_features_amp = self.extract_frequency_domain_features(amplitude)
        
        time_features_phase = self.extract_time_domain_features(phase)
        freq_features_phase = self.extract_frequency_domain_features(phase)
        
        feature_vector = []
        for key in time_features_amp:
            feature_vector.extend(time_features_amp[key])
        for key in freq_features_amp:
            feature_vector.extend(freq_features_amp[key])
        for key in time_features_phase:
            feature_vector.extend(time_features_phase[key])
        for key in freq_features_phase:
            feature_vector.extend(freq_features_phase[key])
        
        return {
            'features': np.array(feature_vector),
            'action_label': processed_data['action_label'],
            'time_features_amp': time_features_amp,
            'freq_features_amp': freq_features_amp,
            'time_features_phase': time_features_phase,
            'freq_features_phase': freq_features_phase
        }
    
    def load_processed_data(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data
    
    def save_features(self, features, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(features, f)
        print(f"特征已保存到: {filepath}")


def main():
    extractor = FeatureExtractor()
    
    processed_data_dir = 'data/processed'
    features_dir = 'data/processed'
    
    for filename in os.listdir(processed_data_dir):
        if filename.startswith('processed_') and filename.endswith('.pkl'):
            print(f"提取特征: {filename}")
            data = extractor.load_processed_data(os.path.join(processed_data_dir, filename))
            features = extractor.extract_features(data)
            
            output_file = os.path.join(features_dir, f"features_{filename.replace('processed_', '')}")
            extractor.save_features(features, output_file)
    
    print("所有特征提取完成！")


if __name__ == '__main__':
    main()
