#!/usr/bin/env python3
import numpy as np
from scipy import signal
import pickle
import os


class CSIPreprocessor:
    def __init__(self):
        pass
    
    def load_data(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data
    
    def remove_outliers(self, csi_data, threshold=3):
        mean = np.mean(np.abs(csi_data), axis=0)
        std = np.std(np.abs(csi_data), axis=0)
        mask = np.all(np.abs(np.abs(csi_data) - mean) < threshold * std, axis=1)
        return csi_data[mask]
    
    def denoise(self, csi_data, method='wavelet'):
        if method == 'wavelet':
            return self._wavelet_denoise(csi_data)
        elif method == 'butterworth':
            return self._butterworth_denoise(csi_data)
        else:
            return csi_data
    
    def _wavelet_denoise(self, csi_data):
        from scipy.fft import fft, ifft
        fft_data = fft(csi_data, axis=0)
        threshold = np.percentile(np.abs(fft_data), 90)
        fft_data[np.abs(fft_data) < threshold] = 0
        return ifft(fft_data, axis=0)
    
    def _butterworth_denoise(self, csi_data, lowcut=0.5, highcut=20, fs=100, order=4):
        nyquist = 0.5 * fs
        low = lowcut / nyquist
        high = highcut / nyquist
        b, a = signal.butter(order, [low, high], btype='band')
        return signal.filtfilt(b, a, csi_data, axis=0)
    
    def extract_amplitude(self, csi_data):
        return np.abs(csi_data)
    
    def extract_phase(self, csi_data):
        return np.angle(csi_data)
    
    def normalize(self, data):
        mean = np.mean(data, axis=0)
        std = np.std(data, axis=0)
        return (data - mean) / (std + 1e-8)
    
    def process_data(self, data):
        csi = data['csi']
        
        csi_clean = self.remove_outliers(csi)
        csi_denoised = self.denoise(csi_clean, method='butterworth')
        
        amplitude = self.extract_amplitude(csi_denoised)
        phase = self.extract_phase(csi_denoised)
        
        amplitude_norm = self.normalize(amplitude)
        phase_norm = self.normalize(phase)
        
        return {
            'amplitude': amplitude_norm,
            'phase': phase_norm,
            'csi_clean': csi_denoised,
            'action_label': data['action_label'],
            'timestamps': data['timestamps']
        }
    
    def save_processed_data(self, processed_data, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(processed_data, f)
        print(f"预处理数据已保存到: {filepath}")


def main():
    preprocessor = CSIPreprocessor()
    
    raw_data_dir = 'data/raw'
    processed_data_dir = 'data/processed'
    
    for filename in os.listdir(raw_data_dir):
        if filename.endswith('.pkl'):
            print(f"处理文件: {filename}")
            data = preprocessor.load_data(os.path.join(raw_data_dir, filename))
            processed_data = preprocessor.process_data(data)
            
            output_file = os.path.join(processed_data_dir, f"processed_{filename}")
            preprocessor.save_processed_data(processed_data, output_file)
    
    print("所有数据预处理完成！")


if __name__ == '__main__':
    main()
