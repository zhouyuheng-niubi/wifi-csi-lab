#!/usr/bin/env python3
import numpy as np
import time
import pickle
from datetime import datetime
import os


class CSICollector:
    def __init__(self, interface='wlan0', sample_rate=100):
        self.interface = interface
        self.sample_rate = sample_rate
        self.csi_data = []
        self.timestamps = []
        self.is_collecting = False
        self.current_time = 0
        
    def start_collect(self, duration=10, action_label='unknown'):
        print(f"开始采集CSI数据，动作: {action_label}，时长: {duration}秒")
        self.is_collecting = True
        self.csi_data = []
        self.timestamps = []
        self.current_time = 0
        
        start_time = time.time()
        sample_interval = 1.0 / self.sample_rate
        
        while time.time() - start_time < duration and self.is_collecting:
            csi_sample = self._simulate_csi_sample_with_action(action_label)
            self.csi_data.append(csi_sample)
            self.timestamps.append(time.time())
            self.current_time += sample_interval
            time.sleep(sample_interval)
        
        self.is_collecting = False
        print(f"采集完成，共采集 {len(self.csi_data)} 个样本")
        
        return {
            'csi': np.array(self.csi_data),
            'timestamps': np.array(self.timestamps),
            'action_label': action_label,
            'duration': duration
        }
    
    def _simulate_csi_sample_with_action(self, action_label):
        num_subcarriers = 30
        
        base_amplitude = 10 + np.random.randn(num_subcarriers) * 2
        base_phase = np.random.randn(num_subcarriers) * 0.5
        
        amplitude = base_amplitude.copy()
        phase = base_phase.copy()
        
        if action_label == 'walk':
            walk_freq = 1.5
            amp_modulation = 3 * np.sin(2 * np.pi * walk_freq * self.current_time)
            phase_modulation = 0.3 * np.sin(2 * np.pi * walk_freq * self.current_time)
            amplitude += amp_modulation
            phase += phase_modulation
            
        elif action_label == 'wave':
            wave_freq = 2.5
            amp_modulation = 5 * np.sin(2 * np.pi * wave_freq * self.current_time)
            phase_modulation = 0.5 * np.sin(2 * np.pi * wave_freq * self.current_time + np.pi/4)
            amplitude += amp_modulation
            phase += phase_modulation
            
        elif action_label == 'sit':
            sit_transition = min(1.0, self.current_time / 1.0)
            amp_modulation = -4 * sit_transition
            phase_modulation = -0.4 * sit_transition
            amplitude += amp_modulation
            phase += phase_modulation
            
        elif action_label == 'fall':
            if self.current_time > 0.5:
                fall_factor = min(2.0, (self.current_time - 0.5) / 0.3)
                amp_modulation = -8 * fall_factor
                phase_modulation = -0.8 * fall_factor
                amplitude += amp_modulation
                phase += phase_modulation
        
        amplitude += np.random.randn(num_subcarriers) * 0.5
        phase += np.random.randn(num_subcarriers) * 0.05
        
        real_part = amplitude * np.cos(phase)
        imag_part = amplitude * np.sin(phase)
        
        return real_part + 1j * imag_part
    
    def save_data(self, data, filename=None):
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"data/raw/csi_{data['action_label']}_{timestamp}.pkl"
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"数据已保存到: {filename}")
        return filename
    
    def stop_collect(self):
        self.is_collecting = False


def main():
    collector = CSICollector()
    
    actions = ['walk', 'wave', 'sit', 'fall']
    
    for action in actions:
        print(f"\n准备采集动作: {action}")
        input("按回车键开始采集...")
        
        data = collector.start_collect(duration=5, action_label=action)
        collector.save_data(data)
    
    print("\n所有数据采集完成！")


if __name__ == '__main__':
    main()
