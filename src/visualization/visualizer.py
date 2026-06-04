#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os


class CSIVisualizer:
    def __init__(self):
        pass
    
    def load_data(self, filepath):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        return data
    
    def plot_amplitude(self, data, title='CSI Amplitude'):
        csi = data['csi']
        amplitude = np.abs(csi)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(amplitude.T, aspect='auto', cmap='viridis')
        plt.colorbar(label='Amplitude')
        plt.xlabel('Time Sample')
        plt.ylabel('Subcarrier Index')
        plt.title(f'{title} - {data["action_label"]}')
        plt.tight_layout()
        plt.show()
    
    def plot_phase(self, data, title='CSI Phase'):
        csi = data['csi']
        phase = np.angle(csi)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(phase.T, aspect='auto', cmap='hsv')
        plt.colorbar(label='Phase (rad)')
        plt.xlabel('Time Sample')
        plt.ylabel('Subcarrier Index')
        plt.title(f'{title} - {data["action_label"]}')
        plt.tight_layout()
        plt.show()
    
    def plot_subcarrier(self, data, subcarrier_idx=15, title='Subcarrier'):
        csi = data['csi']
        amplitude = np.abs(csi[:, subcarrier_idx])
        phase = np.angle(csi[:, subcarrier_idx])
        timestamps = data['timestamps'] - data['timestamps'][0]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        ax1.plot(timestamps, amplitude)
        ax1.set_ylabel('Amplitude')
        ax1.set_title(f'{title} - Subcarrier {subcarrier_idx} - {data["action_label"]}')
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(timestamps, phase)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Phase (rad)')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def compare_actions(self, data_list, titles=None):
        if titles is None:
            titles = [f'Action {i+1}' for i in range(len(data_list))]
        
        num_actions = len(data_list)
        fig, axes = plt.subplots(num_actions, 1, figsize=(12, 4*num_actions), sharex=True)
        
        if num_actions == 1:
            axes = [axes]
        
        for i, (data, ax) in enumerate(zip(data_list, axes)):
            csi = data['csi']
            amplitude = np.abs(csi)
            timestamps = data['timestamps'] - data['timestamps'][0]
            
            for sc in range(min(5, amplitude.shape[1])):
                ax.plot(timestamps, amplitude[:, sc], label=f'SC {sc}', alpha=0.7)
            
            ax.set_ylabel('Amplitude')
            ax.set_title(f'{titles[i]} - {data["action_label"]}')
            ax.legend(loc='upper right', fontsize='small')
            ax.grid(True, alpha=0.3)
        
        axes[-1].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.show()


def main():
    import sys
    sys.path.insert(0, '.')
    
    from src.collector.collect_csi import CSICollector
    
    print("=== CSI数据可视化演示 ===\n")
    
    collector = CSICollector()
    visualizer = CSIVisualizer()
    
    actions = ['walk', 'wave', 'sit', 'fall']
    data_list = []
    
    print("采集不同动作的CSI数据...")
    for action in actions:
        print(f"\n采集动作: {action}")
        data = collector.start_collect(duration=3, action_label=action)
        data_list.append(data)
    
    print("\n生成可视化...")
    
    print("\n1. 绘制所有动作的对比图")
    visualizer.compare_actions(data_list, titles=actions)
    
    for data, action in zip(data_list, actions):
        print(f"\n2. 绘制 {action} 的振幅热力图")
        visualizer.plot_amplitude(data, title='CSI Amplitude')
        
        print(f"3. 绘制 {action} 的子载波波形")
        visualizer.plot_subcarrier(data, subcarrier_idx=15, title='Subcarrier')
    
    print("\n可视化演示完成！")


if __name__ == '__main__':
    main()
