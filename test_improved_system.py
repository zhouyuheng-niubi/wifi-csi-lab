#!/usr/bin/env python3
"""
测试改进后的WiFi CSI动作识别系统
"""
import sys
import os
sys.path.insert(0, '.')

import numpy as np
import matplotlib.pyplot as plt

from src.collector.collect_csi import CSICollector
from src.preprocess.preprocessor import CSIPreprocessor
from src.features.feature_extractor import FeatureExtractor
from src.models.action_classifier import ActionClassifier


def test_data_generation():
    print("=" * 60)
    print("测试1: 验证不同动作的数据特征")
    print("=" * 60)
    
    collector = CSICollector()
    actions = ['walk', 'wave', 'sit', 'fall']
    
    data_samples = {}
    for action in actions:
        print(f"\n采集 {action} 数据...")
        data = collector.start_collect(duration=2, action_label=action)
        data_samples[action] = data
    
    print("\n分析数据统计特征:")
    for action, data in data_samples.items():
        amplitude = np.abs(data['csi'])
        phase = np.angle(data['csi'])
        
        print(f"\n{action}:")
        print(f"  振幅均值: {np.mean(amplitude):.2f}")
        print(f"  振幅标准差: {np.std(amplitude):.2f}")
        print(f"  相位均值: {np.mean(phase):.2f}")
        print(f"  相位标准差: {np.std(phase):.2f}")
    
    return data_samples


def plot_action_comparison(data_samples):
    print("\n" + "=" * 60)
    print("生成动作数据对比图")
    print("=" * 60)
    
    actions = list(data_samples.keys())
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    
    for i, (action, data) in enumerate(data_samples.items()):
        amplitude = np.abs(data['csi'])
        timestamps = data['timestamps'] - data['timestamps'][0]
        
        for sc in range(3):
            axes[i].plot(timestamps, amplitude[:, sc], label=f'SC {sc}', alpha=0.7)
        
        axes[i].set_ylabel('Amplitude')
        axes[i].set_title(f'{action} - CSI Amplitude')
        axes[i].legend(loc='upper right', fontsize='small')
        axes[i].grid(True, alpha=0.3)
    
    axes[-1].set_xlabel('Time (s)')
    plt.tight_layout()
    
    plot_file = 'action_comparison.png'
    plt.savefig(plot_file)
    print(f"\n对比图已保存到: {plot_file}")
    print("请打开该文件查看不同动作的CSI数据差异！")


def test_full_pipeline():
    print("\n" + "=" * 60)
    print("测试2: 完整流程测试")
    print("=" * 60)
    
    collector = CSICollector()
    preprocessor = CSIPreprocessor()
    extractor = FeatureExtractor()
    classifier = ActionClassifier()
    
    actions = ['walk', 'wave', 'sit', 'fall']
    num_samples_per_action = 10
    
    print(f"\n采集数据: 每个动作 {num_samples_per_action} 个样本")
    for action in actions:
        print(f"  采集 {action}...")
        for i in range(num_samples_per_action):
            data = collector.start_collect(duration=2, action_label=action)
            processed_data = preprocessor.process_data(data)
            features = extractor.extract_features(processed_data)
            extractor.save_features(features, f'data/processed/features_test_{action}_{i}.pkl')
    
    print("\n加载特征数据...")
    X, y = classifier.load_features('data/processed')
    
    print(f"\n训练模型 (样本数: {len(X)})...")
    classifier.label_encoder.fit(y)
    y_encoded = classifier.label_encoder.transform(y)
    classifier.model.fit(X, y_encoded)
    classifier.is_trained = True
    
    print("\n预测测试:")
    correct = 0
    for i in range(len(X)):
        result = classifier.predict(X[i])
        pred = result['prediction']
        true = y[i]
        status = "✓" if pred == true else "✗"
        print(f"  样本{i+1}: 真实={true}, 预测={pred} {status}")
        if pred == true:
            correct += 1
    
    accuracy = correct / len(X)
    print(f"\n准确率: {accuracy:.2%}")
    
    if accuracy > 0.7:
        print("\n✅ 系统工作良好！不同动作有可区分的特征！")
    else:
        print("\n⚠️  准确率较低，可能需要更多数据或更好的特征")


def clean_up_test_files():
    print("\n清理测试文件...")
    import shutil
    
    test_files = [f for f in os.listdir('data/processed') if f.startswith('features_test_')]
    for f in test_files:
        os.remove(os.path.join('data/processed', f))
    print(f"已删除 {len(test_files)} 个测试文件")


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("改进后的WiFi CSI动作识别系统测试")
    print("=" * 60)
    
    data_samples = test_data_generation()
    
    plot_action_comparison(data_samples)
    
    test_full_pipeline()
    
    clean_up_test_files()
    
    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
