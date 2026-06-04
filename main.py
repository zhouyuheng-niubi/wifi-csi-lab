#!/usr/bin/env python3
"""
WiFi CSI 动作识别系统主程序
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.collector.collect_csi import CSICollector
from src.preprocess.preprocessor import CSIPreprocessor
from src.features.feature_extractor import FeatureExtractor
from src.models.action_classifier import ActionClassifier


def print_menu():
    print("\n" + "="*50)
    print("WiFi CSI 动作识别系统")
    print("="*50)
    print("1. 采集CSI数据")
    print("2. 预处理数据")
    print("3. 提取特征")
    print("4. 训练模型")
    print("5. 运行完整流程（演示模式）")
    print("0. 退出")
    print("="*50)


def collect_data():
    print("\n--- 数据采集 ---")
    collector = CSICollector()
    
    actions = input("请输入动作标签（多个动作用逗号分隔，默认: walk,wave,sit,fall）: ").strip()
    if not actions:
        actions = 'walk,wave,sit,fall'
    actions = [a.strip() for a in actions.split(',')]
    
    duration = input("请输入每个动作的采集时长（秒，默认: 5）: ").strip()
    duration = float(duration) if duration else 5.0
    
    for action in actions:
        print(f"\n准备采集动作: {action}")
        input("按回车键开始采集...")
        
        data = collector.start_collect(duration=duration, action_label=action)
        collector.save_data(data)
    
    print("\n数据采集完成！")


def preprocess_data():
    print("\n--- 数据预处理 ---")
    preprocessor = CSIPreprocessor()
    
    raw_data_dir = 'data/raw'
    processed_data_dir = 'data/processed'
    
    if not os.path.exists(raw_data_dir) or len(os.listdir(raw_data_dir)) == 0:
        print("错误: 没有找到原始数据，请先运行数据采集")
        return
    
    for filename in os.listdir(raw_data_dir):
        if filename.endswith('.pkl'):
            print(f"处理文件: {filename}")
            data = preprocessor.load_data(os.path.join(raw_data_dir, filename))
            processed_data = preprocessor.process_data(data)
            
            output_file = os.path.join(processed_data_dir, f"processed_{filename}")
            preprocessor.save_processed_data(processed_data, output_file)
    
    print("\n数据预处理完成！")


def extract_features():
    print("\n--- 特征提取 ---")
    extractor = FeatureExtractor()
    
    processed_data_dir = 'data/processed'
    
    if not os.path.exists(processed_data_dir):
        print("错误: 没有找到预处理数据，请先运行数据预处理")
        return
    
    count = 0
    for filename in os.listdir(processed_data_dir):
        if filename.startswith('processed_') and filename.endswith('.pkl'):
            print(f"提取特征: {filename}")
            data = extractor.load_processed_data(os.path.join(processed_data_dir, filename))
            features = extractor.extract_features(data)
            
            output_file = os.path.join(processed_data_dir, f"features_{filename.replace('processed_', '')}")
            extractor.save_features(features, output_file)
            count += 1
    
    if count == 0:
        print("错误: 没有找到预处理数据")
    else:
        print(f"\n特征提取完成！共处理 {count} 个文件")


def train_model():
    print("\n--- 模型训练 ---")
    classifier = ActionClassifier()
    
    features_dir = 'data/processed'
    X, y = classifier.load_features(features_dir)
    
    if len(X) == 0:
        print("错误: 没有找到特征数据，请先运行特征提取")
        return
    
    print(f"加载了 {len(X)} 个样本")
    
    test_size = input("请输入测试集比例（默认: 0.2）: ").strip()
    test_size = float(test_size) if test_size else 0.2
    
    classifier.train(X, y, test_size=test_size)
    
    save_path = input("请输入模型保存路径（默认: models/action_classifier.pkl）: ").strip()
    if not save_path:
        save_path = 'models/action_classifier.pkl'
    
    classifier.save_model(save_path)
    print("\n模型训练完成！")


def run_demo():
    print("\n--- 完整流程演示 ---")
    print("本演示将使用模拟数据运行完整流程\n")
    
    from src.models.action_classifier import main as demo_main
    demo_main()


def main():
    while True:
        print_menu()
        choice = input("请选择操作 (0-5): ").strip()
        
        if choice == '0':
            print("感谢使用，再见！")
            break
        elif choice == '1':
            collect_data()
        elif choice == '2':
            preprocess_data()
        elif choice == '3':
            extract_features()
        elif choice == '4':
            train_model()
        elif choice == '5':
            run_demo()
        else:
            print("无效的选择，请重新输入")


if __name__ == '__main__':
    main()
