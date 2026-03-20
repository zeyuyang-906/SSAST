import os
import argparse
import librosa
import soundfile as sf
from tqdm import tqdm
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
warnings.filterwarnings("ignore")

def convert_audio(input_file, output_file, target_sr=16000):
    """
    将音频文件转换为WAV格式，并设置采样率
    
    Args:
        input_file: 输入音频文件路径 (mp3)
        output_file: 输出音频文件路径 (wav)
        target_sr: 目标采样率
    """
    try:
        # 加载音频
        audio, sr = librosa.load(input_file, sr=target_sr)
        
        # 保存为WAV格式
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        sf.write(output_file, audio, target_sr)
        
        return True
    except Exception as e:
        print(f"处理文件 {input_file} 时出错: {str(e)}")
        return False

def process_audio_files(input_dir, output_dir, file_list=None, n_workers=4):
    """
    处理目录中的所有音频文件
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        file_list: 需要处理的文件列表 (相对路径)
        n_workers: 并行处理的工作进程数量
    """
    print(f"处理音频文件: {input_dir} -> {output_dir}")
    
    # 如果没有指定文件列表，处理目录中所有mp3文件
    if file_list is None:
        file_list = []
        for root, _, files in os.walk(input_dir):
            for file in files:
                if file.endswith('.mp3'):
                    rel_path = os.path.relpath(os.path.join(root, file), input_dir)
                    file_list.append(rel_path)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建进度条
    pbar = tqdm(total=len(file_list))
    
    # 创建进程池进行并行处理
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {}
        for rel_path in file_list:
            input_file = os.path.join(input_dir, rel_path)
            output_file = os.path.join(output_dir, os.path.splitext(rel_path)[0] + '.wav')
            
            future = executor.submit(convert_audio, input_file, output_file)
            futures[future] = rel_path
        
        success_count = 0
        for future in as_completed(futures):
            rel_path = futures[future]
            try:
                result = future.result()
                if result:
                    success_count += 1
            except Exception as e:
                print(f"处理文件 {rel_path} 时出错: {str(e)}")
            
            pbar.update(1)
    
    pbar.close()
    print(f"处理完成，共 {len(file_list)} 个文件，成功 {success_count} 个")

def update_json_paths(json_file, audio_dir, output_json=None):
    """
    更新JSON文件中的音频路径
    
    Args:
        json_file: 输入JSON文件
        audio_dir: 新的音频目录
        output_json: 输出JSON文件（如果为None则覆盖输入文件）
    """
    print(f"更新JSON文件中的音频路径: {json_file}")
    
    # 加载JSON数据
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 更新音频路径
    for sample in data:
        old_path = sample["audio_path"]
        filename = os.path.basename(old_path)
        new_filename = os.path.splitext(filename)[0] + '.wav'
        new_path = os.path.join(audio_dir, new_filename)
        sample["audio_path"] = new_path
    
    # 保存更新后的JSON
    output_file = output_json if output_json else json_file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"更新完成，保存至 {output_file}")

def extract_file_list_from_json(json_file):
    """
    从JSON文件中提取需要处理的音频文件列表
    
    Args:
        json_file: JSON文件路径
        
    Returns:
        相对路径列表
    """
    print(f"从JSON文件中提取文件列表: {json_file}")
    
    # 加载JSON数据
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 提取音频路径
    paths = []
    for sample in data:
        paths.append(sample["audio_path"])
    
    # 保存相对路径
    rel_paths = [os.path.basename(path) for path in paths]
    
    print(f"提取完成，共 {len(rel_paths)} 个文件")
    return rel_paths

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='预处理COVOST2音频文件')
    parser.add_argument('--input_dir', required=True, help='输入音频目录')
    parser.add_argument('--output_dir', required=True, help='输出音频目录')
    parser.add_argument('--json_file', help='JSON文件路径（用于提取文件列表）')
    parser.add_argument('--output_json', help='更新路径后的输出JSON文件')
    parser.add_argument('--n_workers', type=int, default=4, help='并行处理的工作进程数量')
    args = parser.parse_args()
    
    # 从JSON文件中提取文件列表（如果指定）
    file_list = None
    if args.json_file:
        file_list = extract_file_list_from_json(args.json_file)
    
    # 处理音频文件
    process_audio_files(args.input_dir, args.output_dir, file_list, args.n_workers)
    
    # 更新JSON文件中的音频路径（如果需要）
    if args.json_file and args.output_json:
        update_json_paths(args.json_file, args.output_dir, args.output_json)

if __name__ == "__main__":
    main() 