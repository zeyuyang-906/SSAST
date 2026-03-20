import os
import argparse
import subprocess
import json
from tqdm import tqdm

def run_command(command):
    """执行命令并打印输出"""
    print(f"执行命令: {command}")
    process = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True
    )
    
    for line in process.stdout:
        print(line.strip())
    
    process.wait()
    return process.returncode

def prepare_directory_structure(base_dir):
    """准备目录结构"""
    # 创建必要的目录
    dirs = [
        os.path.join(base_dir, "processed_data"),
        os.path.join(base_dir, "processed_data", "json"),
        os.path.join(base_dir, "processed_data", "audio_wav"),
        os.path.join(base_dir, "processed_data", "final")
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"创建目录: {d}")

def process_language_pair(base_dir, tsv_dir, audio_dir, language_pair, split, limit=None):
    """处理特定语言对的数据"""
    print(f"\n{'='*80}")
    print(f"处理 {language_pair} {split} 数据")
    print(f"{'='*80}")
    
    # 设置路径
    tsv_file = os.path.join(tsv_dir, f"covost_v2.{language_pair}.{split}.tsv")
    raw_json = os.path.join(base_dir, "processed_data", "json", f"{language_pair}.{split}.raw.json")
    processed_audio_dir = os.path.join(base_dir, "processed_data", "audio_wav", f"{language_pair}_{split}")
    processed_json = os.path.join(base_dir, "processed_data", "json", f"{language_pair}.{split}.processed.json")
    final_json = os.path.join(base_dir, "processed_data", "final", f"{language_pair}.{split}.json")
    
    # 限制参数
    limit_arg = f"--limit {limit}" if limit else ""
    
    # 步骤1: 生成初始训练数据
    print("\n步骤1: 生成初始训练数据")
    cmd = f"python step2/generate_training_data.py --tsv_file {tsv_file} --audio_dir {audio_dir} --output_file {raw_json} {limit_arg}"
    if run_command(cmd) != 0:
        print("生成初始训练数据失败")
        return False
    
    # 步骤2: 预处理音频文件
    print("\n步骤2: 预处理音频文件")
    cmd = f"python step2/preprocess_audio.py --input_dir {audio_dir} --output_dir {processed_audio_dir} --json_file {raw_json} --output_json {processed_json}"
    if run_command(cmd) != 0:
        print("预处理音频文件失败")
        return False
    
    # 步骤3: 对齐音频和文本
    print("\n步骤3: 对齐音频和文本")
    cmd = f"python step2/align_audio_text.py --input_json {processed_json} --output_json {final_json} {limit_arg}"
    if run_command(cmd) != 0:
        print("对齐音频和文本失败")
        return False
    
    return True

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='COVOST2数据处理主脚本')
    parser.add_argument('--base_dir', required=True, help='基础目录（输出将保存在此目录下的processed_data文件夹中）')
    parser.add_argument('--tsv_dir', required=True, help='包含TSV文件的目录')
    parser.add_argument('--audio_dir', required=True, help='包含音频文件的目录')
    parser.add_argument('--language_pairs', nargs='+', default=['en_de', 'en_ja', 'en_zh'], help='要处理的语言对列表')
    parser.add_argument('--splits', nargs='+', default=['train', 'dev', 'test'], help='要处理的数据集拆分列表')
    parser.add_argument('--limit', type=int, default=None, help='每个语言对处理的最大样本数')
    args = parser.parse_args()
    
    # 准备目录结构
    prepare_directory_structure(args.base_dir)
    
    # 处理每个语言对和拆分
    for language_pair in args.language_pairs:
        for split in args.splits:
            success = process_language_pair(
                args.base_dir, args.tsv_dir, args.audio_dir, 
                language_pair, split, args.limit
            )
            if not success:
                print(f"处理 {language_pair} {split} 数据失败")
    
    print("\n所有数据处理完成!")

if __name__ == "__main__":
    main() 