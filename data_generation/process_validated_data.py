import os
import json
import argparse
import pandas as pd
import re
import spacy
from tqdm import tqdm
import uuid
import subprocess

# 加载英语语言模型
print("加载SpaCy模型...")
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """清理文本，去除特殊字符"""
    # 处理None和非字符串值
    if text is None:
        return ""
    
    # 确保text是字符串类型
    try:
        text = str(text)
    except:
        print(f"警告: 无法转换为字符串: {type(text)}")
        return ""
    
    # 移除HTML标签
    text = re.sub(r'<.*?>', '', text)
    # 标准化空白
    text = re.sub(r'\s+', ' ', text)
    # 移除多余的标点符号
    text = re.sub(r'([.,!?;:])\1+', r'\1', text)
    return text.strip()

def apply_chunking(text, max_chunk_length=6):
    """
    应用分块算法处理句子
    
    Args:
        text: 输入文本
        max_chunk_length: 最大分块长度
        
    Returns:
        分块列表和每个步骤的决策
    """
    # 处理空文本
    if not text:
        return [], []
        
    doc = nlp(text)
    chunks = []
    steps = []
    current_chunk = []
    current_length = 0
    
    for i, token in enumerate(doc):
        current_chunk.append(token.text)
        current_length += 1
        
        next_token = doc[i+1] if i < len(doc)-1 else None
        
        # 决定是否分块
        split_now = False
        
        # 句子结束
        if token.text in ['.', '!', '?', ';', ':']:
            split_now = True
        # 逗号后分块
        elif token.text == ',' and current_length >= 3:
            split_now = True
        # 到达最大长度
        elif current_length >= max_chunk_length:
            split_now = True
        # 连词后分块
        elif token.pos_ == 'CCONJ' and current_length >= 3:
            split_now = True
        # 介词后分块（如果短语已足够长）
        elif token.pos_ == 'ADP' and current_length >= 4:
            split_now = True
        # 辅助动词后分块
        elif token.pos_ == 'AUX' and current_length >= 3:
            split_now = True
        
        # 记录当前步骤
        step = {
            "word": token.text,
            "decision": "READ" if not split_now else "WRITE",
            "chunk_so_far": " ".join(current_chunk),
            "timestamp": None  # 将在音频处理步骤填充
        }
        steps.append(step)
        
        # 如果决定分块，保存当前分块并重置
        if split_now:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0
    
    # 处理剩余的token
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        # 更新最后一个步骤的决策为WRITE
        if steps:
            steps[-1]["decision"] = "WRITE"
    
    return chunks, steps

def process_validated_tsv(tsv_file, audio_dir, output_file, limit=None):
    """
    处理validated.tsv文件，应用分块算法并生成训练数据
    
    Args:
        tsv_file: validated.tsv文件路径
        audio_dir: 音频文件目录
        output_file: 输出JSON文件路径
        limit: 处理的最大样本数
    """
    print(f"处理validated.tsv文件: {tsv_file}")
    
    # 读取TSV文件，设置low_memory=False解决混合类型警告
    try:
        df = pd.read_csv(tsv_file, sep='\t', low_memory=False)
        print(f"读取了 {len(df)} 行数据")
    except Exception as e:
        print(f"读取TSV文件时出错: {str(e)}")
        return False
    
    # 检查必要的列
    if 'path' not in df.columns or 'sentence' not in df.columns:
        print(f"TSV文件缺少必要的列: {tsv_file}")
        print(f"可用列: {df.columns.tolist()}")
        return False
    
    # 只保留需要的列并清理数据
    df = df[['path', 'sentence']]
    
    # 删除缺失值
    original_count = len(df)
    df = df.dropna(subset=['path', 'sentence'])
    if len(df) < original_count:
        print(f"已删除 {original_count - len(df)} 行包含空值的数据")
    
    # 确保路径是字符串类型
    df['path'] = df['path'].astype(str)
    
    # 限制处理的样本数
    if limit:
        df = df.head(limit)
        print(f"限制处理 {limit} 个样本")
    
    # 处理每个样本
    print("应用分块算法...")
    results = []
    error_count = 0
    
    for _, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # 获取音频路径和文本
            rel_path = row['path']
            text = row['sentence']
            
            # 清理文本
            clean_sentence = clean_text(text)
            
            # 跳过空文本
            if not clean_sentence:
                continue
            
            # 应用分块算法
            chunks, steps = apply_chunking(clean_sentence)
            
            # 跳过无法分块的文本
            if not chunks:
                continue
            
            # 构建绝对音频路径
            audio_path = os.path.join(audio_dir, rel_path)
            
            # 创建样本ID
            sample_id = f"covost2_{uuid.uuid4().hex[:8]}"
            
            # 保存结果
            result = {
                "sample_id": sample_id,
                "audio_path": audio_path,
                "original_text": clean_sentence,
                "chunks": chunks,
                "steps": steps
            }
            results.append(result)
        except Exception as e:
            error_count += 1
            if error_count <= 10:  # 只显示前10个错误
                print(f"处理样本时出错: {str(e)}")
            elif error_count == 11:
                print("更多错误被抑制...")
    
    if error_count > 0:
        print(f"总共有 {error_count} 个样本处理失败")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，保存至 {output_file}，共 {len(results)} 个样本")
    return True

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

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='直接处理Common Voice的validated.tsv文件')
    parser.add_argument('--validated_tsv', required=True, help='validated.tsv文件路径')
    parser.add_argument('--audio_dir', required=True, help='音频文件目录')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--limit', type=int, default=None, help='处理的最大样本数')
    parser.add_argument('--process_all', action='store_true', help='是否执行完整的处理流程')
    parser.add_argument('--whisper_model', default="large-v3", help='Whisper模型名称(tiny, base, small, medium, large-v3等)')
    args = parser.parse_args()
    
    # 创建输出目录结构
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置输出文件路径
    raw_json = os.path.join(args.output_dir, "validated_raw.json")
    processed_audio_dir = os.path.join(args.output_dir, "audio_wav")
    processed_json = os.path.join(args.output_dir, "validated_processed.json")
    final_json = os.path.join(args.output_dir, "validated_final.json")
    
    # 步骤1: 生成初始训练数据
    print("\n步骤1: 生成初始训练数据")
    success = process_validated_tsv(
        args.validated_tsv, 
        args.audio_dir, 
        raw_json, 
        args.limit
    )
    
    if not success:
        print("生成初始训练数据失败")
        exit(1)
    
    # 是否执行完整处理流程
    if args.process_all:
        # 步骤2: 预处理音频文件
        print("\n步骤2: 预处理音频文件")
        cmd = f"python step2/preprocess_audio.py --input_dir {args.audio_dir} --output_dir {processed_audio_dir} --json_file {raw_json} --output_json {processed_json}"
        if run_command(cmd) != 0:
            print("预处理音频文件失败")
            exit(1)
        
        # 步骤3: 对齐音频和文本
        print("\n步骤3: 对齐音频和文本")
        limit_arg = f"--limit {args.limit}" if args.limit else ""
        whisper_arg = f"--whisper_model {args.whisper_model}"
        cmd = f"python step2/align_audio_text.py --input_json {processed_json} --output_json {final_json} {limit_arg} {whisper_arg}"
        if run_command(cmd) != 0:
            print("对齐音频和文本失败")
            exit(1)
        
        print("\n所有处理步骤完成!")
    else:
        print("\n初始数据生成完成! 如需继续处理，可以使用以下命令:")
        print(f"python step2/preprocess_audio.py --input_dir {args.audio_dir} --output_dir {processed_audio_dir} --json_file {raw_json} --output_json {processed_json}")
        whisper_arg = f"--whisper_model {args.whisper_model}"
        limit_arg = f"--limit {args.limit}" if args.limit else ""
        print(f"python step2/align_audio_text.py --input_json {processed_json} --output_json {final_json} {limit_arg} {whisper_arg}")

if __name__ == "__main__":
    main() 