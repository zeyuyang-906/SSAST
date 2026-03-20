import os
import json
import argparse
import pandas as pd
import re
import spacy
from tqdm import tqdm
import uuid

# 加载英语语言模型
print("加载SpaCy模型...")
nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    """清理文本，去除特殊字符"""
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

def process_tsv_file(tsv_file, audio_dir, output_file, limit=None):
    """
    处理TSV文件，应用分块算法并生成训练数据
    
    Args:
        tsv_file: TSV文件路径
        audio_dir: 音频文件目录
        output_file: 输出JSON文件路径
        limit: 处理的最大样本数
    """
    print(f"处理TSV文件: {tsv_file}")
    
    # 读取TSV文件
    try:
        df = pd.read_csv(tsv_file, sep='\t')
        print(f"读取了 {len(df)} 行数据")
    except Exception as e:
        print(f"读取TSV文件时出错: {str(e)}")
        return False
    
    # 检查必要的列
    if 'path' not in df.columns or 'sentence' not in df.columns:
        print(f"TSV文件缺少必要的列: {tsv_file}")
        print(f"可用列: {df.columns.tolist()}")
        return False
    
    # 限制处理的样本数
    if limit:
        df = df.head(limit)
        print(f"限制处理 {limit} 个样本")
    
    # 处理每个样本
    print("应用分块算法...")
    results = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        # 获取音频路径和文本
        rel_path = row['path']
        text = row['sentence']
        
        # 清理文本
        clean_sentence = clean_text(text)
        
        # 应用分块算法
        chunks, steps = apply_chunking(clean_sentence)
        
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
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，保存至 {output_file}")
    return True

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='为COVOST2数据生成训练数据')
    parser.add_argument('--tsv_file', required=True, help='输入TSV文件')
    parser.add_argument('--audio_dir', required=True, help='音频文件目录')
    parser.add_argument('--output_file', required=True, help='输出JSON文件')
    parser.add_argument('--limit', type=int, default=None, help='处理的最大样本数')
    args = parser.parse_args()
    
    # 处理TSV文件
    success = process_tsv_file(args.tsv_file, args.audio_dir, args.output_file, args.limit)
    
    if success:
        print("处理成功")
    else:
        print("处理失败")
        exit(1)

if __name__ == "__main__":
    main() 