import json
import os
import argparse
import numpy as np
import librosa
import re
from collections import Counter
import random
from tqdm import tqdm

def calculate_audio_duration(audio_path):
    """计算音频文件的长度"""
    try:
        return librosa.get_duration(path=audio_path)
    except Exception as e:
        print(f"无法计算音频长度 {audio_path}: {str(e)}")
        return None

def evaluate_timestamp_quality(sample):
    """评估时间戳质量"""
    steps = sample.get("steps", [])
    
    # 检查时间戳完整性
    timestamps = [step.get("timestamp") for step in steps]
    null_timestamps = sum(1 for t in timestamps if t is None)
    null_ratio = null_timestamps / len(timestamps) if timestamps else 1.0
    
    # 检查时间戳递增性
    valid_timestamps = [t for t in timestamps if t is not None]
    if len(valid_timestamps) > 1:
        is_increasing = all(valid_timestamps[i] <= valid_timestamps[i+1] 
                          for i in range(len(valid_timestamps)-1))
    else:
        is_increasing = True
    
    # 计算时间戳质量分数 (0-100)
    timestamp_score = 100 * (1 - null_ratio) * (1 if is_increasing else 0.5)
    
    return timestamp_score, null_ratio, is_increasing

def evaluate_text_quality(sample):
    """评估文本质量"""
    text = sample.get("original_text", "")
    chunks = sample.get("chunks", [])
    
    # 检查句子完整性
    is_complete = text.strip()[-1] in ['.', '?', '!']
    
    # 检查句子长度和复杂度
    word_count = len(text.split())
    chunk_count = len(chunks)
    
    # 检查句子类型
    is_question = '?' in text
    is_complex = (',' in text or ';' in text or ':' in text) and word_count > 8
    
    # 计算文本质量分数 (0-100)
    length_score = min(100, max(0, (word_count - 3) * 10)) if word_count < 13 else max(0, 100 - (word_count - 12) * 5)
    complexity_score = min(100, chunk_count * 30)
    completeness_score = 100 if is_complete else 50
    
    text_score = (length_score * 0.4 + complexity_score * 0.4 + completeness_score * 0.2)
    
    return text_score, {
        "word_count": word_count,
        "chunk_count": chunk_count,
        "is_question": is_question,
        "is_complex": is_complex,
        "is_complete": is_complete
    }

def evaluate_alignment_quality(sample):
    """评估音频文本对齐质量"""
    audio_path = sample.get("audio_path")
    steps = sample.get("steps", [])
    word_timestamps = sample.get("word_timestamps", [])
    
    # 检查音频文件存在
    if not os.path.exists(audio_path):
        return 0, {"audio_exists": False}
    
    # 获取音频长度
    audio_duration = calculate_audio_duration(audio_path)
    if audio_duration is None:
        return 0, {"audio_exists": True, "duration_available": False}
    
    # 检查时间戳是否在合理范围内
    valid_timestamps = [step.get("timestamp") for step in steps if step.get("timestamp") is not None]
    if not valid_timestamps:
        return 0, {"audio_exists": True, "duration_available": True, "has_valid_timestamps": False}
    
    max_timestamp = max(valid_timestamps)
    is_reasonable_range = max_timestamp <= audio_duration * 1.1
    
    # 检查word_timestamps是否与steps数量匹配
    words_match = abs(len(word_timestamps) - len(steps)) <= 2
    
    # 计算一个连贯性分数
    if len(valid_timestamps) > 1:
        avg_diff = np.mean([valid_timestamps[i+1] - valid_timestamps[i] 
                          for i in range(len(valid_timestamps)-1)])
        consistency_score = min(100, max(0, 100 - (avg_diff - 0.3) * 50)) if avg_diff > 0 else 0
    else:
        consistency_score = 50
    
    # 计算总分 (0-100)
    alignment_score = consistency_score * 0.7 + (100 if is_reasonable_range else 0) * 0.2 + (100 if words_match else 0) * 0.1
    
    return alignment_score, {
        "audio_exists": True,
        "duration_available": True,
        "has_valid_timestamps": True,
        "duration": audio_duration,
        "max_timestamp": max_timestamp,
        "is_reasonable_range": is_reasonable_range,
        "words_match": words_match
    }

def evaluate_decision_balance(sample):
    """评估READ/WRITE决策平衡性"""
    steps = sample.get("steps", [])
    
    decisions = [step.get("decision") for step in steps]
    if not decisions:
        return 0
    
    decision_counts = Counter(decisions)
    write_count = decision_counts.get("WRITE", 0)
    read_count = decision_counts.get("READ", 0)
    
    # 计算理想的READ:WRITE比例 (大约3:1到4:1)
    if write_count == 0:
        return 0
    
    ratio = read_count / write_count if write_count > 0 else float('inf')
    ratio_score = min(100, max(0, 100 - abs(ratio - 3.5) * 20))
    
    return ratio_score

def calculate_sample_score(sample, check_audio=True):
    """计算样本总分"""
    # 评估各个维度的质量
    timestamp_score, null_ratio, is_increasing = evaluate_timestamp_quality(sample)
    text_score, text_metrics = evaluate_text_quality(sample)
    decision_score = evaluate_decision_balance(sample)
    
    # 如果需要检查音频，则评估对齐质量
    if check_audio:
        alignment_score, alignment_metrics = evaluate_alignment_quality(sample)
    else:
        alignment_score = 50  # 默认中等分数
        alignment_metrics = {"audio_check_skipped": True}
    
    # 计算加权总分 (0-100)
    total_score = (
        timestamp_score * 0.3 +
        text_score * 0.3 +
        alignment_score * 0.3 +
        decision_score * 0.1
    )
    
    # 收集所有评估指标
    metrics = {
        "timestamp_score": timestamp_score,
        "null_ratio": null_ratio,
        "is_increasing": is_increasing,
        "text_score": text_score,
        "text_metrics": text_metrics,
        "alignment_score": alignment_score if check_audio else None,
        "alignment_metrics": alignment_metrics if check_audio else None,
        "decision_score": decision_score,
        "total_score": total_score
    }
    
    return total_score, metrics

def is_edge_case(sample, metrics):
    """识别边界情况样本"""
    text_metrics = metrics.get("text_metrics", {})
    
    # 定义边界情况的条件
    edge_cases = []
    
    # 1. 极短句子
    if text_metrics.get("word_count", 0) <= 5:
        edge_cases.append("extremely_short")
    
    # 2. 极长句子
    if text_metrics.get("word_count", 0) >= 15:
        edge_cases.append("extremely_long")
    
    # 3. 含有特殊标点的句子
    if re.search(r'[-:;\(\)\[\]"]', sample.get("original_text", "")):
        edge_cases.append("special_punctuation")
    
    # 4. 问句
    if text_metrics.get("is_question", False):
        edge_cases.append("question")
    
    # 5. 具有较多分块的句子
    if text_metrics.get("chunk_count", 0) >= 3:
        edge_cases.append("many_chunks")
    
    # 6. 具有较少时间戳的样本
    if metrics.get("null_ratio", 0) > 0.2:
        edge_cases.append("missing_timestamps")
    
    return edge_cases

def filter_samples(data, min_score=60, edge_case_ratio=0.1, check_audio=True):
    """筛选高质量样本和边界情况样本"""
    all_scores = []
    all_metrics = []
    edge_cases = []
    
    print("评估样本质量...")
    for sample in tqdm(data):
        score, metrics = calculate_sample_score(sample, check_audio)
        sample["quality_score"] = score
        all_scores.append(score)
        all_metrics.append(metrics)
        
        # 识别边界情况
        edge_case_types = is_edge_case(sample, metrics)
        if edge_case_types:
            sample["edge_case_types"] = edge_case_types
            edge_cases.append((sample, score, edge_case_types))
    
    # 筛选高质量样本
    high_quality = [s for s, score in zip(data, all_scores) if score >= min_score]
    print(f"共 {len(data)} 个样本中，{len(high_quality)} 个为高质量样本 (分数 >= {min_score})")
    
    # 按边界情况类型分组
    edge_case_by_type = {}
    for sample, score, types in edge_cases:
        for type_name in types:
            if type_name not in edge_case_by_type:
                edge_case_by_type[type_name] = []
            edge_case_by_type[type_name].append((sample, score))
    
    # 计算需要保留的边界情况数量
    total_to_keep = int(len(high_quality) * edge_case_ratio)
    
    # 从每种边界情况中选择一定数量的样本
    selected_edge_cases = []
    num_types = len(edge_case_by_type)
    if num_types > 0:
        per_type = max(1, total_to_keep // num_types)
        
        for type_name, samples in edge_case_by_type.items():
            # 按分数排序，优先选择分数较高的边界情况
            sorted_samples = sorted(samples, key=lambda x: x[1], reverse=True)
            # 选择每种类型的前N个样本
            selected = sorted_samples[:per_type]
            selected_edge_cases.extend([s[0] for s in selected])
    
    # 去重
    selected_edge_cases = list({s["sample_id"]: s for s in selected_edge_cases}.values())
    
    # 从high_quality中移除已选择的边界情况
    high_quality_ids = set(s["sample_id"] for s in high_quality)
    edge_case_ids = set(s["sample_id"] for s in selected_edge_cases)
    pure_high_quality = [s for s in high_quality if s["sample_id"] not in edge_case_ids]
    
    # 合并结果
    final_selection = pure_high_quality + selected_edge_cases
    
    print(f"最终选择 {len(pure_high_quality)} 个高质量样本 + {len(selected_edge_cases)} 个边界情况样本 = 共 {len(final_selection)} 个样本")
    
    return final_selection, {
        "total_samples": len(data),
        "high_quality_count": len(high_quality),
        "edge_case_count": len(selected_edge_cases),
        "final_count": len(final_selection),
        "edge_case_types": {t: len(s) for t, s in edge_case_by_type.items()},
        "average_score": np.mean(all_scores) if all_scores else 0,
        "score_distribution": {
            "0-20": sum(1 for s in all_scores if 0 <= s < 20),
            "20-40": sum(1 for s in all_scores if 20 <= s < 40),
            "40-60": sum(1 for s in all_scores if 40 <= s < 60),
            "60-80": sum(1 for s in all_scores if 60 <= s < 80),
            "80-100": sum(1 for s in all_scores if 80 <= s <= 100)
        }
    }

def split_data(samples, train_ratio=0.8, dev_ratio=0.1, test_ratio=0.1):
    """将样本分割为训练/开发/测试集"""
    # 随机打乱样本
    random.shuffle(samples)
    
    total = len(samples)
    train_size = int(total * train_ratio)
    dev_size = int(total * dev_ratio)
    
    train_set = samples[:train_size]
    dev_set = samples[train_size:train_size+dev_size]
    test_set = samples[train_size+dev_size:]
    
    return train_set, dev_set, test_set

def main():
    parser = argparse.ArgumentParser(description='筛选高质量训练数据')
    parser.add_argument('--input_json', required=True, help='输入的JSON文件路径')
    parser.add_argument('--output_dir', required=True, help='输出目录')
    parser.add_argument('--min_score', type=float, default=60, help='最低质量分数(0-100)')
    parser.add_argument('--edge_case_ratio', type=float, default=0.1, help='边界情况样本比例')
    parser.add_argument('--target_count', type=int, default=None, help='目标样本数量(如果指定)')
    parser.add_argument('--split_data', action='store_true', help='是否分割数据为训练/开发/测试集')
    parser.add_argument('--skip_audio_check', action='store_true', help='跳过音频检查(加速处理)')
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载数据
    print(f"加载数据: {args.input_json}")
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"加载了 {len(data)} 个样本")
    
    # 筛选样本
    check_audio = not args.skip_audio_check
    selected_samples, stats = filter_samples(
        data, 
        min_score=args.min_score,
        edge_case_ratio=args.edge_case_ratio,
        check_audio=check_audio
    )
    
    # 如果指定了目标样本数量，进行采样
    if args.target_count and args.target_count < len(selected_samples):
        print(f"采样 {args.target_count} 个样本(从 {len(selected_samples)} 个中)")
        # 按分数排序
        selected_samples.sort(key=lambda x: x.get("quality_score", 0), reverse=True)
        # 保留一部分最高分的样本
        top_samples = selected_samples[:int(args.target_count * 0.7)]
        # 从其余样本中随机选择
        remaining = selected_samples[int(args.target_count * 0.7):]
        random_samples = random.sample(remaining, args.target_count - len(top_samples))
        selected_samples = top_samples + random_samples
        random.shuffle(selected_samples)  # 再次打乱
    
    # 保存统计信息
    stats_file = os.path.join(args.output_dir, "filter_stats.json")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    # 如果需要分割数据
    if args.split_data:
        train_set, dev_set, test_set = split_data(selected_samples)
        
        # 保存分割后的数据集
        train_file = os.path.join(args.output_dir, "train.json")
        dev_file = os.path.join(args.output_dir, "dev.json")
        test_file = os.path.join(args.output_dir, "test.json")
        
        with open(train_file, 'w', encoding='utf-8') as f:
            json.dump(train_set, f, ensure_ascii=False, indent=2)
        
        with open(dev_file, 'w', encoding='utf-8') as f:
            json.dump(dev_set, f, ensure_ascii=False, indent=2)
        
        with open(test_file, 'w', encoding='utf-8') as f:
            json.dump(test_set, f, ensure_ascii=False, indent=2)
        
        print(f"数据已分割并保存: 训练集({len(train_set)}), 开发集({len(dev_set)}), 测试集({len(test_set)})")
    else:
        # 保存筛选后的数据
        output_file = os.path.join(args.output_dir, "filtered_data.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(selected_samples, f, ensure_ascii=False, indent=2)
        
        print(f"筛选后的数据已保存至: {output_file}")
    
    print(f"统计信息已保存至: {stats_file}")

if __name__ == "__main__":
    main() 