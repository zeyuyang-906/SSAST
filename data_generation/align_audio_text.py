import os
import json
import argparse
from tqdm import tqdm
import librosa
import numpy as np
import torch
import whisper
import warnings
warnings.filterwarnings("ignore")

# 使用Whisper模型进行强制对齐
class AudioTextAligner:
    def __init__(self, model_path="large-v3"):
        print(f"加载Whisper模型: {model_path}...")
        # 检查是否是标准模型名称或本地路径
        try:
            self.model = whisper.load_model(model_path)
            print(f"成功加载模型: {model_path}")
        except RuntimeError as e:
            print(f"无法找到指定模型路径，尝试使用标准模型名称 'large-v3'")
            self.model = whisper.load_model("large-v3")
            
        if torch.cuda.is_available():
            print("使用CUDA加速")
        else:
            print("使用CPU模式")
        
    def align(self, audio_path, text):
        """
        将音频和文本对齐，返回每个单词的时间戳
        
        Args:
            audio_path: 音频文件路径
            text: 文本内容
            
        Returns:
            每个单词的开始和结束时间列表
        """
        try:
            # 使用Whisper进行语音识别和单词级别时间戳提取
            result = self.model.transcribe(
                audio_path, 
                language="en", 
                word_timestamps=True
            )
            
            # 从结果中提取单词时间戳
            word_timestamps = []
            words = text.split()
            result_segments = result.get("segments", [])
            
            # 遍历所有段落中的单词
            all_words = []
            for segment in result_segments:
                segment_words = segment.get("words", [])
                all_words.extend(segment_words)
            
            # 如果识别出的单词数量与原始文本不匹配，使用简单对齐
            if len(all_words) < len(words):
                print(f"警告: 识别出的单词数量({len(all_words)})少于原始文本单词数量({len(words)})")
                # 使用简单的线性分布填充时间戳
                audio_duration = librosa.get_duration(path=audio_path)
                for i, word in enumerate(words):
                    start_time = i * audio_duration / len(words)
                    end_time = (i + 1) * audio_duration / len(words)
                    word_timestamps.append({
                        "word": word,
                        "start_time": float(start_time),
                        "end_time": float(end_time)
                    })
            else:
                # 尝试最佳匹配原始文本中的单词
                for i, word in enumerate(words):
                    if i < len(all_words):
                        whisper_word = all_words[i]
                        word_timestamps.append({
                            "word": word,
                            "start_time": float(whisper_word["start"]),
                            "end_time": float(whisper_word["end"])
                        })
                    else:
                        # 如果超出范围，使用最后一个单词的结束时间作为起点
                        last_end = word_timestamps[-1]["end_time"]
                        word_timestamps.append({
                            "word": word,
                            "start_time": float(last_end),
                            "end_time": float(last_end + 0.3)  # 添加300ms
                        })
            
            # 确保时间戳递增且不重叠
            for i in range(1, len(word_timestamps)):
                if word_timestamps[i]["start_time"] < word_timestamps[i-1]["end_time"]:
                    word_timestamps[i]["start_time"] = word_timestamps[i-1]["end_time"]
                if word_timestamps[i]["end_time"] <= word_timestamps[i]["start_time"]:
                    word_timestamps[i]["end_time"] = word_timestamps[i]["start_time"] + 0.1
            
            return word_timestamps
            
        except Exception as e:
            print(f"处理文件 {audio_path} 时出错: {str(e)}")
            # 返回简单的估计时间戳
            words = text.split()
            avg_word_duration = 0.3  # 平均每个单词0.3秒
            
            word_timestamps = []
            for i, word in enumerate(words):
                start_time = i * avg_word_duration
                end_time = (i + 1) * avg_word_duration
                word_timestamps.append({
                    "word": word,
                    "start_time": start_time,
                    "end_time": end_time
                })
                
            return word_timestamps

def process_sample(sample, aligner):
    """
    处理单个样本，对齐音频和文本
    """
    audio_path = sample["audio_path"]
    text = sample["original_text"]
    
    # 检查音频文件是否存在
    if not os.path.exists(audio_path):
        print(f"警告: 音频文件不存在 {audio_path}")
        # 生成模拟时间戳
        words = text.split()
        avg_word_duration = 0.3  # 平均每个单词0.3秒
        
        word_timestamps = []
        for i, word in enumerate(words):
            start_time = i * avg_word_duration
            end_time = (i + 1) * avg_word_duration
            word_timestamps.append({
                "word": word,
                "start_time": start_time,
                "end_time": end_time
            })
    else:
        # 对齐音频和文本
        word_timestamps = aligner.align(audio_path, text)
    
    # 更新步骤中的时间戳
    for step, timestamp in zip(sample["steps"], word_timestamps):
        step["timestamp"] = timestamp["start_time"]
    
    # 添加时间戳信息
    sample["word_timestamps"] = word_timestamps
    
    return sample

def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='为COVOST2数据生成音频-文本对齐')
    parser.add_argument('--input_json', required=True, help='输入JSON文件(从generate_training_data.py生成)')
    parser.add_argument('--output_json', required=True, help='输出JSON文件')
    parser.add_argument('--limit', type=int, default=None, help='处理的最大样本数')
    parser.add_argument('--whisper_model', default="large-v3", help='Whisper模型名称(tiny, base, small, medium, large-v3等)')
    args = parser.parse_args()
    
    # 加载JSON数据
    print(f"加载数据: {args.input_json}")
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 如果有限制，只处理部分样本
    if args.limit:
        data = data[:args.limit]
        print(f"限制处理 {args.limit} 个样本")
    
    # 创建对齐器
    aligner = AudioTextAligner(model_path=args.whisper_model)
    
    # 处理每个样本
    print("开始对齐音频和文本...")
    processed_data = []
    for sample in tqdm(data):
        processed_sample = process_sample(sample, aligner)
        processed_data.append(processed_sample)
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    
    # 保存结果
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，保存至 {args.output_json}")

if __name__ == "__main__":
    main() 