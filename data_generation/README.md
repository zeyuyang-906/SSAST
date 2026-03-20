# COVOST2 数据处理流程

本目录包含用于处理 COVOST2 数据集的脚本，生成适用于训练同声传译chunk policy模型的数据。

## 依赖安装

首先安装所需的依赖：

```bash
pip install pandas spacy tqdm librosa soundfile numpy torch whisper
python -m spacy download en_core_web_sm
```

## 脚本功能说明

本流程包含以下脚本：

1. **generate_training_data.py** - 读取TSV文件，应用分块算法生成初始训练数据
2. **preprocess_audio.py** - 处理音频文件，将MP3转换为WAV格式
3. **align_audio_text.py** - 使用Whisper模型对齐音频和文本，生成时间戳
4. **run_data_processing.py** - 主脚本，整合所有处理步骤
5. **process_validated_data.py** - 直接处理Common Voice的validated.tsv文件（推荐使用）

## 使用方法

### 推荐方法：直接处理validated.tsv

这是推荐的方法，直接处理Common Voice的validated.tsv文件，避免重复处理相同的音频：

```bash
python step2/process_validated_data.py \
    --validated_tsv /120090131/covost2/audio/en/validated.tsv \
    --audio_dir /120090131/covost2/audio/en/clips \
    --output_dir /120090131/covost2_processed \
    --limit 50000 \
    --whisper_model large-v3 \
    --process_all
```
'''
python step2/filter_high_quality_data.py \
    --input_json /120090131/covost2_processed/validated_final.json \
    --output_dir /120090131/covost2_processed/high_quality \
    --min_score 70 \
    --edge_case_ratio 0.1 \
    --target_count 6000 \
    --split_data
'''
如果不使用`--process_all`参数，则只会生成初始JSON文件，需要手动执行后续步骤。

### 方法一：使用主脚本处理语言对数据

使用主脚本一次性处理所有语言对数据：

```bash
python run_data_processing.py \
    --base_dir /path/to/base/directory \
    --tsv_dir /path/to/covost2/tsv \
    --audio_dir /path/to/covost2/audio/en/clips \
    --language_pairs en_de en_ja en_zh \
    --splits train dev test \
    --limit 100
```

### 方法二：分步处理

如果你想单独运行各个步骤，可以按以下顺序执行：

1. 生成初始训练数据：

```bash
python generate_training_data.py \
    --tsv_file /path/to/covost2/tsv/covost_v2.en_de.train.tsv \
    --audio_dir /path/to/covost2/audio/en/clips \
    --output_file /path/to/output/en_de.train.raw.json \
    --limit 100
```

2. 预处理音频文件（转换为WAV格式）：

```bash
python preprocess_audio.py \
    --input_dir /path/to/covost2/audio/en/clips \
    --output_dir /path/to/output/audio_wav/en_de_train \
    --json_file /path/to/output/en_de.train.raw.json \
    --output_json /path/to/output/en_de.train.processed.json
```

3. 对齐音频和文本：

```bash
python align_audio_text.py \
    --input_json /path/to/output/en_de.train.processed.json \
    --output_json /path/to/output/en_de.train.final.json \
    --whisper_model large-v3 \
    --limit 100
```

## 输出格式

最终输出的JSON文件格式如下：

```json
[
  {
    "sample_id": "covost2_xxxxxxxx",
    "audio_path": "/path/to/audio.wav",
    "original_text": "原始文本内容",
    "chunks": ["分块1", "分块2", ...],
    "steps": [
      {
        "word": "单词1",
        "decision": "READ",
        "chunk_so_far": "当前分块",
        "timestamp": 0.5  // 时间戳（秒）
      },
      ...
    ],
    "word_timestamps": [
      {
        "word": "单词1",
        "start_time": 0.5,
        "end_time": 0.7
      },
      ...
    ]
  },
  ...
]
```

## 注意事项

1. 推荐使用`process_validated_data.py`脚本直接处理validated.tsv文件，这样可以避免重复处理相同的音频。
2. 脚本会自动创建所需的输出目录结构。
3. 音频-文本对齐使用Whisper模型的内置模型，可选模型包括：'tiny', 'base', 'small', 'medium', 'large-v3'等。
4. 默认使用'large-v3'模型，可通过`--whisper_model`参数修改。如需使用更小更快的模型，可以尝试'medium'或'small'。
5. 如果音频处理出错，脚本会生成基于平均单词持续时间的模拟时间戳。
6. 为减少处理时间，可以使用`--limit`参数限制处理的样本数量。 