import spacy
import re
from spacy.tokens import Doc, Token

# 加载 spaCy 的英语模型
nlp = spacy.load("en_core_web_trf")

# 测试文本
text = "I would like to invite you on a little thought experiment."

# 处理文本
doc = nlp(text)
# 输出 spaCy 解析结果
for token in doc:
    print(f"Token: {token.text}, POS: {token.pos_}, Dep: {token.dep_}, Head: {token.head.text}")

# 缓存和结果存储
cache = []
wait = []  # 等待队列
output = []

# 最大语块长度限制
MAX_CHUNK_LENGTH = 6  # 进一步降低最大语块长度
MIN_CHUNK_LENGTH = 2  # 保持最小语块长度

# 检查等待队列中是否有特定条件的token
def has_in_wait(wait_queue, condition_func):
    """
    检查等待队列中是否有满足特定条件的token
    """
    return any(condition_func(token) for token in wait_queue)

# 检查特定文本、词性或依存关系
def has_text(tokens, text_list):
    return any(token.text in text_list for token in tokens)

def has_pos(tokens, pos_list):
    return any(token.pos_ in pos_list for token in tokens)

def has_dep(tokens, dep_list):
    return any(token.dep_ in dep_list for token in tokens)

# 获取token的完整短语
def get_complete_phrase(token):
    """获取以给定token为头的完整短语"""
    if not token or not token.subtree:
        return []
    
    # 获取子树中的所有token，并按原始顺序排序
    phrase_tokens = sorted(list(token.subtree), key=lambda t: t.i)
    return phrase_tokens

# 原来的分块判断函数（为了支持比较功能）
def should_wait(cache, wait):
    """判断是否应该继续等待更多token而不形成语块"""
    
    # 词组不应被分开的情况
    # 1. 缓存为空或太短
    if len(cache) == 0:
        return True
        
    # 2. 连接词和后续内容
    if has_text(wait, ["-", "'s", "'m", "'re", "'ve", "'ll", "'d"]):
        return True
    
    # 3. 标点符号可能指示不完整短语
    if has_pos(wait, ["PUNCT"]) and not has_text(wait, [".", ",", ";", ":", "!", "?"]):
        return True
    
    # 4. 动词与其紧密相关的成分
    if cache[-1].pos_ == 'VERB' and has_dep(wait, ['npadvmod', 'dobj', 'prt']):
        return True
    
    # 5. 名词与后续修饰成分
    if cache[-1].pos_ == 'NOUN' and (
        has_dep(wait, ['compound', 'amod', 'appos']) or 
        (has_pos(wait, ['ADP']) and has_dep(wait, ['prep']))
    ):
        return True
    
    # 6. 形容词与其修饰成分
    if cache[-1].pos_ == 'ADJ' and has_dep(wait, ['advmod']):
        return True
    
    # 7. 复合谓语结构
    if cache[-1].pos_ in ['AUX', 'VERB'] and has_pos(wait, ['VERB']):
        return True
        
    return False

def should_chunk(cache, wait):
    """判断当前缓存是否应该形成一个完整语块"""
    
    # 0. 达到最大长度限制
    if len(cache) >= MAX_CHUNK_LENGTH:
        return True
    
    # 缓存为空则不形成语块
    if len(cache) == 0:
        return False
        
    last_token = cache[-1]
    
    # 1. 句子结束标点
    if last_token.pos_ == 'PUNCT' and last_token.text in [".", ",", ";", ":", "!", "?"]:
        return True
    
    # 2. 主谓结构完成
    if (has_dep(cache, ['nsubj']) and 
        last_token.pos_ == 'VERB' and
        not has_dep(wait, ['dobj', 'prt', 'prep'])):
        return True
        
    # 3. 完整名词短语
    if last_token.pos_ == 'NOUN' and (
        has_pos(wait, ['VERB', 'AUX']) or 
        has_dep(wait, ['ROOT', 'nsubj']) or
        has_pos(wait, ['CCONJ', 'SCONJ'])
    ):
        return True
    
    # 4. 完整介词短语
    if last_token.dep_ == 'pobj' and has_pos(cache, ['ADP']):
        return True
    
    # 5. 完整从句
    if has_dep(cache, ['ccomp', 'advcl', 'relcl']) and not should_wait(cache, wait):
        return True
    
    # 6. 连词作为语块分界
    if last_token.pos_ in ['CCONJ', 'SCONJ'] and len(cache) == 1:
        return True
        
    # 7. 代词可单独成块
    if last_token.pos_ == 'PRON' and last_token.dep_ == 'nsubj' and len(cache) == 1:
        return True
    
    # 8. 完整副词短语
    if last_token.pos_ == 'ADV' and not has_dep(wait, ['advmod']):
        return True
        
    return False

# 原来的语法单元判断规则（为了支持比较功能）
def is_complete_phrase(cache, wait):
    """
    判断缓存中的单词是否形成一个完整的语法单元。
    返回 True 表示形成了完整的语块，返回 False 表示未形成完整语块。
    """
    # 如果应该等待更多token
    if should_wait(cache, wait):
        return False
        
    # 如果满足形成语块的条件
    if should_chunk(cache, wait):
        return True
        
    # 默认情况不形成语块
    return False

# 检查是否是不完整词组
def is_incomplete_unit(tokens):
    """检查是否是一个不完整的语法单元，如冠词后缺少名词等"""
    if not tokens:
        return False
    
    # 冠词后应该跟名词
    if tokens[-1].pos_ == 'DET':
        return True
    
    # 形容词通常修饰后续名词
    if tokens[-1].pos_ == 'ADJ' and not any(t.pos_ == 'NOUN' for t in tokens):
        # 检查是否有后续的名词
        next_tokens = [t for t in tokens[-1].doc if t.i > tokens[-1].i and t.pos_ == 'NOUN']
        if next_tokens and next_tokens[0].i - tokens[-1].i < 3:  # 如果近距离有名词
            return True
    
    # 介词应该带宾语
    if tokens[-1].pos_ == 'ADP' and tokens[-1].dep_ == 'prep':
        return True
    
    # 缺少重要成分的动词短语
    if tokens[-1].pos_ == 'VERB':
        # 有宾语依赖但没有出现在当前tokens中
        children = list(tokens[-1].children)
        has_dobj = any(child.dep_ == 'dobj' for child in children)
        all_dobj_included = all(child in tokens for child in children if child.dep_ == 'dobj')
        if has_dobj and not all_dobj_included:
            return True
    
    return False

# 改进的分块策略，使用完整的依存关系树信息
def advanced_chunking(doc):
    """
    基于完整句法分析的高级分块策略
    
    Args:
        doc: spaCy处理后的文档
        
    Returns:
        分块后的文本列表
    """
    chunks = []
    current_chunk = []
    
    # 根据依存句法分析识别主要的语块边界
    for i, token in enumerate(doc):
        # 将当前token添加到当前块
        current_chunk.append(token)
        
        # 构成完整语块的条件
        should_split = False
        
        # 1. 句子结束标点
        if token.pos_ == 'PUNCT' and token.text in [".", ",", ";", ":", "!", "?"]:
            should_split = True
        
        # 2. 主要从句边界
        elif token.dep_ in ['ccomp', 'xcomp', 'advcl', 'relcl'] and token.i > 0:
            should_split = True
        
        # 3. 连词边界 (CCONJ, SCONJ)
        elif token.pos_ in ['CCONJ', 'SCONJ'] and i < len(doc) - 1:
            # 确保连词后面有内容
            should_split = True
        
        # 4. 情态动词后拆分 (新增)
        elif token.pos_ == 'AUX' and i < len(doc) - 1 and token.dep_ in ['aux', 'auxpass']:
            # 如果当前块长度已达到最小值，且后面跟着另一个动词
            if len(current_chunk) >= MIN_CHUNK_LENGTH and doc[i+1].pos_ in ['VERB', 'AUX']:
                should_split = True
        
        # 5. 介词短语完成 (介词+宾语)
        elif token.dep_ == 'pobj' and any(t.pos_ == 'ADP' for t in current_chunk):
            should_split = True
        
        # 6. 主谓结构完成 (主语+谓语)
        elif token.pos_ == 'VERB':
            # 更加积极地在动词后分块，特别是主要动词
            if token.dep_ == 'ROOT':
                # 主要谓语动词
                should_split = True
            elif token.dep_ not in ['xcomp', 'ccomp', 'conj', 'advcl']:
                # 谓语动词但非从句部分
                # 检查是否有宾语
                has_obj = False
                for child in token.children:
                    if child.dep_ in ['dobj', 'iobj'] and child.i > token.i:
                        has_obj = True
                        break
                
                # 如果没有宾语依赖或宾语已包含在当前块中，则分块
                if not has_obj or all(child in current_chunk for child in token.children if child.dep_ in ['dobj', 'iobj']):
                    should_split = True
        
        # 7. 宾语完成后
        elif token.dep_ in ['dobj', 'pobj', 'iobj'] and token.head.pos_ == 'VERB':
            # 如果动词的宾语已经处理完毕，形成一个语块
            if token.head in current_chunk:
                should_split = True
        
        # 8. 宾语内部的长名词短语拆分 (新增)
        elif token.pos_ == 'NOUN' and token.dep_ in ['dobj', 'pobj']:
            # 如果宾语前有形容词或限定词，且当前语块长度已达到3个词以上
            if len(current_chunk) >= 3 and any(t.dep_ in ['det', 'amod'] for t in current_chunk):
                should_split = True
                
        # 9. 动词不定式标记
        elif token.pos_ == 'PART' and token.text == 'to' and i > 0 and doc[i-1].pos_ in ['AUX', 'VERB']:
            should_split = True
        
        # 10. 能力动词后分块 (新增)
        elif token.text in ['able', 'going'] and i > 0 and doc[i-1].text == 'been':
            should_split = True
            
        # 11. "to + 动词"结构后分块 (新增)
        elif token.pos_ == 'VERB' and i > 0 and doc[i-1].text == 'to' and doc[i-1].pos_ == 'PART':
            should_split = True
            
        # 12. 长的副词短语后分块 (新增)
        elif token.pos_ == 'ADV' and len(current_chunk) >= 3:
            should_split = True
        
        # 13. 主语完成 (在长主语后分块)
        elif token.dep_ == 'nsubj' and len(current_chunk) >= 3:
            # 长主语短语后分块
            should_split = True
        
        # 14. 名词短语完成
        elif token.pos_ == 'NOUN' and not any(t.dep_ == 'compound' and t.i > token.i for t in doc):
            # 确保不是复合名词的一部分
            # 检查是否是主语
            if token.dep_ == 'nsubj':
                # 检查是否有后续动词
                if i < len(doc) - 1 and any(t.pos_ == 'VERB' for t in doc[i+1:min(i+3, len(doc))]):
                    # 主语后跟动词，适合分块
                    should_split = True
            # 名词作为宾语时
            elif token.dep_ in ['dobj', 'pobj'] and len(current_chunk) >= 3:
                should_split = True
                
        # 15. 最大长度限制，降低阈值增加分块频率
        if len(current_chunk) >= MAX_CHUNK_LENGTH:
            should_split = True
        
        # 检查是否需要分块
        if should_split and not is_incomplete_unit(current_chunk):
            # 添加当前块并重置
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = []
    
    # 添加最后一个块
    if current_chunk:
        chunks.append(current_chunk)
    
    # 将tokens列表转换为文本
    text_chunks = [" ".join([t.text for t in chunk]) for chunk in chunks]
    
    # 后处理：合并过短的语块
    i = 0
    while i < len(text_chunks) - 1:
        current_len = len(text_chunks[i].split())
        next_len = len(text_chunks[i+1].split())
        
        # 如果当前块和下一个块都太短并且合并后不超过最大长度
        if current_len < MIN_CHUNK_LENGTH and next_len < MIN_CHUNK_LENGTH and current_len + next_len <= MAX_CHUNK_LENGTH:
            # 合并这两个块
            text_chunks[i] = text_chunks[i] + " " + text_chunks[i+1]
            text_chunks.pop(i+1)
        else:
            i += 1
    
    # 再次后处理：检查并拆分仍然过长的块 (超过6个词)
    final_chunks = []
    for chunk in text_chunks:
        words = chunk.split()
        if len(words) > 6:
            # 尝试在介词、连词处拆分
            split_points = []
            for j, word in enumerate(words[1:-1], 1):  # 跳过首尾词
                if word.lower() in ["to", "in", "on", "at", "with", "for", "about", "that", "and", "or", "but"]:
                    split_points.append(j)
                    
            if split_points:
                # 选择最中间的分割点
                mid_point = split_points[len(split_points) // 2]
                final_chunks.append(" ".join(words[:mid_point]))
                final_chunks.append(" ".join(words[mid_point:]))
            else:
                # 如果没有找到合适的分割点，就在中间拆分
                mid = len(words) // 2
                final_chunks.append(" ".join(words[:mid]))
                final_chunks.append(" ".join(words[mid:]))
        else:
            final_chunks.append(chunk)
            
    return final_chunks

# 评估分块结果的函数
def evaluate_chunks(chunks):
    """评估分块结果的质量"""
    chunk_lengths = [len(chunk.split()) for chunk in chunks]
    avg_length = sum(chunk_lengths) / len(chunk_lengths) if chunks else 0
    
    result = {
        "chunks_count": len(chunks),
        "avg_chunk_length": avg_length,
        "chunk_lengths": chunk_lengths,
        "max_chunk_length": max(chunk_lengths) if chunks else 0,
        "min_chunk_length": min(chunk_lengths) if chunks else 0
    }
    
    return result

# 测试例句函数
def test_sentence(text, verbose=True):
    """
    测试一个句子的分块效果
    
    Args:
        text: 要处理的文本
        verbose: 是否打印详细过程
    
    Returns:
        分块结果列表
    """
    # 处理文本
    doc = nlp(text)
    
    if verbose:
        print(f"\n\n================ 测试句子: '{text}' ================")
        # 输出 spaCy 解析结果
        print("\n--- 语法分析 ---")
        for token in doc:
            print(f"Token: {token.text}, POS: {token.pos_}, Dep: {token.dep_}, Head: {token.head.text}")
    
    # 使用改进的分块策略
    chunks = advanced_chunking(doc)
    
    # 打印最终结果
    if verbose:
        print("\n--- 最终输出 ---")
        print("所有语块:", chunks)
        output_sentence = ' | '.join(chunks)
        print("完整句子:", output_sentence)
    
    # 评估分块结果
    evaluation = evaluate_chunks(chunks)
    if verbose:
        print("\n--- 分块评估 ---")
        for metric, value in evaluation.items():
            print(f"{metric}: {value}")
    
    return chunks, evaluation

# 对比新旧分块方法
def compare_chunking_methods(text):
    """比较原始和改进的分块方法"""
    doc = nlp(text)
    
    # 原始方法
    cache = []
    wait = []
    output = []
    
    for token in doc:
        wait.append(token)
        if len(wait) > 1:
            current_token = wait.pop(0)
            cache.append(current_token)
            is_complete = is_complete_phrase(cache, wait)
            if is_complete:
                phrase = " ".join([t.text for t in cache])
                output.append(phrase)
                cache = []
    
    while wait:
        current_token = wait.pop(0)
        cache.append(current_token)
    
    if cache:
        phrase = " ".join([t.text for t in cache])
        output.append(phrase)
    
    # 改进方法
    new_chunks = advanced_chunking(doc)
    
    # 比较结果
    print("\n========== 分块方法对比 ==========")
    print(f"原句: {text}")
    print(f"原方法: {' | '.join(output)}")
    print(f"新方法: {' | '.join(new_chunks)}")
    
    # 评估
    old_eval = evaluate_chunks(output)
    new_eval = evaluate_chunks(new_chunks)
    
    print("\n--- 评估对比 ---")
    metrics = ["chunks_count", "avg_chunk_length", "max_chunk_length", "min_chunk_length"]
    for metric in metrics:
        print(f"{metric}: 原方法={old_eval[metric]}, 新方法={new_eval[metric]}")
    
    return output, new_chunks

# 高级测试函数：测试多种复杂句型
def run_comprehensive_test():
    """测试多种复杂句型，检验分块算法效果"""
    
    # 1. 长主语结构
    long_subject = "The extremely talented young scientist who recently won the prestigious international award for her groundbreaking research presented her findings yesterday."
    
    # 2. 复杂嵌套从句
    nested_clauses = "Although he knew that what she had told him about the situation that occurred last week was probably true, he still had some doubts that needed to be addressed before making a decision."
    
    # 3. 并列结构
    parallel_structure = "She not only completed the assignment on time but also included additional research, detailed analysis, and comprehensive recommendations for future improvements."
    
    # 4. 各种问句
    questions = [
        "What do you think we should do about this unexpected problem that has suddenly emerged?",
        "Could you please explain how the system that was implemented last month is supposed to function under these new circumstances?",
        "Why would anyone believe that such a complex issue could be resolved so quickly without addressing the underlying structural problems?"
    ]
    
    # 5. 被动语态复杂结构
    passive_voice = "The innovative technology developed by the research team has been extensively tested and is now being considered for implementation in various industrial applications worldwide."
    
    # 6. 学术/技术语言
    academic = "Recent studies have demonstrated that the hypothesized correlation between these variables cannot be adequately explained by conventional theoretical frameworks without accounting for mediating factors."
    
    # 7. 条件句和复杂时态
    conditionals = "If they had arrived earlier, they would have been able to see the rare phenomenon that scientists had been monitoring for several decades before it finally occurred yesterday evening."
    
    # 8. 引语和对话
    quotations = "\"I strongly believe,\" the expert emphatically stated during the controversial debate, \"that we must reconsider our fundamental assumptions about how these systems interact before drawing any definitive conclusions.\""
    
    # 9. 非标准语序
    inverted_order = "Only after extensive deliberation did the committee reach a consensus on how the limited resources should be allocated among the competing projects."
    
    # 10. 长距离依赖
    long_dependency = "The key insight that ultimately led to the breakthrough which revolutionized the entire field came not from experienced researchers but from a young graduate student who approached the problem from an entirely different perspective."

    # 11. 各种标点和列表结构
    punctuation_heavy = "The proposed solution addresses three main issues: resource allocation (which has been problematic), timeline management (often overlooked), and stakeholder communication — all critical factors for success."
    
    # 12. 法律/合同语言
    legal = "The party of the first part shall, within thirty (30) days of the execution of this agreement, provide to the party of the second part all relevant documentation, including but not limited to: financial records, operational guidelines, and personnel information."
    
    # 13. 隐喻和修辞复杂结构
    metaphorical = "The delicate tapestry of international relations, woven through centuries of conflict and cooperation, can unravel at the slightest pull of nationalist sentiment or economic distress."
    
    # 14. 非常口语的结构
    casual_complex = "So, like, the thing is, you know how we were talking about that stuff yesterday? Well, it turns out that — and I'm totally serious here — everything we thought was actually kinda, um, not exactly right, if you know what I mean."
    
    # 15. 长定语从句
    long_relative = "The ancient manuscript that historians had believed was lost during the bombing of the library where it had been stored for generations was recently discovered in the basement of a small rural museum by a visiting scholar."
    
    # 收集所有测试句子
    all_test_sentences = [
        long_subject,
        nested_clauses,
        parallel_structure,
        *questions,
        passive_voice,
        academic,
        conditionals,
        quotations,
        inverted_order,
        long_dependency,
        punctuation_heavy,
        legal,
        metaphorical,
        casual_complex,
        long_relative
    ]
    
    # 测试所有句子
    print("\n\n========== 复杂句型测试结果 ==========\n")
    print("{:<5} {:<10} {:<10} {:<15}".format("编号", "语块数", "平均长度", "结构类型"))
    print("-" * 60)
    
    results = []
    for i, sentence in enumerate(all_test_sentences):
        # 获取句子类型
        if i < 3:
            types = ["长主语", "嵌套从句", "并列结构"][i]
        elif i < 6:
            types = "问句"
        else:
            types = ["被动语态", "学术语言", "条件句", "引语对话", "非标准语序", 
                    "长距离依赖", "多标点", "法律语言", "隐喻修辞", "口语化", "长定语从句"][i-6]
            
        # 获取分块结果
        chunks, eval_results = test_sentence(sentence, verbose=False)
        
        # 记录结果
        print("{:<5} {:<10} {:<10.2f} {:<15}".format(
            i+1, 
            eval_results["chunks_count"], 
            eval_results["avg_chunk_length"],
            types
        ))
        
        results.append((sentence, chunks, types))
    
    # 详细输出每个句子的分块结果
    print("\n\n========== 详细分块结果 ==========\n")
    for i, (sentence, chunks, types) in enumerate(results):
        print(f"\n===== 测试 {i+1}: {types} =====")
        print(f"原句: {sentence}")
        print(f"分块: {' | '.join(chunks)}")
        
        # 计算每个语块的单词数
        word_counts = [len(chunk.split()) for chunk in chunks]
        print(f"各语块词数: {word_counts}")
    
    # 返回总体评估
    total_chunks = sum(len(result[1]) for result in results)
    total_sentences = len(results)
    avg_chunks_per_sentence = total_chunks / total_sentences
    
    print("\n===== 总体评估 =====")
    print(f"测试句子总数: {total_sentences}")
    print(f"总语块数: {total_chunks}")
    print(f"平均每句分块数: {avg_chunks_per_sentence:.2f}")
    
    # 分析语块长度分布
    all_lengths = []
    for _, chunks, _ in results:
        all_lengths.extend([len(chunk.split()) for chunk in chunks])
    
    length_distribution = {}
    for length in all_lengths:
        if length not in length_distribution:
            length_distribution[length] = 0
        length_distribution[length] += 1
    
    print("\n语块长度分布:")
    for length in sorted(length_distribution.keys()):
        percentage = (length_distribution[length] / len(all_lengths)) * 100
        print(f"{length}词: {length_distribution[length]}个 ({percentage:.1f}%)")
    
# 添加终极测试函数
def run_final_comprehensive_test():
    """
    进行最终全面测试，覆盖各种可能的边缘情况和特殊用例
    """
    print("\n\n==================================================")
    print("============= 终极测试开始 ======================")
    print("==================================================\n")
    
    # 1. 各种长度的句子
    extreme_length = [
        # 极短句
        "I understand.",
        "Please continue.",
        "What happened?",
        # 极长句
        "Despite numerous attempts by international organizations to broker a lasting peace agreement, the ongoing conflict in the region has continued to escalate, with both sides accusing each other of violations of previous ceasefires and unwillingness to engage in meaningful dialogue that could potentially lead to a resolution acceptable to all parties involved in this complex geopolitical situation that has historical roots dating back several centuries.",
    ]
    
    # 2. 包含数字、日期和时间的句子
    numerical = [
        "On January 15, 2023, at approximately 3:45 PM, the company announced a 25% increase in quarterly revenue, reaching $1.75 billion, which exceeded analysts' expectations by about 2.3 percentage points.",
        "According to the latest research, children aged 5-12 spend an average of 7.5 hours per day on electronic devices, which represents a 300% increase since 2010.",
    ]
    
    # 3. 专有名词和专业术语
    named_entities = [
        "Dr. Robert J. Smith from Johns Hopkins University collaborated with researchers at the Max Planck Institute for Quantum Physics in Munich, Germany on developing the next-generation quantum computer architecture.",
        "The SpaceX Falcon Heavy rocket successfully launched NASA's Europa Clipper mission from Kennedy Space Center in Florida toward Jupiter's ice-covered moon.",
    ]
    
    # 4. 嵌套引用和复杂标点
    quotes_punctuation = [
        "\"When she told me, 'I don't think this is going to work out,' I wasn't sure—to be honest—if she meant the project or our relationship,\" he explained with a sigh.",
        "The manuscript (dated 1842—though some scholars suggest it might be older) contains several annotations in what appears to be a different hand; these notes (particularly those on pages 17–23) provide crucial context for understanding the author's intentions.",
    ]
    
    # 5. 混合多语言元素
    multilingual = [
        "She greeted everyone with a cheerful \"Bonjour!\" before explaining the concept of \"Zeitgeist\" and how it relates to the Italian notion of \"dolce far niente.\"",
        "His email signature included the Latin phrase \"Carpe diem\" and the Japanese concept of \"ikigai\" — both principles he tried to incorporate into his daily life.",
    ]
    
    # 6. 非标准语法和口语表达
    nonstandard = [
        "So I'm like, seriously? And he goes, yeah totally, and I'm thinking to myself, no way that happened, right?",
        "Whatcha gonna do when they come for you, huh? Ain't nobody got time for that kinda stuff no more, y'know what I mean?",
    ]
    
    # 7. 网络语言和缩写
    internet_speak = [
        "OMG, I can't even! That movie was lit AF and I'm literally dying rn... BTW, IMO the sequel won't be as good, TBH.",
        "The CEO's email read: \"FYI - Q3 reports due EOD Friday. ASAP response needed. NB: Include ROI metrics. TIA.\"",
    ]
    
    # 8. 句法歧义结构
    ambiguous = [
        "They saw the man with the telescope on the hill behind the house that Jack built.",
        "Time flies like an arrow; fruit flies like a banana.",
    ]
    
    # 9. 技术和学术语言
    technical = [
        "The intricate interplay between epigenetic modifications and transcriptional regulation mechanisms elucidates the phenotypic plasticity observed in cellular responses to environmental perturbations.",
        "The quantum entanglement of non-local particles demonstrates superluminal information transfer, albeit without violating relativistic causality due to the no-communication theorem's constraints on observable outcomes.",
    ]
    
    # 10. 法律和合同语言
    legal = [
        "The party of the first part hereby agrees to indemnify, defend, and hold harmless the party of the second part from and against any and all claims, damages, liabilities, costs, and expenses, including without limitation reasonable attorneys' fees and costs, arising out of or related to any breach of this Agreement.",
        "Notwithstanding anything to the contrary contained herein, the limitations of liability set forth in Section 7 shall not apply to damages arising from bodily injury to persons or damage to property, from a breach of fiduciary duty, from gross negligence, or from willful misconduct.",
    ]
    
    # 11. 诗歌和韵文
    poetic = [
        "Shall I compare thee to a summer's day? Thou art more lovely and more temperate. Rough winds do shake the darling buds of May, and summer's lease hath all too short a date.",
        "Two roads diverged in a yellow wood, and sorry I could not travel both and be one traveler, long I stood and looked down one as far as I could to where it bent in the undergrowth.",
    ]
    
    # 12. 嵌套条件和假设
    nested_conditionals = [
        "If, and only if, the conditions specified in section A are met, and assuming that no force majeure event has occurred as defined in paragraph 12, then the agreement would, in principle, become effective, unless otherwise stipulated by mutual written consent.",
        "Had he known what would happen if she decided to leave, which she wouldn't have considered had he told her what he knew about the situation that might develop should the information become public, he might have acted differently.",
    ]
    
    # 13. 否定和双重否定
    negations = [
        "It is not unreasonable to suggest that no small amount of evidence points to the not insignificant possibility that we cannot rule out the absence of extraterrestrial influence in these unexplained phenomena.",
        "I don't disagree that it wouldn't be inappropriate to consider not excluding the possibility that we shouldn't ignore the potential benefits.",
    ]
    
    # 14. 倒装句和非常规语序
    inverted = [
        "Rarely have I seen such determination in a young researcher as is displayed by Dr. Chen in her pursuit of this elusive solution.",
        "Not only did he refuse the offer, but also did he criticize the very premise on which it was based, so offended was he by the implications.",
    ]
    
    # 15. 省略和不完整句子
    elliptical = [
        "Why bother? When clearly nothing to gain. Better options elsewhere.",
        "The first to arrive? Probably John. If not, then possibly Sarah. But definitely not Mark.",
    ]
    
    # 16. 带有列表的句子
    lists = [
        "The following items must be included in your application: 1) a completed form, 2) three letters of recommendation, 3) official transcripts from all institutions attended, and 4) a statement of purpose not exceeding 500 words.",
        "Major challenges facing the project include: first, securing adequate funding; second, obtaining necessary regulatory approvals; third, recruiting qualified personnel; and finally, meeting the aggressive timeline established by stakeholders.",
    ]
    
    # 17. 包含数学和科学符号描述
    symbols = [
        "The equation E=mc² revolutionized physics by establishing mass-energy equivalence, while the formula for the area of a circle, A=πr², has been known since ancient times.",
        "In quantum mechanics, the Heisenberg Uncertainty Principle can be expressed as ΔxΔp ≥ ħ/2, indicating the fundamental limits of measurement precision at quantum scales.",
    ]
    
    # 18. 混合语态和时态复杂句
    tense_voice_mix = [
        "Having been working continuously for twelve hours, the team was exhausted, but their prototype would soon be completed, after which they would have been working on this project for exactly one year.",
        "The document had been being processed when the system crashed, and now it has been having to be completely rewritten by staff who will have been feeling increasingly frustrated.",
    ]
    
    # 19. 包含无限和分词结构
    verbals = [
        "Planning to arrive early, hoping to make a good impression, expecting to be interviewed immediately, only to discover the meeting had been rescheduled, she left feeling disappointed and questioning her preparation strategy.",
        "To understand is to forgive; to forgive is to heal; to heal is to grow; growing continuously being the ultimate goal of conscious existence.",
    ]
    
    # 20. 包含比喻和修辞的句子
    figurative = [
        "The stock market, a temperamental beast with the memory of an elephant and the skittishness of a deer, devoured the small investors' savings while the financial predators circled overhead, waiting for the opportune moment to swoop down and claim their feast.",
        "Her words were daggers wrapped in silk; his response, a shield of iron forged in the furnace of past betrayals, deflected the attack but left both combatants wounded in a battle where victory meant only less devastating loss.",
    ]
    
    # 收集所有测试句子
    all_categories = [
        extreme_length, numerical, named_entities, quotes_punctuation, multilingual,
        nonstandard, internet_speak, ambiguous, technical, legal, poetic,
        nested_conditionals, negations, inverted, elliptical, lists, symbols,
        tense_voice_mix, verbals, figurative
    ]
    
    category_names = [
        "极端长度", "数字日期", "专有名词", "引用标点", "多语言",
        "非标准语法", "网络语言", "句法歧义", "技术学术", "法律合同", "诗歌韵文",
        "嵌套条件", "否定结构", "倒装句", "省略结构", "列表结构", "数学符号",
        "混合时态", "无限分词", "比喻修辞"
    ]
    
    all_test_sentences = []
    for category in all_categories:
        all_test_sentences.extend(category)
    
    # 测试结果存储
    all_results = []
    category_index = 0
    sentence_in_category = 0
    
    # 测试所有句子
    print("\n========== 分类测试结果 ==========\n")
    print("{:<5} {:<15} {:<8} {:<8} {:<10}".format("ID", "类别", "语块数", "平均长度", "最大长度"))
    print("-" * 60)
    
    for i, sentence in enumerate(all_test_sentences):
        # 获取类别
        category = category_names[category_index]
        
        # 获取分块结果
        chunks, eval_results = test_sentence(sentence, verbose=False)
        
        # 打印结果
        print("{:<5} {:<15} {:<8} {:<8.2f} {:<10}".format(
            i+1, 
            category, 
            eval_results["chunks_count"], 
            eval_results["avg_chunk_length"],
            eval_results["max_chunk_length"]
        ))
        
        # 存储结果
        all_results.append({
            "id": i+1,
            "category": category,
            "sentence": sentence,
            "chunks": chunks,
            "metrics": eval_results
        })
        
        # 更新类别计数
        sentence_in_category += 1
        if sentence_in_category >= len(all_categories[category_index]):
            category_index += 1
            sentence_in_category = 0
    
    # 详细输出每个类别的一个例子
    print("\n\n========== 详细分块示例 ==========\n")
    
    category_examples = {}
    for result in all_results:
        category = result["category"]
        if category not in category_examples:
            category_examples[category] = result
    
    for category, example in category_examples.items():
        print(f"\n===== {category} 示例 =====")
        print(f"原句: {example['sentence']}")
        print(f"分块: {' | '.join(example['chunks'])}")
        print(f"语块数: {example['metrics']['chunks_count']}")
        print(f"平均词数: {example['metrics']['avg_chunk_length']:.2f}")
        print(f"语块词数: {[len(chunk.split()) for chunk in example['chunks']]}")
    
    # 总体分析
    print("\n\n========== 总体分析 ==========\n")
    
    # 计算总体指标
    total_sentences = len(all_results)
    total_chunks = sum(r["metrics"]["chunks_count"] for r in all_results)
    avg_chunks_per_sentence = total_chunks / total_sentences
    
    all_chunk_lengths = []
    for r in all_results:
        all_chunk_lengths.extend([len(chunk.split()) for chunk in r["chunks"]])
    
    avg_chunk_length = sum(all_chunk_lengths) / len(all_chunk_lengths)
    max_chunk_length = max(all_chunk_lengths)
    
    print(f"测试句子总数: {total_sentences}")
    print(f"总语块数: {total_chunks}")
    print(f"平均每句分块数: {avg_chunks_per_sentence:.2f}")
    print(f"平均语块长度: {avg_chunk_length:.2f}")
    print(f"最大语块长度: {max_chunk_length}")
    
    # 语块长度分布
    length_distribution = {}
    for length in all_chunk_lengths:
        if length not in length_distribution:
            length_distribution[length] = 0
        length_distribution[length] += 1
    
    print("\n语块长度分布:")
    for length in sorted(length_distribution.keys()):
        percentage = (length_distribution[length] / len(all_chunk_lengths)) * 100
        print(f"{length}词: {length_distribution[length]}个 ({percentage:.1f}%)")
    
    # 按类别分析
    print("\n各类别平均分块数和平均语块长度:")
    category_stats = {}
    for r in all_results:
        category = r["category"]
        if category not in category_stats:
            category_stats[category] = {"chunks": [], "lengths": []}
        
        category_stats[category]["chunks"].append(r["metrics"]["chunks_count"])
        category_stats[category]["lengths"].extend([len(chunk.split()) for chunk in r["chunks"]])
    
    for category, stats in category_stats.items():
        avg_chunks = sum(stats["chunks"]) / len(stats["chunks"])
        avg_length = sum(stats["lengths"]) / len(stats["lengths"])
        print(f"{category}: 平均{avg_chunks:.1f}个语块，平均长度{avg_length:.1f}词")
    
    # 问题检测
    print("\n可能的问题检测:")
    long_chunks = [r for r in all_results if max(len(chunk.split()) for chunk in r["chunks"]) > 6]
    if long_chunks:
        print(f"发现{len(long_chunks)}个句子含有超过6词的语块:")
        for r in long_chunks:
            longest = max(len(chunk.split()) for chunk in r["chunks"])
            print(f"- ID {r['id']} ({r['category']}): 最长语块 {longest} 词")
    else:
        print("没有发现超过6词的语块，分块长度控制良好！")
    
    short_chunks = [r for r in all_results if min(len(chunk.split()) for chunk in r["chunks"]) == 1]
    if short_chunks:
        print(f"\n发现{len(short_chunks)}个句子含有单词语块:")
        for r in short_chunks[:5]:  # 只显示前5个
            print(f"- ID {r['id']} ({r['category']}): 包含单词语块")
        if len(short_chunks) > 5:
            print(f"  ...以及其他{len(short_chunks)-5}个句子")
    else:
        print("\n没有发现单词语块，最小语块长度控制良好！")
    
    print("\n终极测试完成！")
    return all_results

# 在主程序中添加调用
if __name__ == "__main__":
    # 原有的简单句子
    simple_sentence = "I would like to invite you on a little thought experiment."
    
    # 复杂的长句子
    complex_sentence = "The researchers who conducted the study found that participants who exercised regularly showed significant improvements in cognitive function, especially in areas related to memory and attention, which could have implications for treating certain neurological disorders."
    
    # 包含多个从句的句子
    clause_sentence = "When he arrived at the station, which was crowded with tourists, he realized that he had forgotten his ticket at home, so he had to buy a new one."
    
    # 包含标点和引号的句子
    punctuation_sentence = "\"I don't think,\" she said, \"that we should wait until tomorrow, because the weather forecast isn't looking good.\""
    
    # 口语化的句子
    casual_sentence = "Hey, you know what? I was thinking, maybe we could go to that new restaurant downtown - the one with the amazing pasta - this weekend, if you're free."
    
    # 测试所有例句
    test_sentences = [
        simple_sentence, 
        complex_sentence, 
        clause_sentence, 
        punctuation_sentence, 
        casual_sentence
    ]
    
    # 打印一个简洁的表格式结果
    print("\n\n========== 所有测试句子分块结果 ==========\n")
    print("{:<5} {:<20} {:<10} {:<10}".format("编号", "句子", "语块数", "平均语块长度"))
    print("-" * 60)
    
    for i, sentence in enumerate(test_sentences):
        chunks, eval_results = test_sentence(sentence, verbose=False)
        # 截短句子以适应显示
        short_sentence = sentence[:20] + "..." if len(sentence) > 20 else sentence
        print("{:<5} {:<20} {:<10} {:<10.2f}".format(
            i+1, 
            short_sentence, 
            eval_results["chunks_count"], 
            eval_results["avg_chunk_length"]
        ))
    
    # 详细展示每个句子的分块
    for i, sentence in enumerate(test_sentences):
        print(f"\n\n========== 句子 {i+1} 详细分块 ==========")
        chunks, _ = test_sentence(sentence, verbose=False)
        print(f"原句: {sentence}")
        print(f"分块: {' | '.join(chunks)}")
    
    # 对比旧方法和新方法
    print("\n\n========== 新旧方法对比 ==========")
    for i, sentence in enumerate(test_sentences):
        print(f"\n----- 句子 {i+1} 对比 -----")
        old_chunks, new_chunks = compare_chunking_methods(sentence)
    
    # 添加复杂句型测试
    print("\n\n==================================================")
    print("============= 开始复杂句型测试 ===================")
    print("==================================================\n")
    run_comprehensive_test()
    
    # 添加终极测试调用
    print("\n\n==================================================")
    print("============= 开始终极测试 =======================")
    print("==================================================\n")
    final_results = run_final_comprehensive_test()