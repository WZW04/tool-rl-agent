"""
03_data_preparation.py
======================
功能：将 glaiveai/glaive-function-calling-v2 数据集转换为 Qwen 工具调用格式，
      做质量检查，划分 train/val 集。

面试话术：
"我从11万条数据中筛选出高质量的工具调用样本，转换为模型需要的标准格式，
 并做了严格的质量过滤——包括格式完整性、多轮对话一致性、工具定义有效性检查。
 最终保留了约4000+条高质量数据用于SFT训练。"

为什么用这个数据集？
- glaive-function-calling-v2 是目前开源社区最常用的 function calling 训练集之一
- 包含11万+条数据，覆盖多种工具调用场景
- 但原始格式和Qwen的格式不一样，需要手动转换
- 而且原始数据有不少质量问题（格式不完整、解析失败），
  所以"数据清洗"本身就是面试中值得讲的亮点
"""

import os
import json
import re
import random
from collections import Counter

# ============================================================
# 0. 配置 HuggingFace 镜像
# ============================================================
# 为什么要设镜像？
# HuggingFace 的服务器在国外，国内直连速度很慢甚至连不上。
# hf-mirror.com 是国内的镜像站，功能完全一样但速度快很多。
# 必须在 import datasets 之前设置，否则不生效。
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset

# ============================================================
# 1. 加载原始数据集
# ============================================================
# 为什么只取前5000条？
# - 完整数据集有11万+条，全部处理太慢且没必要
# - 对于SFT来说，数据质量 >> 数据数量。
#   DeepSeek的论文证明：几千条高质量数据就能让模型学会工具调用格式
# - 5000条经过过滤后预计保留4000+条，对我们的3B小模型足够了
# - 面试要点：能解释"为什么不是越多越好"，说明你理解 data-centric AI 思想

print("=" * 60)
print("第一步：加载原始数据集")
print("=" * 60)

dataset = load_dataset(
    "glaiveai/glaive-function-calling-v2",
    split="train[:5000]"  # 只取前5000条
)
print(f"✅ 加载完成，共 {len(dataset)} 条原始数据")
print(f"数据字段: {dataset.column_names}")
print(f"\n--- 看一条原始数据的样子 ---")
print(f"system字段前200字符: {dataset[0]['system'][:200]}...")
print(f"chat字段前300字符: {dataset[0]['chat'][:300]}...")
print()


# ============================================================
# 2. 核心解析函数
# ============================================================
# 为什么需要解析？
# 原始数据的格式是这样的（纯文本拼接）：
#   system字段: "SYSTEM: You are a helpful assistant with access to functions..."
#   chat字段: "USER: 什么什么 \nASSISTANT: 什么什么 <|endoftext|>"
#
# 但Qwen模型需要的是标准的messages列表格式：
#   [{"role":"system","content":"..."},
#    {"role":"user","content":"..."},
#    {"role":"assistant","content":"...", "tool_calls":[...]},
#    {"role":"tool","content":"..."}]
#
# 所以我们需要把纯文本"解析"成结构化数据。
# 面试要点：这个转换过程体现了你对"不同模型的对话格式差异"的理解。

def parse_tools_from_system(system_text: str) -> list:
    """
    从system字段中提取工具定义。
    
    原始格式类似：
    SYSTEM: You are a helpful assistant with access to the following functions.
    Use them if required -
    {
        "name": "get_weather",
        "description": "...",
        "parameters": {...}
    }
    
    为什么要单独提取工具定义？
    - Qwen的格式要求工具定义以特定方式放在system prompt中
    - 我们需要验证工具定义是否是合法JSON
    - 后面做reward function时，需要知道有哪些工具可用
    
    Returns:
        list: 工具定义列表，每个元素是一个dict
    """
    tools = []
    # 用正则找到所有的JSON块（花括号包裹的内容）
    # 为什么用这种方式而不是直接json.loads？
    # 因为system字段里混合了自然语言和JSON，不能整体解析
    json_pattern = re.finditer(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', system_text)
    
    for match in json_pattern:
        try:
            obj = json.loads(match.group())
            # 验证这确实是一个工具定义（必须有name和parameters字段）
            if "name" in obj and "parameters" in obj:
                tools.append(obj)
        except json.JSONDecodeError:
            # 解析失败的跳过——这是数据清洗的一部分
            continue
    
    return tools


def parse_chat_turns(chat_text: str) -> list:
    """
    把chat字段的纯文本解析成对话轮次列表。
    
    原始格式：
    "USER: 帮我查天气 \nASSISTANT: <functioncall> {"name":"get_weather"...} \n
     FUNCTION RESPONSE: {"temperature": 25} \nASSISTANT: 今天25度 <|endoftext|>"
    
    需要转换成：
    [
        {"role": "user", "content": "帮我查天气"},
        {"role": "assistant", "tool_calls": [...]},
        {"role": "tool", "content": "..."},
        {"role": "assistant", "content": "今天25度"}
    ]
    
    为什么要处理这么多case？
    - 原始数据的assistant回复有两种情况：
      1. 普通文本回复（不需要调用工具）
      2. <functioncall> 开头（需要调用工具）
    - 还有 FUNCTION RESPONSE（工具返回结果）要转成 "role": "tool"
    - 这种区分在面试中是亮点："我理解工具调用的完整流程"
    """
    turns = []
    
    # 用 "USER:" / "ASSISTANT:" / "FUNCTION RESPONSE:" 来分割对话
    # 为什么不用简单的 split('\n')？
    # 因为一个角色的内容可能跨多行，按角色标签分割更可靠
    pattern = r'(USER:|ASSISTANT:|FUNCTION RESPONSE:)'
    parts = re.split(pattern, chat_text)
    
    # parts 的结构是 ['', 'USER:', '内容', 'ASSISTANT:', '内容', ...]
    # 所以我们两两配对（标签 + 内容）
    i = 1  # 跳过第一个空字符串
    while i < len(parts) - 1:
        role_tag = parts[i].strip()
        content = parts[i + 1].strip()
        
        # 去掉结尾的 <|endoftext|> 标记
        content = content.replace("<|endoftext|>", "").strip()
        
        if role_tag == "USER:":
            turns.append({"role": "user", "content": content})
        
        elif role_tag == "ASSISTANT:":
            # 判断是普通回复还是工具调用
            # 已知的工具调用格式：
            #   1. "<functioncall> {...}"  — 最常见（3730条）
            #   2. "一些文字\nAI to=函数名: {...}" — 极少数变体（约7条）
            if "<functioncall>" in content:
                # 格式1：标准 functioncall 标签
                tool_call = parse_function_call(content)
                if tool_call:
                    turns.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [tool_call]
                    })
                else:
                    turns.append({"role": "assistant", "content": content})
            
            elif re.search(r'AI to\s*=\s*\w+', content):
                # 格式2：AI to=函数名 格式
                # 示例："Sure, let me check.\nAI to=get_weather {"city":"NYC"}"
                # 用正则提取函数名和参数
                ai_match = re.search(
                    r'AI to\s*=\s*(\w+)\s*[:{]?\s*(\{.*\})?',
                    content, re.DOTALL
                )
                if ai_match:
                    func_name = ai_match.group(1).strip()
                    args_str = ai_match.group(2) or "{}"
                    try:
                        args = json.loads(args_str)
                    except json.JSONDecodeError:
                        args = {}
                    turns.append({
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"name": func_name, "arguments": args}]
                    })
                else:
                    turns.append({"role": "assistant", "content": content})
            
            else:
                turns.append({"role": "assistant", "content": content})
        
        elif role_tag == "FUNCTION RESPONSE:":
            turns.append({"role": "tool", "content": content})
        
        i += 2
    
    return turns


def parse_function_call(text: str) -> dict:
    """
    从 assistant 的回复中解析工具调用信息。
    
    输入格式（已知的3种变体）:
      1. <functioncall> {"name": "get_weather", "arguments": '{"city": "北京"}'}
         → 最常见，占3730条。注意 arguments 的值用单引号包裹！
      2. <functioncall> {"name": "xxx", "arguments": {"city": "北京"}}
         → arguments 直接是dict，少量存在
      3. AI to=get_weather {"city": "北京"}
         → 极少数变体（约7条），格式完全不同
    
    为什么之前解析失败了？
    - 变体1中 arguments 的值用单引号包字符串：'{"country": "US"}'
    - 这在Python中合法，但不是合法JSON（JSON标准只允许双引号）
    - json.loads() 遇到单引号直接报错，导致3730条数据全部漏掉
    
    修复方案：
    - 在json.loads之前，用正则把 arguments 值的外层单引号替换成双引号
    - 同时对内部已有的双引号做转义处理
    
    面试要点：
    "在做数据清洗时，我发现原始数据中有74%的工具调用样本因为JSON格式问题
     被错误过滤掉了。通过诊断脚本定位到是单引号问题，修复后数据量大幅提升。
     这说明数据管道中任何一个小bug都可能导致严重的数据损失。"
    """
    try:
        # 去掉 <functioncall> 标签
        json_str = text.replace("<functioncall>", "").strip()
        
        # ============================================================
        # 关键修复：处理 arguments 值被单引号包裹的情况
        # ============================================================
        # 原始数据长这样：
        #   {"name": "xxx", "arguments": '{"key": "value"}'}
        # 
        # 我们需要把它变成：
        #   {"name": "xxx", "arguments": "{\"key\": \"value\"}"}
        #
        # 策略：用正则找到 "arguments": '...' 的模式，
        #       把单引号换成双引号，内部双引号加转义
        #
        # 为什么不直接全局替换单引号？
        # 因为value里可能有合法的英文撇号（如 it's），全局替换会破坏内容
        
        def fix_single_quoted_arguments(s: str) -> str:
            """
            专门处理 "arguments": '...' 中的单引号问题。
            只替换 arguments 值的外层单引号，不动其他地方。
            """
            pattern = r'"arguments"\s*:\s*\'(.*?)\'\s*}'
            
            def replacer(match):
                inner = match.group(1)
                # 内部的双引号需要转义（因为外层要变成双引号包裹）
                inner_escaped = inner.replace('"', '\\"')
                return f'"arguments": "{inner_escaped}"}}'
            
            return re.sub(pattern, replacer, s, flags=re.DOTALL)
        
        json_str = fix_single_quoted_arguments(json_str)
        
        # 找到最外层的花括号对（JSON对象的边界）
        # 为什么不直接json.loads整个字符串？
        # 因为花括号后面可能有多余的文字
        brace_count = 0
        json_end = -1
        for idx, char in enumerate(json_str):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_end = idx
                    break
        
        if json_end == -1:
            return None
        
        json_str = json_str[:json_end + 1]
        call_data = json.loads(json_str)
        
        # 验证必须有 name 字段
        if "name" not in call_data:
            return None
        
        # 标准化 arguments 字段
        # 经过上面的修复，arguments 可能是：
        #   1. 已经是dict（直接用）
        #   2. 是字符串（需要再json.loads一次解析成dict）
        #   3. 不存在（设为空dict）
        if "arguments" in call_data:
            if isinstance(call_data["arguments"], str):
                try:
                    call_data["arguments"] = json.loads(call_data["arguments"])
                except json.JSONDecodeError:
                    call_data["arguments"] = {}
            elif not isinstance(call_data["arguments"], dict):
                call_data["arguments"] = {}
        else:
            call_data["arguments"] = {}
        
        return call_data
    
    except (json.JSONDecodeError, IndexError, TypeError):
        return None


def parse_single_sample(sample: dict) -> dict:
    """
    将一条原始数据完整转换为标准格式。
    
    这是整个数据管线的核心函数。
    
    为什么返回None而不是抛异常？
    - 数据清洗的原则：遇到脏数据就跳过，不要让一条坏数据影响整体
    - 后面会统计跳过了多少条，这个"过滤率"也是面试中可以讲的数据
    
    Returns:
        dict: {"messages": [...], "tools": [...]} 或 None（解析失败）
    """
    try:
        system_text = sample.get("system", "")
        chat_text = sample.get("chat", "")
        
        # 1. 解析工具定义
        tools = parse_tools_from_system(system_text)
        
        # 2. 解析对话轮次
        turns = parse_chat_turns(chat_text)
        
        # 3. 基础验证：必须有至少一轮 user + assistant 的对话
        if len(turns) < 2:
            return None
        
        # 4. 构建system message
        # 为什么要重新构建而不是直接用原文？
        # 因为我们要用Qwen风格的system prompt，包含工具定义的标准格式
        if tools:
            tools_desc = json.dumps(tools, ensure_ascii=False, indent=2)
            system_content = (
                "You are a helpful assistant with access to the following tools. "
                "Use them when needed to help the user.\n\n"
                f"Available tools:\n{tools_desc}"
            )
        else:
            system_content = "You are a helpful assistant."
        
        # 5. 组装完整的messages列表
        messages = [{"role": "system", "content": system_content}]
        messages.extend(turns)
        
        return {
            "messages": messages,
            "tools": tools,
            "has_tool_call": any(
                "tool_calls" in turn for turn in turns
            )  # 标记这条数据是否包含工具调用——后面分析用
        }
    
    except Exception as e:
        return None


# ============================================================
# 3. 批量转换
# ============================================================
# 为什么要记录统计信息？
# - "我处理了5000条数据，成功率是XX%，过滤掉了XX条"
#   这种数据在面试中非常加分，说明你做事有量化思维
# - 统计各种失败原因也能帮你发现数据集的问题

print("=" * 60)
print("第二步：批量转换数据格式")
print("=" * 60)

converted = []      # 成功转换的数据
failed_count = 0    # 转换失败的计数

for i, sample in enumerate(dataset):
    result = parse_single_sample(sample)
    if result is not None:
        converted.append(result)
    else:
        failed_count += 1
    
    # 每1000条打印一次进度
    if (i + 1) % 1000 == 0:
        print(f"  已处理 {i+1}/{len(dataset)} 条，"
              f"成功 {len(converted)} 条，失败 {failed_count} 条")

print(f"\n✅ 批量转换完成")
print(f"  总数: {len(dataset)}")
print(f"  成功: {len(converted)} ({len(converted)/len(dataset)*100:.1f}%)")
print(f"  失败: {failed_count} ({failed_count/len(dataset)*100:.1f}%)")


# ============================================================
# 4. 数据质量检查（Quality Filtering）
# ============================================================
# 为什么要做质量过滤？
# 面试核心话术：
# "SFT的训练效果高度依赖数据质量。如果数据里有格式错误的样本，
#  模型反而会'学坏'——输出乱七八糟的tool_call格式。
#  所以我设计了多维度的质量过滤规则。"
#
# 这一步是"Data-Centric AI"思想的体现，
# 直接对标JD第1条提到的"高质量数据清洗"。

print("\n" + "=" * 60)
print("第三步：数据质量检查")
print("=" * 60)

quality_passed = []
quality_stats = Counter()  # 记录每种过滤原因的计数

for item in converted:
    messages = item["messages"]
    tools = item["tools"]
    
    # 检查1：对话不能太短（至少 system + user + assistant = 3条）
    if len(messages) < 3:
        quality_stats["too_short"] += 1
        continue
    
    # 检查2：对话不能太长（超过20轮说明是异常数据，训练时也容易超长度）
    # 为什么设20轮？Qwen2.5-3B的上下文窗口虽然是32K，
    # 但太长的数据会导致：1)训练时pad太多浪费显存 2)可能是脏数据
    if len(messages) > 20:
        quality_stats["too_long"] += 1
        continue
    
    # 检查3：如果有tool_call，必须有对应的tool回复
    # 为什么？如果assistant调了工具但没有tool response，
    # 模型会学到"调了工具就结束"的错误模式
    has_tool_call = False
    has_tool_response = False
    for msg in messages:
        if msg.get("tool_calls"):
            has_tool_call = True
        if msg["role"] == "tool":
            has_tool_response = True
    
    if has_tool_call and not has_tool_response:
        quality_stats["missing_tool_response"] += 1
        continue
    
    if not has_tool_call and has_tool_response:
        quality_stats["orphan_tool_response"] += 1
        continue
    
    # 检查4：如果有tool_call，工具名必须在tools列表中
    # 为什么？防止模型学到"编造不存在的工具名"的幻觉行为
    if has_tool_call and tools:
        tool_names = {t["name"] for t in tools}
        all_calls_valid = True
        for msg in messages:
            if msg.get("tool_calls"):
                for call in msg["tool_calls"]:
                    if call.get("name") not in tool_names:
                        all_calls_valid = False
                        break
        if not all_calls_valid:
            quality_stats["invalid_tool_name"] += 1
            continue
    
    # 检查5：最后一条消息必须是assistant（对话要有完整结尾）
    if messages[-1]["role"] != "assistant":
        quality_stats["incomplete_ending"] += 1
        continue
    
    # 检查6：assistant的最终回复不能为空
    # （工具调用的assistant消息content为空是正常的，但最后的总结回复不能空）
    last_assistant = messages[-1]
    if not last_assistant.get("content", "").strip():
        quality_stats["empty_final_reply"] += 1
        continue
    
    # 全部检查通过
    quality_passed.append(item)

print(f"✅ 质量检查完成")
print(f"  过滤前: {len(converted)} 条")
print(f"  过滤后: {len(quality_passed)} 条")
print(f"  过滤率: {(1 - len(quality_passed)/len(converted))*100:.1f}%")
print(f"\n  各过滤原因统计:")
for reason, count in quality_stats.most_common():
    print(f"    {reason}: {count} 条")


# ============================================================
# 5. 数据分析（了解你的数据长什么样）
# ============================================================
# 为什么要做数据分析？
# - 面试时被问"你的数据分布是什么样的"，你要能答上来
# - 帮你判断是否需要调整数据配比（比如工具调用 vs 纯对话的比例）

print("\n" + "=" * 60)
print("第四步：数据分析")
print("=" * 60)

# 统计有多少条包含工具调用
with_tool = sum(1 for item in quality_passed if item["has_tool_call"])
without_tool = len(quality_passed) - with_tool
print(f"  包含工具调用: {with_tool} 条 ({with_tool/len(quality_passed)*100:.1f}%)")
print(f"  纯对话(无工具): {without_tool} 条 ({without_tool/len(quality_passed)*100:.1f}%)")

# 统计对话长度分布
msg_lengths = [len(item["messages"]) for item in quality_passed]
print(f"\n  对话长度统计:")
print(f"    平均: {sum(msg_lengths)/len(msg_lengths):.1f} 条消息")
print(f"    最短: {min(msg_lengths)} 条消息")
print(f"    最长: {max(msg_lengths)} 条消息")

# 统计工具种类
all_tool_names = []
for item in quality_passed:
    for tool in item["tools"]:
        all_tool_names.append(tool["name"])
unique_tools = set(all_tool_names)
print(f"\n  工具种类: {len(unique_tools)} 种")
print(f"  最常见的10种工具:")
for name, count in Counter(all_tool_names).most_common(10):
    print(f"    {name}: {count} 次")


# ============================================================
# 6. 划分 train / validation 集并保存
# ============================================================
# 为什么要划分验证集？
# - 训练时需要用验证集来监控模型是否过拟合（loss是否在验证集上也在下降）
# - 如果只看训练loss下降，但验证loss反而上升，说明模型在"背答案"而不是"学规律"
# - 验证集大小500条左右就够了——太多浪费训练数据，太少统计上不稳定
# - 面试要点：能解释train/val/test的区别和作用

print("\n" + "=" * 60)
print("第五步：划分训练集和验证集")
print("=" * 60)

# 设定随机种子——为什么？
# 保证每次运行划分结果一样，实验可复现。
# "可复现性"是ML工程的基本素养，面试中提到会加分。
random.seed(42)
random.shuffle(quality_passed)

# 划分比例：验证集固定500条（或10%，取较小值）
val_size = min(500, len(quality_passed) // 10)
train_data = quality_passed[val_size:]
val_data = quality_passed[:val_size]

print(f"  训练集: {len(train_data)} 条")
print(f"  验证集: {len(val_data)} 条")

# 保存函数
def save_jsonl(data: list, filepath: str):
    """
    保存为JSONL格式（每行一个JSON对象）。
    
    为什么用JSONL而不是一个大JSON文件？
    - JSONL可以逐行读取，不需要一次性把整个文件加载到内存
    - 这对大数据集很重要（虽然我们的数据量不大，但养成好习惯）
    - HuggingFace的datasets库原生支持JSONL格式
    - TRL的SFTTrainer也能直接读JSONL
    """
    # 保存时只保存messages和tools字段，去掉辅助字段
    with open(filepath, "w", encoding="utf-8") as f:
        for item in data:
            save_item = {
                "messages": item["messages"],
                "tools": item["tools"]
            }
            f.write(json.dumps(save_item, ensure_ascii=False) + "\n")
    print(f"  ✅ 已保存: {filepath} ({len(data)} 条)")


# 保存文件
save_jsonl(train_data, "data_train.jsonl")
save_jsonl(val_data, "data_val.jsonl")

# 同时保存一份完整的（用于备份和其他分析）
save_jsonl(quality_passed, "data_converted.jsonl")


# ============================================================
# 7. 最终验证：打印几条样本，人工确认格式正确
# ============================================================
# 为什么要人工检查？
# 自动化检查只能验证格式，不能验证语义是否合理。
# 比如一条数据格式完全正确，但工具调用参数是乱码——自动化检不出来。
# 所以最后一步一定要肉眼看几条。

print("\n" + "=" * 60)
print("第六步：样本抽检（人工确认）")
print("=" * 60)

# 各抽一条有工具调用和无工具调用的样本
for sample_type in ["有工具调用", "无工具调用"]:
    target = sample_type == "有工具调用"
    for item in train_data:
        if item["has_tool_call"] == target:
            print(f"\n--- {sample_type}样本 ---")
            for msg in item["messages"]:
                role = msg["role"]
                if msg.get("tool_calls"):
                    print(f"  [{role}] 调用工具: {json.dumps(msg['tool_calls'], ensure_ascii=False)[:200]}")
                else:
                    content = msg.get("content", "")[:150]
                    print(f"  [{role}] {content}")
            break

print("\n" + "=" * 60)
print("🎉 数据准备全部完成！")
print("=" * 60)
print(f"""
📁 生成的文件：
  - data_train.jsonl   ({len(train_data)} 条训练数据)
  - data_val.jsonl     ({len(val_data)} 条验证数据)  
  - data_converted.jsonl ({len(quality_passed)} 条完整数据)

📊 数据概况：
  - 原始数据: {len(dataset)} 条
  - 解析成功: {len(converted)} 条 (成功率 {len(converted)/len(dataset)*100:.1f}%)
  - 质量过滤后: {len(quality_passed)} 条 (过滤掉 {len(converted)-len(quality_passed)} 条)
  - 包含工具调用: {with_tool} 条 / 纯对话: {without_tool} 条

🔜 下一步：运行 04_sft_training.py 开始SFT微调训练
""")