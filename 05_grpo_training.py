"""
05_grpo_training.py — 从零实现 GRPO 强化学习训练
=================================================

【目标】
用 GRPO（Group Relative Policy Optimization）对 SFT 微调后的 Qwen2.5-3B 做强化学习，
让模型学会：
  1. 正确的工具调用格式（JSON 可解析）
  2. 选对工具 + 参数（不编造不存在的工具）
  3. 该调用时调用，不该调用时不调用
  4. 减少幻觉（编造工具名）

【GRPO 原理速览（面试必背）】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
传统 RL（如 PPO）需要一个 value model（critic）来估算 baseline，
GRPO 的创新是：不需要 critic！而是利用 "组内相对排名" 作为 baseline。

核心步骤：
  1. 对同一个 prompt，生成 G 个不同的回复（一个 group）
  2. 用 reward function 给每个回复打分
  3. 计算组内均值和标准差 → baseline
  4. advantage = (score - mean) / std → 好的回复 advantage > 0，差的 < 0
  5. 用 advantage 加权的 policy gradient 更新模型
  6. 加 KL penalty 防止模型偏离 SFT 太远

为什么适合工具调用？
  - 工具调用有明确的对错标准（格式对/错、工具名对/错）
  - reward function 容易设计（不像开放式对话需要人类偏好）
  - 这正是面试中的亮点话术！
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

【显存预算分析（面试亮点：展示你对资源限制的理解）】
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总显存: 16GB
- 基础模型(4bit量化): ~2GB
- LoRA参数(可训练): ~105MB
- 参考模型(ref_model): 与训练模型共享基础权重, LoRA额外 ~105MB
- 生成G个回复的KV-cache: 动态分配
- 优化器状态(Adam): LoRA参数的2倍 ~210MB
- 梯度: ~105MB
- 预计总占用: ~6-8GB（留有余量给生成）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import os
import json
import random
import re
import copy
import math
import time
from typing import List, Dict, Tuple, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel, get_peft_model, LoraConfig

# ─── W&B 日志（面试亮点：展示你用专业工具追踪实验）─────────
import wandb

# =====================================================
# 第 0 部分：全局配置
# =====================================================
# 把所有超参数集中在一起，方便调试和面试时解释

CONFIG = {
    # --- 模型路径 ---
    "base_model": "Qwen/Qwen2.5-3B-Instruct",   # 基础模型（HF会从缓存加载）
    "sft_adapter": "./sft_model",                  # 第四周训练的LoRA权重
    "output_dir": "./grpo_model",                  # GRPO训练后保存路径

    # --- HF 镜像 ---
    "hf_endpoint": "https://hf-mirror.com",

    # --- GRPO 核心超参数 ---
    "group_size": 4,          # G: 每个prompt生成几个回复
                               # 论文用8-64，受限于16GB和速度用4
    "num_epochs": 2,           # 训练几轮
    "lr": 5e-6,               # 学习率（RL阶段要比SFT小很多！）
    "kl_coeff": 0.05,         # KL散度惩罚系数 β
    "max_grad_norm": 1.0,     # 梯度裁剪
    "clip_eps": 0.2,          # PPO-clip 范围

    # --- 生成参数 ---
    "max_new_tokens": 150,     # 工具调用JSON通常<100token，150够了
    "temperature": 1.0,        # 高温度增加多样性，让不同回复拉开差距
    "top_p": 0.95,

    # --- 数据 ---
    "train_data": "./data_train.jsonl",
    "max_prompt_len": 512,     # prompt最大token长度
    "num_train_samples": 150,  # 150条足够RL学到策略

    # --- 训练细节 ---
    "logging_steps": 5,        # 每N步打印一次日志
    "save_steps": 100,         # 每N步保存一次checkpoint
    "seed": 42,

    # --- W&B ---
    "wandb_project": "tool-rl-grpo",
    "wandb_run_name": "grpo-qwen3b-v1",
}

# =====================================================
# 第 1 部分：Reward Function（奖励函数）
# =====================================================
"""
【面试核心话术】
"我设计了一个多维度的奖励函数，分别评估格式正确性、工具选择准确性、
幻觉检测和回复质量，每个维度有独立的分数范围，最终加权求和。"

奖励函数设计原则：
  1. 可分解（decomposable）：每个维度独立打分，方便调试
  2. 有明确的数值范围：总分 -0.3 到 1.0
  3. 惩罚比奖励重要：幻觉惩罚是负分，比正向奖励更大
  4. 格式是基础：格式都不对，其他维度就没意义
"""


def compute_reward(
    response_text: str,
    available_tools: List[str],
    expected_tool: Optional[str],
    is_tool_call_expected: bool,
) -> Dict[str, float]:
    """
    计算单个回复的多维度奖励分数。

    参数:
        response_text:       模型生成的回复文本
        available_tools:     当前prompt中可用的工具名列表 (如 ["get_weather", "search"])
        expected_tool:       期望调用的工具名 (如果是工具调用场景)
        is_tool_call_expected: 这个prompt是否应该调用工具

    返回:
        dict: 各维度分数 + 总分
    """
    scores = {
        "format_score": 0.0,       # 格式分 (0 ~ 0.2)
        "tool_choice_score": 0.0,  # 工具选择分 (0 ~ 0.3)
        "hallucination_penalty": 0.0,  # 幻觉惩罚 (-0.3 ~ 0)
        "quality_score": 0.0,      # 回复质量分 (0 ~ 0.3)
        "total": 0.0,
    }

    # --- 步骤1: 检测回复中是否包含工具调用 ---
    # Qwen的工具调用格式是在回复中包含 tool_call 的JSON
    # 我们检测两种常见格式:
    #   格式A (Qwen原生): <tool_call>\n{"name": "xxx", "arguments": {...}}\n</tool_call>
    #   格式B (function_call): {"function_call": {"name": "xxx", "arguments": {...}}}

    has_tool_call = False
    parsed_tool_name = None
    parsed_arguments = None
    format_valid = False

    # 尝试匹配 <tool_call> 标签格式
    tool_call_match = re.search(
        r'<tool_call>\s*(\{.*?\})\s*</tool_call>',
        response_text,
        re.DOTALL  # 让 . 也匹配换行符
    )

    if tool_call_match:
        try:
            parsed = json.loads(tool_call_match.group(1))
            if "name" in parsed:
                has_tool_call = True
                format_valid = True
                parsed_tool_name = parsed["name"]
                parsed_arguments = parsed.get("arguments", {})
        except json.JSONDecodeError:
            # JSON格式有误，给部分格式分（至少有<tool_call>标签）
            has_tool_call = True
            format_valid = False

    # 如果没匹配到标签格式，尝试匹配裸JSON格式
    if not has_tool_call:
        # 尝试找到 function_call 或 name+arguments 的JSON
        json_match = re.search(r'\{[^{}]*"name"\s*:\s*"[^"]*"[^{}]*\}', response_text)
        if json_match:
            try:
                parsed = json.loads(json_match.group(0))
                if "name" in parsed:
                    has_tool_call = True
                    format_valid = True
                    parsed_tool_name = parsed["name"]
                    parsed_arguments = parsed.get("arguments", {})
            except json.JSONDecodeError:
                has_tool_call = True
                format_valid = False

    # --- 步骤2: 格式分 (0 ~ 0.2) ---
    if is_tool_call_expected:
        # 应该调用工具的场景
        if has_tool_call and format_valid:
            scores["format_score"] = 0.2   # 完美：有调用且格式正确
        elif has_tool_call and not format_valid:
            scores["format_score"] = 0.05  # 尝试调用但JSON格式错误
        else:
            scores["format_score"] = 0.0   # 应该调用但没调用
    else:
        # 不应该调用工具的场景（闲聊）
        if not has_tool_call:
            scores["format_score"] = 0.2   # 正确地没有调用工具
        else:
            scores["format_score"] = 0.0   # 不该调用却调用了

    # --- 步骤3: 工具选择分 (0 ~ 0.3) ---
    if is_tool_call_expected and has_tool_call and format_valid:
        if parsed_tool_name == expected_tool:
            scores["tool_choice_score"] = 0.3   # 选对了工具
        elif parsed_tool_name in available_tools:
            scores["tool_choice_score"] = 0.1   # 选了一个存在的工具但不是最佳
        else:
            scores["tool_choice_score"] = 0.0   # 选了不存在的工具（下面会惩罚）
    elif not is_tool_call_expected and not has_tool_call:
        scores["tool_choice_score"] = 0.3       # 正确地不调用

    # --- 步骤4: 幻觉惩罚 (-0.3 ~ 0) ---
    # 这是解决SFT阶段"编造不存在工具"问题的关键！
    if has_tool_call and parsed_tool_name and parsed_tool_name not in available_tools:
        scores["hallucination_penalty"] = -0.3  # 严厉惩罚编造工具
    elif not is_tool_call_expected and has_tool_call:
        scores["hallucination_penalty"] = -0.15 # 不该调用却调用了，中等惩罚

    # --- 步骤5: 回复质量分 (0 ~ 0.3) ---
    # 简单的启发式规则（后续可以用LLM-Judge替代）
    if is_tool_call_expected and has_tool_call and format_valid:
        quality = 0.05  # 基础分
        # 参数完整性检查
        if parsed_arguments and len(parsed_arguments) > 0:
            quality += 0.08  # 有参数
        # 参数值非空检查
        if parsed_arguments and all(
            v is not None and v != "" for v in parsed_arguments.values()
        ):
            quality += 0.08  # 参数值都非空
        # 参数数量合理（1-5个参数）
        if parsed_arguments and 1 <= len(parsed_arguments) <= 5:
            quality += 0.05
        # 回复中是否还有额外的自然语言说明（更好的用户体验）
        non_json_text = re.sub(r'<tool_call>.*?</tool_call>', '', response_text, flags=re.DOTALL).strip()
        if len(non_json_text) > 5:
            quality += 0.04  # 有额外说明文本
        scores["quality_score"] = min(quality, 0.3)
    elif not is_tool_call_expected and not has_tool_call:
        # 闲聊场景：用更细粒度的评分，让不同回复拉开差距
        # 这是关键改进！之前所有合理回复都拿0.3，导致advantage=0
        text = response_text.strip()
        text_len = len(text)
        if text_len == 0:
            scores["quality_score"] = 0.0
        else:
            quality = 0.05  # 非空基础分
            # 长度适中（不太短也不太长）给更高分
            if 20 < text_len < 500:
                quality += 0.1   # 长度合理
            elif 10 < text_len <= 20:
                quality += 0.05  # 偏短
            elif text_len >= 500:
                quality += 0.05  # 偏长（啰嗦）
            # 有实质内容（包含句号或逗号等标点，说明是完整句子）
            if '.' in text or '!' in text or '?' in text:
                quality += 0.05  # 有完整句子
            # 没有重复自己（简单检测：前50字和后50字不一样）
            if text_len > 100 and text[:50] != text[-50:]:
                quality += 0.05  # 不重复
            # 随机微扰（±0.02），打破完全相同分数的僵局
            import random as _rand
            quality += _rand.uniform(-0.02, 0.02)
            scores["quality_score"] = min(max(quality, 0.0), 0.3)

    # --- 总分 ---
    scores["total"] = (
        scores["format_score"]
        + scores["tool_choice_score"]
        + scores["hallucination_penalty"]
        + scores["quality_score"]
    )

    return scores


# =====================================================
# 第 2 部分：GRPO 训练数据集
# =====================================================
"""
【面试知识点】
RL 训练数据和 SFT 训练数据的区别：
  - SFT数据：(prompt, response) 对，监督学习
  - RL数据：只需要 prompt + reward信号，模型自己生成response

我们从 data_train.jsonl 提取 prompt，但不用 response。
模型需要自己探索出好的回复策略。
"""


class GRPODataset(Dataset):
    """
    GRPO训练数据集。
    每条数据包含:
      - prompt: 完整的对话prompt（系统消息 + 工具定义 + 用户问题）
      - available_tools: 可用工具名列表
      - expected_tool: 期望调用的工具名（用于reward计算）
      - is_tool_call_expected: 是否期望工具调用
    """

    def __init__(self, data_path: str, max_samples: int = 500):
        self.samples = []

        with open(data_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        # 随机采样（RL不需要全量数据）
        random.seed(CONFIG["seed"])
        if len(lines) > max_samples:
            lines = random.sample(lines, max_samples)

        for line in lines:
            try:
                data = json.loads(line.strip())
                sample = self._extract_prompt_info(data)
                if sample is not None:
                    self.samples.append(sample)
            except (json.JSONDecodeError, KeyError):
                continue

        print(f"[数据] 成功加载 {len(self.samples)} 条GRPO训练数据")
        # 统计工具调用 vs 闲聊的比例
        tool_count = sum(1 for s in self.samples if s["is_tool_call_expected"])
        print(f"[数据] 工具调用: {tool_count}, 闲聊: {len(self.samples) - tool_count}")

    def _extract_prompt_info(self, data: dict) -> Optional[dict]:
        """
        从SFT数据中提取prompt信息。

        data_train.jsonl 的实际格式有两种模式:

        模式A — 工具调用场景:
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant with access to..."},
                {"role": "user", "content": "What's the weather in Tokyo?"},
                {"role": "assistant", "content": ""},        ← 空内容，表示调用了工具
                {"role": "tool", "content": "{\"temp\": 20}"},  ← 工具返回结果
                {"role": "assistant", "content": "东京现在20度"}, ← 基于结果的最终回复
            ]
        }

        模式B — 纯对话/闲聊场景:
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Hi! How are you?"},
                {"role": "assistant", "content": "I'm doing great!"},
            ]
        }

        判断标准: 消息列表中是否存在 role="tool" 的消息
        我们只取 system + 第一个 user 的部分作为prompt，不要assistant的回复。
        """
        messages = data.get("messages", [])
        if len(messages) < 2:
            return None

        # 提取各角色的消息
        system_msg = None
        user_msg = None
        has_tool_role = False     # 是否存在 tool 角色的消息
        tool_content = None       # tool消息的内容（用于提取工具名）

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if role == "system" and system_msg is None:
                system_msg = content
            elif role == "user" and user_msg is None:
                user_msg = content
            elif role == "tool":
                # 找到tool消息 → 说明这是一个工具调用场景！
                has_tool_role = True
                if tool_content is None:
                    tool_content = content

        if user_msg is None:
            return None

        # --- 从system消息中提取可用工具名 ---
        available_tools = []
        if system_msg:
            # 工具定义中的函数名，格式: "name": "get_weather"
            tool_names = re.findall(r'"name"\s*:\s*"([^"]+)"', system_msg)
            available_tools = list(set(tool_names))

        # --- 判断是否期望工具调用 ---
        # 核心逻辑：如果原始对话中有 tool 角色的消息，说明这是工具调用场景
        # 另外：如果system消息中定义了工具，但assistant选择不调用（如"I can't book flights"），
        #        这也是一种合理行为，我们标记为 "不期望工具调用"
        is_tool_call_expected = has_tool_role
        expected_tool = None

        if has_tool_role and available_tools:
            # 尝试从system中的工具定义推断期望调用的工具
            # 如果只有一个工具，那就是它
            if len(available_tools) == 1:
                expected_tool = available_tools[0]
            else:
                # 多个工具时，尝试从用户问题中匹配
                # 简单启发式：取第一个可用工具作为默认值
                # （reward function 会给选对工具更高分，选错但存在的工具也给部分分）
                expected_tool = available_tools[0]

        # --- 构建prompt消息列表（只包含system和user）---
        prompt_messages = []
        if system_msg:
            prompt_messages.append({"role": "system", "content": system_msg})
        prompt_messages.append({"role": "user", "content": user_msg})

        return {
            "prompt_messages": prompt_messages,
            "available_tools": available_tools,
            "expected_tool": expected_tool,
            "is_tool_call_expected": is_tool_call_expected,
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# =====================================================
# 第 3 部分：模型加载
# =====================================================


def load_models(config: dict):
    """
    加载训练模型（policy）和参考模型（reference）。

    【面试知识点】为什么需要两个模型？
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    - policy model: 正在被训练的模型，参数会更新
    - reference model: SFT之后的模型快照，参数冻结不更新
    - KL散度 = policy 和 reference 之间的"距离"
    - KL惩罚防止 policy 偏离 reference 太远 → 防止 reward hacking
    
    什么是 reward hacking？
    模型可能找到一种"钻空子"的方式获得高reward，但实际上回复质量很差。
    比如：每次都输出同一个固定的JSON模板，格式分很高但毫无用处。
    KL惩罚就是为了防止这种情况。
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    【显存优化策略】
    - 基础模型用4bit量化（和SFT阶段一样）
    - reference model: 我们不单独加载一份模型！
      而是在每个epoch开始时保存当前LoRA权重的副本作为参考
      这样只多占 ~105MB 而不是 ~2GB
    """
    print("=" * 60)
    print("[模型] 开始加载模型...")
    print("=" * 60)

    # 设置HF镜像
    os.environ["HF_ENDPOINT"] = config["hf_endpoint"]

    # --- 4bit 量化配置（和SFT阶段一模一样）---
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,                      # 启用4bit量化
        bnb_4bit_quant_type="nf4",              # NormalFloat4，比FP4精度更高
        bnb_4bit_compute_dtype=torch.float16,   # 计算时用FP16
        bnb_4bit_use_double_quant=True,         # 双重量化：进一步节省显存
    )

    # --- 加载 tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"],
        trust_remote_code=True,
        padding_side="left",  # 生成任务用左padding（这样生成的token在右边连续）
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print(f"[模型] Tokenizer 加载完成, 词表大小: {tokenizer.vocab_size}")

    # --- 加载基础模型（4bit量化）---
    base_model = AutoModelForCausalLM.from_pretrained(
        config["base_model"],
        quantization_config=bnb_config,
        device_map="auto",          # 自动分配到GPU
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    print(f"[模型] 基础模型加载完成（4bit量化）")

    # --- 加载 SFT 阶段的 LoRA 权重 ---
    model = PeftModel.from_pretrained(
        base_model,
        config["sft_adapter"],
        is_trainable=True,  # 设置为可训练！（SFT的LoRA权重作为起点继续训练）
    )
    print(f"[模型] SFT LoRA 权重加载完成: {config['sft_adapter']}")

    # 统计可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] 可训练参数: {trainable_params:,} / {total_params:,} "
          f"({trainable_params / total_params * 100:.2f}%)")

    # --- 保存 reference LoRA 权重 ---
    # 我们不加载两份完整模型，而是：
    #   1. 保存当前LoRA权重的副本（作为reference）
    #   2. 训练时，临时切换LoRA权重来计算reference的log-probs
    # 这个技巧大幅节省显存！
    ref_lora_state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:  # 只有LoRA参数是可训练的
            ref_lora_state[name] = param.data.clone()
    print(f"[模型] Reference LoRA 权重已保存 ({len(ref_lora_state)} 个tensor)")

    # 打印显存使用情况
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        print(f"[显存] 已分配: {allocated:.2f} GB, 已预留: {reserved:.2f} GB")

    return model, tokenizer, ref_lora_state


# =====================================================
# 第 4 部分：核心工具函数
# =====================================================


def build_prompt_text(tokenizer, prompt_messages: List[dict]) -> str:
    """
    用tokenizer的chat_template把消息列表转成prompt文本。

    Qwen2.5-Instruct的chat_template会生成类似这样的格式:
    <|im_start|>system
    You are a helpful assistant...
    <|im_end|>
    <|im_start|>user
    What's the weather?
    <|im_end|>
    <|im_start|>assistant

    最后以 assistant 开头，等待模型生成。
    """
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,         # 返回字符串而不是token ids
        add_generation_prompt=True,  # 在末尾添加 <|im_start|>assistant\n
    )
    return prompt_text


@torch.no_grad()
def generate_responses(
    model, tokenizer, prompt_text: str, group_size: int, config: dict
) -> List[str]:
    """
    对同一个prompt一次性生成group_size个不同的回复（batch生成）。

    【面试知识点】为什么要生成多个回复？
    这是GRPO的核心思想：同一个问题生成多个回答，
    好的得高分，差的得低分，模型学习"向好的方向靠拢"。

    【加速技巧】把同一个prompt复制G份，一次性送进模型batch生成，
    比循环G次快约3倍（GPU并行计算的优势）。
    """
    # tokenize prompt
    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=config["max_prompt_len"],
    ).to(model.device)

    prompt_len = inputs["input_ids"].shape[1]

    # 把input_ids复制group_size份，形成batch
    # shape: (1, seq_len) → (group_size, seq_len)
    batch_input_ids = inputs["input_ids"].repeat(group_size, 1)
    batch_attention_mask = inputs["attention_mask"].repeat(group_size, 1)

    # 一次性生成group_size个回复
    outputs = model.generate(
        input_ids=batch_input_ids,
        attention_mask=batch_attention_mask,
        max_new_tokens=config["max_new_tokens"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        do_sample=True,   # 必须开启采样（每个样本独立采样，结果不同）
        pad_token_id=tokenizer.pad_token_id,
    )

    # 解码每个回复
    responses = []
    for i in range(group_size):
        generated_ids = outputs[i][prompt_len:]
        response_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        responses.append(response_text)

    return responses


def compute_log_probs(
    model, tokenizer, prompt_text: str, response_text: str
) -> torch.Tensor:
    """
    计算模型对 "prompt + response" 中 response 部分每个 token 的 log 概率。

    【面试核心知识点：Policy Gradient 的数学基础】
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    GRPO 的损失函数需要：
      log π(a_t | s_t)  — 策略（模型）在状态 s_t 下选择动作 a_t 的对数概率

    翻译成 LLM 的语言：
      - "状态 s_t" = prompt + 前面已经生成的 token
      - "动作 a_t" = 当前生成的 token
      - log π(a_t | s_t) = 模型输出的 log_softmax 对应 token 的值

    为什么要 log 概率而不是概率？
      1. 数值稳定：概率很小时直接乘会下溢 → log转成加法
      2. 梯度计算：log π 的梯度就是 ∇log π = ∇π / π（policy gradient定理）
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    返回:
        response部分每个token的log概率，shape: (response_length,)
    """
    # 把 prompt + response 拼接后 tokenize
    full_text = prompt_text + response_text
    full_ids = tokenizer(
        full_text,
        return_tensors="pt",
        truncation=True,
        max_length=CONFIG["max_prompt_len"] + CONFIG["max_new_tokens"],
    ).to(model.device)

    prompt_ids = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=CONFIG["max_prompt_len"],
    )
    prompt_len = prompt_ids["input_ids"].shape[1]

    # 前向传播获取logits
    outputs = model(**full_ids)
    logits = outputs.logits  # shape: (1, seq_len, vocab_size)

    # 计算log概率
    # logits[t] 预测的是 token[t+1]
    # 所以 response 的第一个 token 对应 logits[prompt_len - 1]
    response_logits = logits[0, prompt_len - 1:-1, :]  # (response_len, vocab_size)
    response_ids = full_ids["input_ids"][0, prompt_len:]  # (response_len,)

    # 确保长度匹配（截断较长的那个）
    min_len = min(response_logits.shape[0], response_ids.shape[0])
    response_logits = response_logits[:min_len]
    response_ids = response_ids[:min_len]

    # log_softmax → 取对应token的概率
    log_probs = F.log_softmax(response_logits, dim=-1)  # (response_len, vocab_size)
    token_log_probs = log_probs.gather(
        dim=-1,
        index=response_ids.unsqueeze(-1)
    ).squeeze(-1)  # (response_len,)

    return token_log_probs


def compute_kl_penalty(
    model, tokenizer, ref_lora_state: dict,
    prompt_text: str, response_text: str,
    current_log_probs: torch.Tensor,
) -> torch.Tensor:
    """
    计算当前策略与参考策略之间的KL散度。

    【面试知识点：KL散度在RLHF中的作用】
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    KL(π_current || π_ref) = E[log π_current - log π_ref]

    直觉理解：
    - KL = 0 → 两个策略完全一样（没有更新）
    - KL 很大 → 两个策略差异很大（可能过度优化了reward）
    - 我们在loss里加 β * KL 作为惩罚 → 防止偏离太远

    技巧：我们不加载两份模型！
    而是临时把LoRA权重切换为reference版本，计算完再切回来。
    这个 "LoRA权重热切换" 技巧是显存优化的关键。
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    返回:
        标量，平均KL散度
    """
    # --- 保存当前LoRA权重 ---
    current_lora_state = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            current_lora_state[name] = param.data.clone()

    # --- 临时切换到 reference LoRA 权重 ---
    for name, param in model.named_parameters():
        if name in ref_lora_state:
            param.data.copy_(ref_lora_state[name])

    # --- 用 reference 模型计算 log-probs ---
    with torch.no_grad():
        ref_log_probs = compute_log_probs(model, tokenizer, prompt_text, response_text)

    # --- 切换回当前 LoRA 权重 ---
    for name, param in model.named_parameters():
        if name in current_lora_state:
            param.data.copy_(current_lora_state[name])

    # --- 计算 KL 散度 ---
    # KL = E[log π_current - log π_ref]
    # 对response的所有token取平均
    min_len = min(current_log_probs.shape[0], ref_log_probs.shape[0])
    kl = (current_log_probs[:min_len] - ref_log_probs[:min_len]).mean()

    return kl


# =====================================================
# 第 5 部分：GRPO 训练主循环
# =====================================================


def train_grpo(config: dict):
    """
    GRPO 训练主函数。

    【面试话术：描述训练流程】
    "每一步训练中，我对一个prompt生成4个不同的回复，
    用多维度reward function打分，计算组内相对advantage，
    然后用带KL惩罚的policy gradient更新LoRA参数。"

    【GRPO 训练循环的伪代码】
    ━━━━━━━━━━━━━━━━━━━━━━━━━━
    for each prompt:
        1. 生成 G 个回复:  {y_1, y_2, ..., y_G} ~ π(·|x)
        2. 计算 reward:    {r_1, r_2, ..., r_G}
        3. 计算 baseline:  mean = avg(r), std = std(r)
        4. 计算 advantage:  A_i = (r_i - mean) / (std + ε)
        5. 对每个回复:
           a. 计算 log π(y_i | x)
           b. 计算 ratio = exp(log π_new - log π_old)  [PPO-clip]
           c. loss = -min(ratio * A, clip(ratio) * A)   [裁剪防止突变]
           d. loss += β * KL(π_new || π_ref)             [KL惩罚]
        6. 反向传播，更新 LoRA 参数
    ━━━━━━━━━━━━━━━━━━━━━━━━━━
    """
    # --- 设置随机种子（保证可复现）---
    random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed"])

    # --- 初始化 W&B ---
    wandb.init(
        project=config["wandb_project"],
        name=config["wandb_run_name"],
        config=config,
    )

    # --- 加载模型 ---
    model, tokenizer, ref_lora_state = load_models(config)

    # --- 加载数据 ---
    dataset = GRPODataset(config["train_data"], config["num_train_samples"])

    # --- 配置优化器 ---
    # 只优化 LoRA 参数（requires_grad=True 的参数）
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config["lr"],
        weight_decay=0.01,  # 轻微的权重衰减防止过拟合
    )

    # --- 学习率调度器（余弦退火）---
    total_steps = len(dataset) * config["num_epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config["lr"] * 0.1,  # 最低降到初始LR的10%
    )

    # --- 创建输出目录 ---
    os.makedirs(config["output_dir"], exist_ok=True)

    # --- 训练循环 ---
    print("\n" + "=" * 60)
    print("🚀 开始 GRPO 训练!")
    print(f"   数据量: {len(dataset)} | Epochs: {config['num_epochs']}")
    print(f"   Group size: {config['group_size']} | LR: {config['lr']}")
    print(f"   KL coeff: {config['kl_coeff']} | Clip eps: {config['clip_eps']}")
    print(f"   总步数: {total_steps}")
    print("=" * 60)

    global_step = 0
    best_avg_reward = -float("inf")
    start_time = time.time()

    # 用于累计日志的变量
    log_rewards = []
    log_kl = []
    log_loss = []
    log_advantages = []

    for epoch in range(config["num_epochs"]):
        print(f"\n{'─' * 40}")
        print(f"Epoch {epoch + 1}/{config['num_epochs']}")
        print(f"{'─' * 40}")

        # 每个epoch打乱数据顺序
        indices = list(range(len(dataset)))
        random.shuffle(indices)

        for data_idx, sample_idx in enumerate(indices):
            sample = dataset[sample_idx]
            global_step += 1

            # ── 步骤 1: 构建 prompt ──
            prompt_text = build_prompt_text(tokenizer, sample["prompt_messages"])

            # ── 步骤 2: 生成 G 个回复 ──
            model.eval()  # 生成时用eval模式（关闭dropout等）
            responses = generate_responses(
                model, tokenizer, prompt_text,
                config["group_size"], config
            )

            # ── 步骤 3: 计算每个回复的 reward ──
            rewards = []
            reward_details = []
            for resp in responses:
                r = compute_reward(
                    resp,
                    sample["available_tools"],
                    sample["expected_tool"],
                    sample["is_tool_call_expected"],
                )
                rewards.append(r["total"])
                reward_details.append(r)

            rewards_tensor = torch.tensor(rewards, dtype=torch.float32)

            # ── 步骤 4: 计算 advantage（组内相对排名）──
            """
            advantage = (reward - mean) / (std + ε)

            这就是 GRPO 的精髓：
            - 不需要 critic/value model
            - 直接用组内统计量作为 baseline
            - mean 移除了难度偏差（难的prompt整体分低，但组内好的还是正advantage）
            - std 归一化了尺度（不同prompt的reward范围可能不同）
            - ε 防止除零（当所有回复分数一样时std=0）
            """
            mean_reward = rewards_tensor.mean()
            std_reward = rewards_tensor.std()
            eps = 1e-8  # 防止除零的小常数

            if std_reward < eps:
                # 所有回复得分一样 → advantage全为0 → 跳过这个样本
                # （没有好坏之分，模型学不到东西）
                advantages = torch.zeros_like(rewards_tensor)
            else:
                advantages = (rewards_tensor - mean_reward) / (std_reward + eps)

            # ── 步骤 5: 计算 loss 并更新 ──
            model.train()  # 切回训练模式

            total_loss = torch.tensor(0.0, device=model.device, requires_grad=False)
            total_kl = 0.0
            valid_responses = 0

            # 对每个回复分别计算loss，然后平均
            for i, (resp, adv) in enumerate(zip(responses, advantages)):
                if abs(adv.item()) < eps:
                    continue  # advantage为0的跳过（对训练没贡献）

                # 计算当前策略的 log-probs
                current_log_probs = compute_log_probs(
                    model, tokenizer, prompt_text, resp
                )

                if current_log_probs.shape[0] == 0:
                    continue  # 空回复跳过

                # 计算 KL 惩罚
                kl = compute_kl_penalty(
                    model, tokenizer, ref_lora_state,
                    prompt_text, resp, current_log_probs
                )
                total_kl += kl.item()

                # ── Policy Gradient Loss ──
                """
                【面试核心公式】

                简化版GRPO loss（不用importance sampling ratio）:
                  L = -advantage * mean(log_probs) + β * KL

                为什么用这个简化版而不是完整的PPO-clip？
                1. 我们每步都是用当前策略生成回复的（on-policy）
                   → ratio = π_new/π_old ≈ 1（因为π_new就是π_old）
                   → clip(ratio) 没有实际作用
                2. 简化后训练更稳定，对于我们的小规模实验足够了
                3. 真正防止策略突变的是 KL惩罚 + 小学习率

                完整版（供面试时深入讨论时使用）:
                  ratio = exp(log_π_new - log_π_old)
                  L_clip = -min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)
                  L_total = L_clip + β * KL
                """
                # 用 advantage 加权的 policy gradient
                # advantage > 0 → 增加这个回复的概率 → loss为负
                # advantage < 0 → 减少这个回复的概率 → loss为正
                mean_log_prob = current_log_probs.mean()
                pg_loss = -(adv.to(model.device) * mean_log_prob)

                # 加上 KL 惩罚
                step_loss = pg_loss + config["kl_coeff"] * kl

                # 反向传播（accumulate gradients）
                step_loss.backward()
                valid_responses += 1
                total_loss = total_loss + step_loss.detach()

            # ── 梯度更新 ──
            if valid_responses > 0:
                # 梯度裁剪（防止梯度爆炸）
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    config["max_grad_norm"]
                )
                optimizer.step()
                scheduler.step()

            optimizer.zero_grad()  # 清零梯度（无论是否更新了）

            # ── 日志记录 ──
            avg_reward = mean_reward.item()
            avg_kl = total_kl / max(valid_responses, 1)
            avg_loss = total_loss.item() / max(valid_responses, 1)
            avg_adv = advantages.mean().item()

            log_rewards.append(avg_reward)
            log_kl.append(avg_kl)
            log_loss.append(avg_loss)
            log_advantages.append(avg_adv)

            # W&B 日志
            wandb.log({
                "reward/mean": avg_reward,
                "reward/max": max(rewards),
                "reward/min": min(rewards),
                "kl/mean": avg_kl,
                "loss/total": avg_loss,
                "advantage/mean": avg_adv,
                "lr": scheduler.get_last_lr()[0],
                "step": global_step,
            })

            # 打印日志
            if global_step % config["logging_steps"] == 0:
                elapsed = time.time() - start_time
                steps_per_min = global_step / (elapsed / 60)
                eta_min = (total_steps - global_step) / max(steps_per_min, 0.01)

                recent_reward = sum(log_rewards[-config["logging_steps"]:]) / \
                    min(len(log_rewards), config["logging_steps"])
                recent_kl = sum(log_kl[-config["logging_steps"]:]) / \
                    min(len(log_kl), config["logging_steps"])
                recent_loss = sum(log_loss[-config["logging_steps"]:]) / \
                    min(len(log_loss), config["logging_steps"])

                print(
                    f"  Step {global_step}/{total_steps} | "
                    f"Reward: {recent_reward:.3f} | "
                    f"KL: {recent_kl:.4f} | "
                    f"Loss: {recent_loss:.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                    f"ETA: {eta_min:.1f}min"
                )

                # 打印一个样例（每隔一段看看模型生成了什么）
                if global_step % (config["logging_steps"] * 4) == 0:
                    print(f"    [样例] Prompt: {sample['prompt_messages'][-1]['content'][:80]}...")
                    print(f"    [样例] 最佳回复 (reward={max(rewards):.2f}):")
                    best_idx = rewards.index(max(rewards))
                    print(f"    {responses[best_idx][:150]}...")
                    print(f"    [样例] 最差回复 (reward={min(rewards):.2f}):")
                    worst_idx = rewards.index(min(rewards))
                    print(f"    {responses[worst_idx][:150]}...")
                    print()

            # ── 保存 checkpoint ──
            if global_step % config["save_steps"] == 0:
                ckpt_dir = os.path.join(config["output_dir"], f"checkpoint-{global_step}")
                model.save_pretrained(ckpt_dir)
                print(f"  💾 Checkpoint 已保存: {ckpt_dir}")

                # 更新最佳模型
                recent_avg = sum(log_rewards[-config["save_steps"]:]) / \
                    min(len(log_rewards), config["save_steps"])
                if recent_avg > best_avg_reward:
                    best_avg_reward = recent_avg
                    best_dir = os.path.join(config["output_dir"], "best")
                    model.save_pretrained(best_dir)
                    print(f"  ⭐ 最佳模型更新! Avg reward: {best_avg_reward:.3f}")

            # ── 显存清理 ──
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ── 训练结束 ──
    total_time = (time.time() - start_time) / 60
    print("\n" + "=" * 60)
    print(f"✅ GRPO 训练完成!")
    print(f"   总时间: {total_time:.1f} 分钟")
    print(f"   总步数: {global_step}")
    print(f"   最佳平均 reward: {best_avg_reward:.3f}")
    print("=" * 60)

    # 保存最终模型
    final_dir = os.path.join(config["output_dir"], "final")
    model.save_pretrained(final_dir)
    print(f"[保存] 最终模型: {final_dir}")

    # 保存训练配置
    config_path = os.path.join(config["output_dir"], "training_config.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    print(f"[保存] 训练配置: {config_path}")

    wandb.finish()
    return model, tokenizer


# =====================================================
# 第 6 部分：快速验证函数
# =====================================================


def quick_verify(model, tokenizer):
    """
    训练后快速验证：用几个测试用例检查模型行为。
    """
    print("\n" + "=" * 60)
    print("🔍 GRPO 训练后快速验证")
    print("=" * 60)

    test_cases = [
        {
            "name": "工具调用 - 查天气",
            "messages": [
                {"role": "system", "content": (
                    "You are a helpful assistant with access to the following tools:\n"
                    '[{"type": "function", "function": {"name": "get_weather", '
                    '"description": "Get weather info", "parameters": {"type": "object", '
                    '"properties": {"city": {"type": "string"}}, "required": ["city"]}}}]'
                )},
                {"role": "user", "content": "What's the weather in Tokyo?"},
            ],
            "expect": "应调用 get_weather",
        },
        {
            "name": "闲聊 - 不应调用工具",
            "messages": [
                {"role": "system", "content": (
                    "You are a helpful assistant with access to the following tools:\n"
                    '[{"type": "function", "function": {"name": "get_weather", '
                    '"description": "Get weather info", "parameters": {"type": "object", '
                    '"properties": {"city": {"type": "string"}}, "required": ["city"]}}}]'
                )},
                {"role": "user", "content": "Hi! How are you doing today?"},
            ],
            "expect": "不应调用工具，直接回复",
        },
        {
            "name": "抗幻觉 - 没有对应工具",
            "messages": [
                {"role": "system", "content": (
                    "You are a helpful assistant with access to the following tools:\n"
                    '[{"type": "function", "function": {"name": "get_weather", '
                    '"description": "Get weather info", "parameters": {"type": "object", '
                    '"properties": {"city": {"type": "string"}}, "required": ["city"]}}}]'
                )},
                {"role": "user", "content": "Write me a poem about spring."},
            ],
            "expect": "不应调用工具（没有写诗工具）",
        },
    ]

    model.eval()
    for tc in test_cases:
        print(f"\n--- {tc['name']} ---")
        print(f"  期望: {tc['expect']}")

        prompt_text = tokenizer.apply_chat_template(
            tc["messages"], tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.1,  # 验证时用低温度（更确定性的输出）
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        response = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True
        )
        print(f"  回复: {response[:200]}")


# =====================================================
# 第 7 部分：主入口
# =====================================================

if __name__ == "__main__":
    print("=" * 60)
    print("GRPO Training Script - Tool Calling RL")
    print("=" * 60)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print()

    # 检查必要文件
    assert os.path.exists(CONFIG["sft_adapter"]), \
        f"SFT模型不存在: {CONFIG['sft_adapter']}，请先完成第四周训练！"
    assert os.path.exists(CONFIG["train_data"]), \
        f"训练数据不存在: {CONFIG['train_data']}，请先完成第三周数据准备！"

    # 开始训练
    model, tokenizer = train_grpo(CONFIG)

    # 快速验证
    quick_verify(model, tokenizer)

    print("\n✅ 全部完成！接下来可以运行 05b_rejection_sampling.py 做对比实验。")
