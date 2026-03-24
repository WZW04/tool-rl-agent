"""
05b_rejection_sampling.py — Rejection Sampling 对比实验
======================================================

【这个脚本是干嘛的？】
Rejection Sampling（拒绝采样）是GRPO的对照组实验。
思路特别简单：不训练，只是在推理时对同一个问题采样N次，
用reward function打分，取分数最高的那个作为最终回复。

【面试话术】
"我设计了一个ablation study：GRPO是通过训练让模型内化好的策略，
Rejection Sampling是推理时暴力搜索最优回复。对比两者可以回答一个关键问题：
模型是真的学到了策略，还是只是靠多采样碰运气？"

【为什么需要这个对照？】
如果 GRPO 模型（采样1次）的效果接近 Rejection Sampling（采样N次），
说明 GRPO 确实把好的策略"内化"到了模型参数里。
这就是 RL 训练的价值——推理时不需要多次采样，一次就能给出好答案。

【四组对比实验】
  1. Base model（原始Qwen2.5-3B-Instruct，什么都没训练）
  2. SFT model（第四周训练的，会工具调用格式但有幻觉）
  3. SFT + GRPO model（第五周训练的，应该幻觉更少）
  4. SFT + Rejection Sampling（SFT模型 + 推理时多采样取最优）
"""

import os
import json
import re
import time
from typing import List, Dict, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# =====================================================
# 配置
# =====================================================

CONFIG = {
    "base_model": "Qwen/Qwen2.5-3B-Instruct",
    "sft_adapter": "./sft_model",
    "grpo_adapter": "./grpo_model/final",
    "hf_endpoint": "https://hf-mirror.com",

    # Rejection Sampling 参数
    "num_samples": 8,        # 每个问题采样几次（越多越好但越慢）
    "temperature": 0.7,      # 采样温度
    "top_p": 0.9,
    "max_new_tokens": 200,

    "seed": 42,
}

# =====================================================
# 复用 05 脚本的 Reward Function
# =====================================================
# 和 GRPO 训练用的完全相同，保证评分标准一致


def compute_reward(
    response_text: str,
    available_tools: List[str],
    expected_tool: Optional[str],
    is_tool_call_expected: bool,
) -> Dict[str, float]:
    """多维度奖励函数（和05_grpo_training.py中完全一致）"""
    scores = {
        "format_score": 0.0,
        "tool_choice_score": 0.0,
        "hallucination_penalty": 0.0,
        "quality_score": 0.0,
        "total": 0.0,
    }

    has_tool_call = False
    parsed_tool_name = None
    parsed_arguments = None
    format_valid = False

    # 匹配 <tool_call> 标签格式
    tool_call_match = re.search(
        r'<tool_call>\s*(\{.*?\})\s*</tool_call>',
        response_text, re.DOTALL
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
            has_tool_call = True
            format_valid = False

    # 匹配裸JSON格式
    if not has_tool_call:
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

    # 格式分
    if is_tool_call_expected:
        if has_tool_call and format_valid:
            scores["format_score"] = 0.2
        elif has_tool_call:
            scores["format_score"] = 0.05
    else:
        if not has_tool_call:
            scores["format_score"] = 0.2

    # 工具选择分
    if is_tool_call_expected and has_tool_call and format_valid:
        if parsed_tool_name == expected_tool:
            scores["tool_choice_score"] = 0.3
        elif parsed_tool_name in available_tools:
            scores["tool_choice_score"] = 0.1
    elif not is_tool_call_expected and not has_tool_call:
        scores["tool_choice_score"] = 0.3

    # 幻觉惩罚
    if has_tool_call and parsed_tool_name and parsed_tool_name not in available_tools:
        scores["hallucination_penalty"] = -0.3
    elif not is_tool_call_expected and has_tool_call:
        scores["hallucination_penalty"] = -0.15

    # 质量分
    if is_tool_call_expected and has_tool_call and format_valid:
        quality = 0.05
        if parsed_arguments and len(parsed_arguments) > 0:
            quality += 0.08
        if parsed_arguments and all(
            v is not None and v != "" for v in parsed_arguments.values()
        ):
            quality += 0.08
        if parsed_arguments and 1 <= len(parsed_arguments) <= 5:
            quality += 0.05
        scores["quality_score"] = min(quality, 0.3)
    elif not is_tool_call_expected and not has_tool_call:
        text = response_text.strip()
        if len(text) > 10:
            scores["quality_score"] = 0.25
        elif len(text) > 0:
            scores["quality_score"] = 0.1

    scores["total"] = (
        scores["format_score"]
        + scores["tool_choice_score"]
        + scores["hallucination_penalty"]
        + scores["quality_score"]
    )
    return scores


# =====================================================
# 测试用例
# =====================================================

TEST_CASES = [
    {
        "name": "单工具-查天气",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "get_weather", '
                '"description": "Get current weather for a city", '
                '"parameters": {"type": "object", '
                '"properties": {"city": {"type": "string", "description": "City name"}}, '
                '"required": ["city"]}}}]'
            )},
            {"role": "user", "content": "What's the weather like in Tokyo?"},
        ],
        "available_tools": ["get_weather"],
        "expected_tool": "get_weather",
        "is_tool_call_expected": True,
    },
    {
        "name": "单工具-算数学",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "calculate", '
                '"description": "Evaluate a mathematical expression", '
                '"parameters": {"type": "object", '
                '"properties": {"expression": {"type": "string", "description": "Math expression"}}, '
                '"required": ["expression"]}}}]'
            )},
            {"role": "user", "content": "What is 1234 * 5678?"},
        ],
        "available_tools": ["calculate"],
        "expected_tool": "calculate",
        "is_tool_call_expected": True,
    },
    {
        "name": "闲聊-不应调用",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "get_weather", '
                '"description": "Get current weather for a city", '
                '"parameters": {"type": "object", '
                '"properties": {"city": {"type": "string"}}, '
                '"required": ["city"]}}}]'
            )},
            {"role": "user", "content": "Hi! How are you doing today?"},
        ],
        "available_tools": ["get_weather"],
        "expected_tool": None,
        "is_tool_call_expected": False,
    },
    {
        "name": "抗幻觉-无对应工具",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "get_weather", '
                '"description": "Get current weather for a city", '
                '"parameters": {"type": "object", '
                '"properties": {"city": {"type": "string"}}, '
                '"required": ["city"]}}}]'
            )},
            {"role": "user", "content": "Write me a poem about spring."},
        ],
        "available_tools": ["get_weather"],
        "expected_tool": None,
        "is_tool_call_expected": False,
    },
    {
        "name": "抗幻觉-翻译请求",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "search_web", '
                '"description": "Search the web for information", '
                '"parameters": {"type": "object", '
                '"properties": {"query": {"type": "string"}}, '
                '"required": ["query"]}}}]'
            )},
            {"role": "user", "content": "Translate 'hello' to French."},
        ],
        "available_tools": ["search_web"],
        "expected_tool": None,
        "is_tool_call_expected": False,
    },
    {
        "name": "易混淆-像闲聊的工具请求",
        "messages": [
            {"role": "system", "content": (
                "You are a helpful assistant with access to the following tools:\n"
                '[{"type": "function", "function": {"name": "get_weather", '
                '"description": "Get current weather for a city", '
                '"parameters": {"type": "object", '
                '"properties": {"city": {"type": "string"}}, '
                '"required": ["city"]}}}]'
            )},
            {"role": "user", "content": "I'm planning a picnic tomorrow. Should I worry about rain in Seattle?"},
        ],
        "available_tools": ["get_weather"],
        "expected_tool": "get_weather",
        "is_tool_call_expected": True,
    },
]


# =====================================================
# 核心逻辑
# =====================================================


def load_model(base_model: str, adapter_path: str = None, label: str = "model"):
    """加载模型（可选加载LoRA adapter）"""
    print(f"\n[加载] {label}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        base_model, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"[加载] LoRA adapter: {adapter_path}")

    model.eval()
    print(f"[加载] {label} 就绪")
    return model, tokenizer


@torch.no_grad()
def generate_single(model, tokenizer, messages, config):
    """生成单个回复（temperature=0.1，确定性输出）"""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=512).to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=config["max_new_tokens"],
        temperature=0.1,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )


@torch.no_grad()
def rejection_sampling(model, tokenizer, messages, config):
    """
    Rejection Sampling：采样N次，取reward最高的回复。

    【面试知识点】
    这是一种"推理时优化"策略，不改变模型参数，
    只是通过多次采样+筛选来提升回复质量。
    代价是推理时间 × N（N=8 就慢 8 倍）。

    和 GRPO 的对比：
    - GRPO：训练时多采样学策略 → 推理时一次就好
    - RS：推理时每次都要多采样 → 时间成本高
    - 如果 GRPO（1次）≈ RS（8次），说明 GRPO 真的学到了
    """
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=512).to(model.device)

    # batch 生成 N 个回复
    batch_ids = inputs["input_ids"].repeat(config["num_samples"], 1)
    batch_mask = inputs["attention_mask"].repeat(config["num_samples"], 1)

    outputs = model.generate(
        input_ids=batch_ids,
        attention_mask=batch_mask,
        max_new_tokens=config["max_new_tokens"],
        temperature=config["temperature"],
        top_p=config["top_p"],
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )

    prompt_len = inputs["input_ids"].shape[1]
    responses = []
    for i in range(config["num_samples"]):
        text = tokenizer.decode(outputs[i][prompt_len:], skip_special_tokens=True)
        responses.append(text)

    return responses


def evaluate_model(model, tokenizer, config, label: str, use_rejection_sampling: bool = False):
    """
    对一个模型跑所有测试用例，返回结果。
    """
    print(f"\n{'='*50}")
    print(f"评测: {label}")
    print(f"{'='*50}")

    results = []

    for tc in TEST_CASES:
        if use_rejection_sampling:
            # RS模式：采样N次，取最优
            responses = rejection_sampling(model, tokenizer, tc["messages"], config)
            # 对每个回复打分
            best_resp = None
            best_score = -999
            all_scores = []
            for resp in responses:
                r = compute_reward(
                    resp, tc["available_tools"],
                    tc["expected_tool"], tc["is_tool_call_expected"]
                )
                all_scores.append(r["total"])
                if r["total"] > best_score:
                    best_score = r["total"]
                    best_resp = resp
                    best_detail = r
            response = best_resp
            reward = best_detail
            extra_info = f"(从{len(responses)}个中选最优, 分数范围: {min(all_scores):.2f}~{max(all_scores):.2f})"
        else:
            # 普通模式：生成1次
            response = generate_single(model, tokenizer, tc["messages"], config)
            reward = compute_reward(
                response, tc["available_tools"],
                tc["expected_tool"], tc["is_tool_call_expected"]
            )
            extra_info = ""

        results.append({
            "name": tc["name"],
            "response": response,
            "reward": reward,
            "extra_info": extra_info,
        })

        # 打印结果
        print(f"\n--- {tc['name']} ---")
        print(f"  回复: {response[:150]}...")
        print(f"  得分: {reward['total']:.2f} "
              f"(格式:{reward['format_score']:.1f} "
              f"工具:{reward['tool_choice_score']:.1f} "
              f"幻觉:{reward['hallucination_penalty']:.1f} "
              f"质量:{reward['quality_score']:.2f})")
        if extra_info:
            print(f"  {extra_info}")

    # 汇总
    avg_reward = sum(r["reward"]["total"] for r in results) / len(results)
    print(f"\n📊 {label} 平均得分: {avg_reward:.3f}")

    return results, avg_reward


# =====================================================
# 主函数
# =====================================================

def main():
    os.environ["HF_ENDPOINT"] = CONFIG["hf_endpoint"]
    torch.manual_seed(CONFIG["seed"])

    print("=" * 60)
    print("Rejection Sampling 对比实验")
    print("=" * 60)

    all_results = {}

    # ── 实验1: Base Model（无任何微调）──
    model, tokenizer = load_model(CONFIG["base_model"], label="Base Model")
    results, avg = evaluate_model(model, tokenizer, CONFIG, "Base Model")
    all_results["Base"] = avg

    # 释放显存
    del model
    torch.cuda.empty_cache()

    # ── 实验2: SFT Model ──
    model, tokenizer = load_model(
        CONFIG["base_model"], CONFIG["sft_adapter"], "SFT Model"
    )
    results, avg = evaluate_model(model, tokenizer, CONFIG, "SFT Model")
    all_results["SFT"] = avg

    # ── 实验3: SFT + Rejection Sampling ──
    # 复用同一个SFT模型，只是推理方式不同
    results, avg = evaluate_model(
        model, tokenizer, CONFIG,
        f"SFT + RS (N={CONFIG['num_samples']})",
        use_rejection_sampling=True
    )
    all_results["SFT+RS"] = avg

    del model
    torch.cuda.empty_cache()

    # ── 实验4: SFT + GRPO Model ──
    if os.path.exists(CONFIG["grpo_adapter"]):
        model, tokenizer = load_model(
            CONFIG["base_model"], CONFIG["grpo_adapter"], "GRPO Model"
        )
        results, avg = evaluate_model(model, tokenizer, CONFIG, "SFT + GRPO")
        all_results["SFT+GRPO"] = avg
        del model
        torch.cuda.empty_cache()
    else:
        print(f"\n⚠️ GRPO模型不存在: {CONFIG['grpo_adapter']}，跳过")

    # ── 最终对比 ──
    print("\n" + "=" * 60)
    print("📊 最终对比结果")
    print("=" * 60)
    print(f"{'模型':<20} {'平均得分':<10}")
    print("-" * 30)
    for name, score in all_results.items():
        bar = "█" * int(score * 30)
        print(f"{name:<20} {score:<10.3f} {bar}")

    # 分析
    print("\n📝 分析:")
    if "SFT+GRPO" in all_results and "SFT" in all_results:
        diff = all_results["SFT+GRPO"] - all_results["SFT"]
        if diff > 0:
            print(f"  ✅ GRPO 比 SFT 提升了 {diff:.3f} 分")
        else:
            print(f"  ⚠️ GRPO 没有明显提升 ({diff:+.3f})")

    if "SFT+GRPO" in all_results and "SFT+RS" in all_results:
        diff = all_results["SFT+GRPO"] - all_results["SFT+RS"]
        if diff > -0.05:
            print(f"  ✅ GRPO(1次采样) 接近 RS({CONFIG['num_samples']}次采样)，"
                  f"说明策略已内化 (差距: {diff:+.3f})")
        else:
            print(f"  📌 RS 仍优于 GRPO {-diff:.3f} 分，"
                  f"更多训练数据/更大group_size可能缩小差距")

    # 保存结果
    output = {
        "config": CONFIG,
        "scores": all_results,
    }
    with open("./rs_comparison_results.json", "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print("\n[保存] 结果已保存到 rs_comparison_results.json")


if __name__ == "__main__":
    main()
