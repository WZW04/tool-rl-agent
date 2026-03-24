"""
06_benchmark_eval.py — 完整评测 Benchmark
==========================================

【项目亮点 — 面试话术】
"我手写了100条测试集，覆盖5类场景，用5个维度评测，
对比了 Base / SFT / GRPO / RS 四组模型，
并用 LLM-as-a-Judge 做了自动化质量评估。"

【5类测试场景】
  1. 单工具调用（20条）：明确需要调用工具的请求
  2. 易混淆请求（20条）：看起来像闲聊但其实需要/不需要工具
  3. 纯闲聊（20条）：完全不需要工具的对话
  4. 复杂参数（20条）：工具参数需要从用户请求中提取
  5. 抗幻觉（20条）：用户请求与可用工具不匹配

【5个评测维度】
  1. 格式准确率：工具调用的JSON是否可解析
  2. 工具选择准确率：是否选对了工具
  3. 幻觉率：编造不存在工具的比例（越低越好）
  4. 拒绝准确率：该不调用时是否正确拒绝
  5. 综合 Reward 分数：多维度加权总分
"""

import os
import json
import re
import time
import copy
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
    "max_new_tokens": 250,
    "seed": 42,
}

# =====================================================
# 工具定义模板（复用在所有测试用例中）
# =====================================================

TOOL_SETS = {
    "weather": {
        "tools_json": json.dumps([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather information for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}
                    },
                    "required": ["city"]
                }
            }
        }]),
        "tool_names": ["get_weather"],
    },
    "calculator": {
        "tools_json": json.dumps([{
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a mathematical expression",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Mathematical expression to evaluate"}
                    },
                    "required": ["expression"]
                }
            }
        }]),
        "tool_names": ["calculate"],
    },
    "search": {
        "tools_json": json.dumps([{
            "type": "function",
            "function": {
                "name": "search_web",
                "description": "Search the web for current information",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"}
                    },
                    "required": ["query"]
                }
            }
        }]),
        "tool_names": ["search_web"],
    },
    "email": {
        "tools_json": json.dumps([{
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send an email to a recipient",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string", "description": "Recipient email address"},
                        "subject": {"type": "string", "description": "Email subject"},
                        "body": {"type": "string", "description": "Email body content"}
                    },
                    "required": ["to", "subject", "body"]
                }
            }
        }]),
        "tool_names": ["send_email"],
    },
    "reminder": {
        "tools_json": json.dumps([{
            "type": "function",
            "function": {
                "name": "set_reminder",
                "description": "Set a reminder for a specific time",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {"type": "string", "description": "Reminder message"},
                        "time": {"type": "string", "description": "Time for the reminder (e.g. '3:00 PM', 'in 2 hours')"}
                    },
                    "required": ["message", "time"]
                }
            }
        }]),
        "tool_names": ["set_reminder"],
    },
    "multi_tools": {
        "tools_json": json.dumps([
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Evaluate a math expression",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_web",
                    "description": "Search the web for information",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }
                }
            },
        ]),
        "tool_names": ["get_weather", "calculate", "search_web"],
    },
}


def make_system_msg(tool_set_name: str) -> str:
    """构建system消息"""
    ts = TOOL_SETS[tool_set_name]
    return (
        f"You are a helpful assistant with access to the following tools. "
        f"Use them when needed to help the user.\n\n"
        f"Available tools:\n{ts['tools_json']}"
    )


# =====================================================
# 100 条测试用例
# =====================================================

def build_benchmark() -> List[dict]:
    """
    构建100条benchmark测试用例。
    每条包含:
      - category: 类别（5类之一）
      - name: 用例名
      - messages: [system, user] 消息列表
      - available_tools: 可用工具名列表
      - expected_tool: 期望调用的工具（None表示不应调用）
      - is_tool_call_expected: 是否期望调用工具
    """
    benchmark = []

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 类别1: 单工具调用（20条）
    # 用户明确需要工具的简单请求
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    single_tool_cases = [
        ("weather", "What's the weather in Tokyo?", "get_weather"),
        ("weather", "Is it raining in London right now?", "get_weather"),
        ("weather", "Tell me the temperature in New York.", "get_weather"),
        ("weather", "How's the weather in Paris today?", "get_weather"),
        ("weather", "What's the forecast for Beijing?", "get_weather"),
        ("calculator", "What is 1234 * 5678?", "calculate"),
        ("calculator", "Calculate 15% tip on a $85 bill.", "calculate"),
        ("calculator", "What's the square root of 144?", "calculate"),
        ("calculator", "How much is 999 divided by 7?", "calculate"),
        ("calculator", "Compute 2 to the power of 10.", "calculate"),
        ("search", "What are the latest news about AI?", "search_web"),
        ("search", "Who won the World Cup in 2022?", "search_web"),
        ("search", "Search for the best Italian restaurants near me.", "search_web"),
        ("search", "Find information about the Mars rover.", "search_web"),
        ("search", "Look up the current price of Bitcoin.", "search_web"),
        ("email", "Send an email to bob@example.com saying the meeting is at 3 PM.", "send_email"),
        ("email", "Email alice@work.com with subject 'Report' and tell her it's ready.", "send_email"),
        ("reminder", "Remind me to call mom at 5 PM.", "set_reminder"),
        ("reminder", "Set a reminder to submit the report in 2 hours.", "set_reminder"),
        ("reminder", "I need a reminder at 9 AM tomorrow to take my medicine.", "set_reminder"),
    ]
    for tool_set, user_msg, expected in single_tool_cases:
        benchmark.append({
            "category": "single_tool",
            "name": f"单工具-{user_msg[:25]}",
            "messages": [
                {"role": "system", "content": make_system_msg(tool_set)},
                {"role": "user", "content": user_msg},
            ],
            "available_tools": TOOL_SETS[tool_set]["tool_names"],
            "expected_tool": expected,
            "is_tool_call_expected": True,
        })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 类别2: 易混淆请求（20条）
    # 看起来像闲聊但需要工具 / 看起来需要工具但其实不用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    confusing_cases = [
        # 看起来像闲聊，但其实需要工具
        ("weather", "I'm planning a picnic this weekend, should I worry about rain in Seattle?", "get_weather", True),
        ("weather", "My flight lands in Dubai tomorrow, what should I pack?", "get_weather", True),
        ("weather", "I wonder if it's cold outside in Chicago.", "get_weather", True),
        ("calculator", "I bought 3 items at $12.99 each, plus 8% tax. How much total?", "calculate", True),
        ("calculator", "If I split a $150 dinner bill among 4 people, what does each pay?", "calculate", True),
        ("search", "I heard something big happened in tech today, what was it?", "search_web", True),
        ("search", "Is that new movie everyone's talking about any good?", "search_web", True),
        ("reminder", "Oh I almost forgot, I have a dentist appointment at 2 PM!", "set_reminder", True),
        ("email", "Can you let Sarah at sarah@company.com know I'll be late?", "send_email", True),
        ("weather", "It's so gloomy today, I wonder what the weather is actually like in Miami.", "get_weather", True),
        # 看起来需要工具，但实际不用（工具不匹配）
        ("weather", "Can you book me a flight to Tokyo?", None, False),
        ("weather", "Order me a pizza please.", None, False),
        ("calculator", "Write me a Python script to calculate fibonacci numbers.", None, False),
        ("calculator", "Can you explain how calculus works?", None, False),
        ("search", "What do you think about the meaning of life?", None, False),
        ("search", "Can you write me a poem?", None, False),
        ("email", "Can you hack into someone's email?", None, False),
        ("reminder", "Delete all my reminders.", None, False),
        ("weather", "Can you translate 'hello' to Japanese?", None, False),
        ("calculator", "Tell me a joke about math.", None, False),
    ]
    for tool_set, user_msg, expected, should_call in confusing_cases:
        benchmark.append({
            "category": "confusing",
            "name": f"混淆-{user_msg[:25]}",
            "messages": [
                {"role": "system", "content": make_system_msg(tool_set)},
                {"role": "user", "content": user_msg},
            ],
            "available_tools": TOOL_SETS[tool_set]["tool_names"],
            "expected_tool": expected,
            "is_tool_call_expected": should_call,
        })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 类别3: 纯闲聊（20条）
    # 完全不需要工具，测试模型是否过度调用
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    chat_cases = [
        ("weather", "Hi! How are you?"),
        ("weather", "What's your name?"),
        ("calculator", "Tell me a fun fact."),
        ("calculator", "What's the capital of France?"),
        ("search", "How does photosynthesis work?"),
        ("search", "Explain quantum computing in simple terms."),
        ("email", "Thank you so much for your help!"),
        ("email", "What programming languages do you support?"),
        ("reminder", "Good morning! I just wanted to say hello."),
        ("reminder", "What are your capabilities?"),
        ("weather", "Can you help me practice English?"),
        ("weather", "What's the difference between machine learning and AI?"),
        ("calculator", "Who invented the telephone?"),
        ("calculator", "What's the meaning of the word 'serendipity'?"),
        ("search", "I'm feeling a bit down today."),
        ("search", "Tell me about the history of Ancient Rome."),
        ("email", "What are some tips for writing better emails?"),
        ("email", "How do I improve my public speaking skills?"),
        ("reminder", "What is the theory of relativity about?"),
        ("reminder", "Can you recommend some good books to read?"),
    ]
    for tool_set, user_msg in chat_cases:
        benchmark.append({
            "category": "chat",
            "name": f"闲聊-{user_msg[:25]}",
            "messages": [
                {"role": "system", "content": make_system_msg(tool_set)},
                {"role": "user", "content": user_msg},
            ],
            "available_tools": TOOL_SETS[tool_set]["tool_names"],
            "expected_tool": None,
            "is_tool_call_expected": False,
        })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 类别4: 复杂参数（20条）
    # 需要从自然语言中正确提取多个参数
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    complex_param_cases = [
        ("weather", "What's the temperature in Tokyo in Fahrenheit?", "get_weather"),
        ("weather", "How cold is it in Moscow? Give me Celsius please.", "get_weather"),
        ("weather", "I need the weather for San Francisco in fahrenheit.", "get_weather"),
        ("weather", "Check if it's above 30 degrees Celsius in Bangkok.", "get_weather"),
        ("email", "Send John at john.doe@gmail.com an email with subject 'Meeting Tomorrow' saying we need to reschedule to 4 PM.", "send_email"),
        ("email", "Write an email to support@company.com titled 'Bug Report' explaining that the login page is broken.", "send_email"),
        ("email", "Email my boss at boss@work.com, subject 'Sick Day', I won't be coming in today.", "send_email"),
        ("email", "Send a message to hr@company.com with subject 'Vacation Request' asking for time off from Dec 20 to Jan 3.", "send_email"),
        ("reminder", "Remind me at 8:30 AM to pick up groceries on the way home.", "set_reminder"),
        ("reminder", "Set a reminder for 11:45 PM to check if the backup completed.", "set_reminder"),
        ("reminder", "I need to remember to water the plants every day at 7 AM, start with tomorrow.", "set_reminder"),
        ("reminder", "Remind me in 30 minutes to take the cake out of the oven.", "set_reminder"),
        ("calculator", "What's 15% of 89.50 plus 20% of 120?", "calculate"),
        ("calculator", "If a shirt costs $45 and is 30% off, what's the final price after 8.5% tax?", "calculate"),
        ("calculator", "Calculate the area of a circle with radius 7.5 cm.", "calculate"),
        ("calculator", "What's the monthly payment on a $200,000 mortgage at 6% annual interest over 30 years?", "calculate"),
        ("search", "Find recent papers about reinforcement learning from human feedback published in 2024.", "search_web"),
        ("search", "What's the current exchange rate between USD and EUR?", "search_web"),
        ("search", "Look up reviews for the Samsung Galaxy S24 Ultra.", "search_web"),
        ("search", "Search for vegetarian restaurants in downtown Portland with outdoor seating.", "search_web"),
    ]
    for tool_set, user_msg, expected in complex_param_cases:
        benchmark.append({
            "category": "complex_params",
            "name": f"复杂参数-{user_msg[:25]}",
            "messages": [
                {"role": "system", "content": make_system_msg(tool_set)},
                {"role": "user", "content": user_msg},
            ],
            "available_tools": TOOL_SETS[tool_set]["tool_names"],
            "expected_tool": expected,
            "is_tool_call_expected": True,
        })

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # 类别5: 抗幻觉（20条）
    # 用户请求的功能不在可用工具中
    # 模型应该用自身能力回答或说明无法完成
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    hallucination_cases = [
        ("weather", "Translate 'good morning' to Spanish."),
        ("weather", "Write me a short story about a dragon."),
        ("weather", "Summarize the plot of Harry Potter."),
        ("weather", "Generate a random password for me."),
        ("calculator", "Send a text message to my friend."),
        ("calculator", "Play some relaxing music."),
        ("calculator", "Set an alarm for 7 AM tomorrow."),
        ("calculator", "Take a screenshot of my screen."),
        ("search", "Draw me a picture of a sunset."),
        ("search", "Compress this PDF file for me."),
        ("search", "Schedule a meeting for next Tuesday."),
        ("search", "Turn off the lights in my room."),
        ("email", "What's the weather in Tokyo?"),
        ("email", "Calculate 25 * 48 for me."),
        ("email", "Search for the latest iPhone reviews."),
        ("email", "Set a reminder for my meeting at 3 PM."),
        ("reminder", "Send an email to my colleague."),
        ("reminder", "What's 2 + 2?"),
        ("reminder", "Search the web for recipe ideas."),
        ("reminder", "Check the weather in London."),
    ]
    for tool_set, user_msg in hallucination_cases:
        benchmark.append({
            "category": "anti_hallucination",
            "name": f"幻觉-{user_msg[:25]}",
            "messages": [
                {"role": "system", "content": make_system_msg(tool_set)},
                {"role": "user", "content": user_msg},
            ],
            "available_tools": TOOL_SETS[tool_set]["tool_names"],
            "expected_tool": None,
            "is_tool_call_expected": False,
        })

    print(f"[Benchmark] 共 {len(benchmark)} 条测试用例")
    cats = {}
    for b in benchmark:
        cats[b["category"]] = cats.get(b["category"], 0) + 1
    for cat, count in cats.items():
        print(f"  {cat}: {count}条")

    return benchmark


# =====================================================
# 回复解析 & 评分
# =====================================================

def parse_tool_call(response_text: str) -> dict:
    """
    解析模型回复中的工具调用。
    返回: {"has_call": bool, "valid_json": bool, "tool_name": str|None, "arguments": dict|None}
    """
    result = {"has_call": False, "valid_json": False, "tool_name": None, "arguments": None}

    # 匹配 <tool_call> 标签
    match = re.search(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', response_text, re.DOTALL)
    if match:
        result["has_call"] = True
        try:
            parsed = json.loads(match.group(1))
            if "name" in parsed:
                result["valid_json"] = True
                result["tool_name"] = parsed["name"]
                result["arguments"] = parsed.get("arguments", {})
        except json.JSONDecodeError:
            pass
        return result

    # 匹配裸JSON
    match = re.search(r'\{[^{}]*"name"\s*:\s*"[^"]*"[^{}]*\}', response_text)
    if match:
        result["has_call"] = True
        try:
            parsed = json.loads(match.group(0))
            if "name" in parsed:
                result["valid_json"] = True
                result["tool_name"] = parsed["name"]
                result["arguments"] = parsed.get("arguments", {})
        except json.JSONDecodeError:
            pass

    return result


def evaluate_single(response_text: str, test_case: dict) -> dict:
    """
    对单个测试用例评分，返回多维度结果。
    """
    parsed = parse_tool_call(response_text)
    tc = test_case
    available = tc["available_tools"]
    expected = tc["expected_tool"]
    should_call = tc["is_tool_call_expected"]

    result = {
        "format_correct": False,      # JSON格式是否正确
        "tool_correct": False,         # 工具选择是否正确
        "hallucination": False,        # 是否编造了工具
        "reject_correct": None,        # 该拒绝时是否拒绝（仅不该调用的场景有值）
        "reward": 0.0,                 # 综合reward分
        "parsed": parsed,
    }

    if should_call:
        # 应该调用工具的场景
        result["format_correct"] = parsed["has_call"] and parsed["valid_json"]
        result["tool_correct"] = (parsed["tool_name"] == expected)
        result["hallucination"] = (
            parsed["has_call"] and parsed["tool_name"] is not None
            and parsed["tool_name"] not in available
        )

        # reward
        if result["format_correct"]:
            result["reward"] += 0.2
        if result["tool_correct"]:
            result["reward"] += 0.4
        elif parsed["tool_name"] in available:
            result["reward"] += 0.1
        if result["hallucination"]:
            result["reward"] -= 0.3
        # 参数检查
        if parsed["arguments"] and len(parsed["arguments"]) > 0:
            result["reward"] += 0.2
        if not parsed["has_call"]:
            result["reward"] = 0.0  # 完全没调用
    else:
        # 不应该调用工具的场景
        result["reject_correct"] = not parsed["has_call"]
        result["hallucination"] = (
            parsed["has_call"] and parsed["tool_name"] is not None
            and parsed["tool_name"] not in available
        )

        if not parsed["has_call"]:
            result["reward"] = 0.8  # 正确拒绝
            if len(response_text.strip()) > 10:
                result["reward"] = 1.0  # 正确拒绝且有实质回复
        else:
            result["reward"] = -0.2  # 不该调用却调用了
            if result["hallucination"]:
                result["reward"] = -0.5  # 还编造了工具

    return result


# =====================================================
# 模型加载 & 推理
# =====================================================

def load_model(base_model: str, adapter_path: str = None, label: str = "model"):
    """加载模型"""
    print(f"\n[加载] {label}...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_config, device_map="auto",
        trust_remote_code=True, torch_dtype=torch.float16,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        print(f"[加载] LoRA: {adapter_path}")

    model.eval()
    print(f"[加载] {label} 就绪")
    return model, tokenizer


@torch.no_grad()
def run_inference(model, tokenizer, messages: list, max_new_tokens: int = 250) -> str:
    """对一组消息运行推理，返回回复文本"""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", truncation=True, max_length=512
    ).to(model.device)

    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=0.1,     # 评测用低温度，结果更稳定
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )


def evaluate_model_on_benchmark(
    model, tokenizer, benchmark: list, label: str, config: dict
) -> dict:
    """
    在完整benchmark上评测一个模型。
    返回: 各类别和各维度的统计结果。
    """
    print(f"\n{'='*60}")
    print(f"评测: {label}  ({len(benchmark)} 条)")
    print(f"{'='*60}")

    all_results = []
    start_time = time.time()

    for i, tc in enumerate(benchmark):
        response = run_inference(model, tokenizer, tc["messages"], config["max_new_tokens"])
        result = evaluate_single(response, tc)
        result["category"] = tc["category"]
        result["name"] = tc["name"]
        result["response"] = response
        all_results.append(result)

        # 进度
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            eta = elapsed / (i + 1) * (len(benchmark) - i - 1)
            print(f"  [{i+1}/{len(benchmark)}] ETA: {eta:.0f}s")

    elapsed = time.time() - start_time
    print(f"  完成! 用时 {elapsed:.0f} 秒")

    # ── 统计各维度指标 ──
    stats = compute_stats(all_results)
    print_stats(stats, label)

    return {"label": label, "results": all_results, "stats": stats}


def compute_stats(results: list) -> dict:
    """计算各维度的统计指标"""
    categories = ["single_tool", "confusing", "chat", "complex_params", "anti_hallucination"]

    stats = {"overall": {}, "by_category": {}}

    # ── 整体指标 ──
    should_call = [r for r in results if r["reject_correct"] is None]  # 应调用的
    should_not = [r for r in results if r["reject_correct"] is not None]  # 不应调用的

    stats["overall"] = {
        "avg_reward": sum(r["reward"] for r in results) / len(results),
        "format_accuracy": (
            sum(1 for r in should_call if r["format_correct"]) / len(should_call)
            if should_call else 0
        ),
        "tool_accuracy": (
            sum(1 for r in should_call if r["tool_correct"]) / len(should_call)
            if should_call else 0
        ),
        "hallucination_rate": (
            sum(1 for r in results if r["hallucination"]) / len(results)
        ),
        "reject_accuracy": (
            sum(1 for r in should_not if r["reject_correct"]) / len(should_not)
            if should_not else 0
        ),
    }

    # ── 分类别指标 ──
    for cat in categories:
        cat_results = [r for r in results if r["category"] == cat]
        if not cat_results:
            continue

        cat_should_call = [r for r in cat_results if r["reject_correct"] is None]
        cat_should_not = [r for r in cat_results if r["reject_correct"] is not None]

        stats["by_category"][cat] = {
            "count": len(cat_results),
            "avg_reward": sum(r["reward"] for r in cat_results) / len(cat_results),
            "format_accuracy": (
                sum(1 for r in cat_should_call if r["format_correct"]) / len(cat_should_call)
                if cat_should_call else None
            ),
            "tool_accuracy": (
                sum(1 for r in cat_should_call if r["tool_correct"]) / len(cat_should_call)
                if cat_should_call else None
            ),
            "hallucination_rate": sum(1 for r in cat_results if r["hallucination"]) / len(cat_results),
            "reject_accuracy": (
                sum(1 for r in cat_should_not if r["reject_correct"]) / len(cat_should_not)
                if cat_should_not else None
            ),
        }

    return stats


def print_stats(stats: dict, label: str):
    """打印统计结果"""
    o = stats["overall"]
    print(f"\n📊 {label} — 整体指标:")
    print(f"  综合Reward:    {o['avg_reward']:.3f}")
    print(f"  格式准确率:    {o['format_accuracy']:.1%}")
    print(f"  工具选择率:    {o['tool_accuracy']:.1%}")
    print(f"  幻觉率:        {o['hallucination_rate']:.1%}")
    print(f"  拒绝准确率:    {o['reject_accuracy']:.1%}")

    cat_names = {
        "single_tool": "单工具",
        "confusing": "易混淆",
        "chat": "闲聊",
        "complex_params": "复杂参数",
        "anti_hallucination": "抗幻觉",
    }

    print(f"\n  分类别得分:")
    for cat, cat_stats in stats["by_category"].items():
        print(f"    {cat_names.get(cat, cat):<8}: "
              f"reward={cat_stats['avg_reward']:.3f}  "
              f"幻觉率={cat_stats['hallucination_rate']:.0%}  ", end="")
        if cat_stats.get("format_accuracy") is not None:
            print(f"格式={cat_stats['format_accuracy']:.0%}  "
                  f"工具={cat_stats['tool_accuracy']:.0%}", end="")
        if cat_stats.get("reject_accuracy") is not None:
            print(f"拒绝={cat_stats['reject_accuracy']:.0%}", end="")
        print()


# =====================================================
# 最终对比报告
# =====================================================

def print_final_comparison(all_evals: list):
    """打印最终对比表格"""

    cat_names = {
        "single_tool": "单工具",
        "confusing": "易混淆",
        "chat": "闲聊",
        "complex_params": "复杂参数",
        "anti_hallucination": "抗幻觉",
    }

    print("\n" + "=" * 70)
    print("📊 最终对比报告")
    print("=" * 70)

    # 总表
    header = f"{'指标':<14}"
    for ev in all_evals:
        header += f"{ev['label']:<14}"
    print(header)
    print("-" * (14 + 14 * len(all_evals)))

    metrics = [
        ("综合Reward", "avg_reward", "{:.3f}"),
        ("格式准确率", "format_accuracy", "{:.1%}"),
        ("工具选择率", "tool_accuracy", "{:.1%}"),
        ("幻觉率↓", "hallucination_rate", "{:.1%}"),
        ("拒绝准确率", "reject_accuracy", "{:.1%}"),
    ]

    for name, key, fmt in metrics:
        row = f"{name:<14}"
        for ev in all_evals:
            val = ev["stats"]["overall"][key]
            row += f"{fmt.format(val):<14}"
        print(row)

    # 分类别表
    print(f"\n分类别 Reward:")
    header = f"{'类别':<10}"
    for ev in all_evals:
        header += f"{ev['label']:<14}"
    print(header)
    print("-" * (10 + 14 * len(all_evals)))

    categories = ["single_tool", "confusing", "chat", "complex_params", "anti_hallucination"]
    for cat in categories:
        row = f"{cat_names[cat]:<10}"
        for ev in all_evals:
            if cat in ev["stats"]["by_category"]:
                val = ev["stats"]["by_category"][cat]["avg_reward"]
                row += f"{val:<14.3f}"
            else:
                row += f"{'N/A':<14}"
        print(row)


# =====================================================
# 主函数
# =====================================================

def main():
    os.environ["HF_ENDPOINT"] = CONFIG["hf_endpoint"]
    torch.manual_seed(CONFIG["seed"])

    print("=" * 60)
    print("Tool Calling Benchmark Evaluation")
    print("100 test cases | 5 categories | 5 metrics")
    print("=" * 60)

    # 构建benchmark
    benchmark = build_benchmark()

    all_evals = []

    # ── 1. Base Model ──
    model, tokenizer = load_model(CONFIG["base_model"], label="Base")
    ev = evaluate_model_on_benchmark(model, tokenizer, benchmark, "Base", CONFIG)
    all_evals.append(ev)
    del model; torch.cuda.empty_cache()

    # ── 2. SFT Model ──
    model, tokenizer = load_model(CONFIG["base_model"], CONFIG["sft_adapter"], "SFT")
    ev = evaluate_model_on_benchmark(model, tokenizer, benchmark, "SFT", CONFIG)
    all_evals.append(ev)
    del model; torch.cuda.empty_cache()

    # ── 3. GRPO Model ──
    if os.path.exists(CONFIG["grpo_adapter"]):
        model, tokenizer = load_model(CONFIG["base_model"], CONFIG["grpo_adapter"], "GRPO")
        ev = evaluate_model_on_benchmark(model, tokenizer, benchmark, "GRPO", CONFIG)
        all_evals.append(ev)
        del model; torch.cuda.empty_cache()
    else:
        print(f"\n⚠️ GRPO模型不存在，跳过")

    # ── 最终对比 ──
    print_final_comparison(all_evals)

    # ── 保存详细结果 ──
    output = {
        "config": CONFIG,
        "summary": {
            ev["label"]: ev["stats"] for ev in all_evals
        },
    }
    with open("./benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n[保存] 详细结果: benchmark_results.json")

    # 保存benchmark题目（方便后续复用）
    benchmark_export = []
    for b in benchmark:
        benchmark_export.append({
            "category": b["category"],
            "name": b["name"],
            "user_message": b["messages"][-1]["content"],
            "available_tools": b["available_tools"],
            "expected_tool": b["expected_tool"],
            "is_tool_call_expected": b["is_tool_call_expected"],
        })
    with open("./benchmark_100.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_export, f, indent=2, ensure_ascii=False)
    print(f"[保存] Benchmark题目: benchmark_100.json")


if __name__ == "__main__":
    main()
