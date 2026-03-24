"""
04b_sft_verify.py
=================
正确加载SFT训练好的LoRA权重，测试模型推理。

为什么需要单独的验证脚本？
训练脚本里的快速验证有个问题：
- 训练时开了gradient_checkpointing，它和推理时的KV cache冲突
- 导致模型生成时陷入重复循环
- 正确做法是：重新加载模型 → 合并LoRA → 关掉训练相关设置 → 再推理
"""

import os
import torch

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

print("=" * 60)
print("加载SFT模型进行验证")
print("=" * 60)

model_name = "Qwen/Qwen2.5-3B-Instruct"
lora_path = "./sft_model"

# 1. 加载base模型（4bit量化）
print("\n📦 加载base模型...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 2. 加载LoRA权重并合并到base模型上
print("🔧 加载LoRA权重...")
model = PeftModel.from_pretrained(model, lora_path)

# 关键：确保推理模式正确
model.config.use_cache = True  # 推理时要开KV cache
model.eval()  # 切换到评估模式（关掉dropout等）

print(f"✅ 模型加载完成")
print(f"  GPU显存: {torch.cuda.memory_allocated()/1024**3:.1f} GB")

# 3. 测试用例
test_cases = [
    {
        "name": "应该调工具：查天气",
        "tools": [
            {"name": "get_weather", "description": "Get weather info for a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
        ],
        "question": "What's the weather like in Tokyo?"
    },
    {
        "name": "应该调工具：算数学",
        "tools": [
            {"name": "calculator", "description": "Calculate a math expression",
             "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}
        ],
        "question": "What is 15% of 230?"
    },
    {
        "name": "不应该调工具：闲聊",
        "tools": [
            {"name": "get_weather", "description": "Get weather info for a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
        ],
        "question": "Hi! How are you doing today?"
    },
    {
        "name": "不应该调工具：工具无关的问题",
        "tools": [
            {"name": "get_weather", "description": "Get weather info for a city",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
        ],
        "question": "Can you write me a poem about the ocean?"
    },
]

import json

print("\n" + "=" * 60)
print("开始测试")
print("=" * 60)

for i, case in enumerate(test_cases):
    print(f"\n--- 测试 {i+1}: {case['name']} ---")
    
    tools_desc = json.dumps(case["tools"], ensure_ascii=False, indent=2)
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to the following tools. "
                "Use them when needed.\n\n"
                f"Available tools:\n{tools_desc}"
            )
        },
        {
            "role": "user",
            "content": case["question"]
        }
    ]
    
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.1,
            do_sample=True,
            repetition_penalty=1.2,  # 防止重复输出
            pad_token_id=tokenizer.pad_token_id,
        )
    
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    
    print(f"  问题: {case['question']}")
    print(f"  回复: {response[:300]}")
    
    # 简单判断
    has_tool_call = "tool_call" in response.lower() or any(
        t["name"] in response for t in case["tools"]
    )
    should_call = "应该调工具" in case["name"]
    
    if has_tool_call == should_call:
        print(f"  ✅ 判断正确")
    else:
        print(f"  ⚠️  判断可能有误（预期{'调用' if should_call else '不调用'}工具）")

print("\n" + "=" * 60)
print("验证完成！")
print("=" * 60)