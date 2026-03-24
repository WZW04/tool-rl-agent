"""
04_sft_training.py (标准QLoRA版)
==================================
用QLoRA对Qwen2.5-3B-Instruct做SFT微调，让模型学会稳定输出tool_call格式。
不依赖unsloth，使用标准的transformers + peft + trl。

面试话术：
"我用QLoRA在16GB显存的笔记本GPU上完成了3B参数模型的SFT微调，
 使用4bit量化将显存占用从12GB降到约6GB，再通过LoRA只训练0.5%的参数，
 在2小时内完成训练。我了解unsloth等加速方案的原理（fused kernel、
 优化gradient checkpointing），但在当前环境依赖兼容性下选择了标准方案。"

运行方式：
  conda activate tool-rl
  python 04_sft_training.py

预计耗时：2-3小时（RTX 3080 Ti Laptop 16GB）
"""

import os
import json
import torch
from datetime import datetime

# ============================================================
# 0. 环境配置
# ============================================================
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["WANDB_MODE"] = "disabled"

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset

print("=" * 60)
print(f"SFT训练开始 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 60)


# ============================================================
# 1. 加载4bit量化模型
# ============================================================
print("\n📦 加载模型和分词器...")

model_name = "Qwen/Qwen2.5-3B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True,
    padding_side="right",
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    torch_dtype=torch.float16,
)

model.config.use_cache = False

print(f"✅ 模型加载完成")
print(f"  模型参数量: {model.num_parameters():,}")
print(f"  GPU显存占用: {torch.cuda.memory_allocated()/1024**3:.1f} GB")


# ============================================================
# 2. 配置LoRA
# ============================================================
print("\n🔧 配置LoRA...")

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj", "k_proj", "v_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
)

model = get_peft_model(model, lora_config)

trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"✅ LoRA配置完成")
print(f"  可训练参数: {trainable_params:,} ({trainable_params/total_params*100:.2f}%)")
print(f"  总参数:     {total_params:,}")
print(f"  GPU显存占用: {torch.cuda.memory_allocated()/1024**3:.1f} GB")


# ============================================================
# 3. 加载数据 + 4. 格式化（合并为一步）
# ============================================================
# 为什么合并？
# pyarrow处理不了messages里的混合类型（有些消息有tool_calls，有些没有）
# 解决方案：读取JSONL时直接用chat template转成纯文本，
# 存进Dataset的只有一个"text"字段（纯字符串），pyarrow不会报错。
# 这也是实际工作中常见的做法——尽早把数据转成模型需要的最终格式。

print("\n📊 加载并格式化训练数据...")

def load_and_format_jsonl(filepath):
    """读取JSONL文件，直接转成纯文本Dataset"""
    texts = []
    skipped = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                messages = item["messages"]
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
                texts.append({"text": text})
            except Exception as e:
                skipped += 1
                continue
    if skipped > 0:
        print(f"  ⚠️ 跳过 {skipped} 条格式化失败的数据")
    from datasets import Dataset
    return Dataset.from_list(texts)

train_dataset_formatted = load_and_format_jsonl("data_train.jsonl")
val_dataset_formatted = load_and_format_jsonl("data_val.jsonl")

print(f"✅ 数据加载完成")
print(f"  训练集: {len(train_dataset_formatted)} 条")
print(f"  验证集: {len(val_dataset_formatted)} 条")
print(f"\n--- 格式化后的样本示例（前500字符）---")
print(train_dataset_formatted[0]["text"][:500])
print("...")


# ============================================================
# 5. 训练配置
# ============================================================
print("\n⚙️  配置训练参数...")

max_seq_length = 1024
output_dir = "./sft_output"

training_args = SFTConfig(
    output_dir=output_dir,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    eval_strategy="steps",
    eval_steps=50,
    per_device_eval_batch_size=2,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    gradient_checkpointing=True,
    fp16=True,
    bf16=False,
    save_strategy="steps",
    save_steps=100,
    save_total_limit=3,
    logging_steps=10,
    report_to="none",
    optim="paged_adamw_8bit",
    seed=42,
)


# ============================================================
# 6. 开始训练
# ============================================================
print("\n" + "=" * 60)
print("🚀 开始训练!")
print("=" * 60)

effective_batch = training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps
total_steps = len(train_dataset_formatted) // effective_batch * int(training_args.num_train_epochs)

print(f"  训练集大小: {len(train_dataset_formatted)}")
print(f"  验证集大小: {len(val_dataset_formatted)}")
print(f"  有效Batch size: {effective_batch}")
print(f"  总步数约: {total_steps}")
print(f"  预计耗时: 2-3小时")
print(f"  当前GPU显存: {torch.cuda.memory_allocated()/1024**3:.1f} GB")
print()

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_formatted,
    eval_dataset=val_dataset_formatted,
    processing_class=tokenizer,
)

train_result = trainer.train()

print("\n" + "=" * 60)
print("✅ 训练完成!")
print("=" * 60)
print(f"  总训练时间: {train_result.metrics.get('train_runtime', 0)/60:.1f} 分钟")
print(f"  最终训练loss: {train_result.metrics.get('train_loss', 'N/A')}")
print(f"  训练samples/秒: {train_result.metrics.get('train_samples_per_second', 'N/A')}")


# ============================================================
# 7. 保存模型
# ============================================================
print("\n💾 保存模型...")

final_model_path = "./sft_model"
trainer.save_model(final_model_path)
tokenizer.save_pretrained(final_model_path)

print(f"✅ LoRA权重已保存到: {final_model_path}")

import glob
saved_files = glob.glob(f"{final_model_path}/*")
for f in saved_files:
    size_mb = os.path.getsize(f) / 1024 / 1024
    print(f"  {os.path.basename(f)}: {size_mb:.1f} MB")


# ============================================================
# 8. 快速验证
# ============================================================
print("\n" + "=" * 60)
print("🧪 快速验证：用SFT模型跑推理")
print("=" * 60)

test_messages = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant with access to the following tools. "
            "Use them when needed.\n\n"
            "Available tools:\n"
            '[{"name": "get_weather", "description": "Get weather info for a city", '
            '"parameters": {"type": "object", "properties": {"city": {"type": "string"}}, '
            '"required": ["city"]}}]'
        )
    },
    {
        "role": "user",
        "content": "What's the weather like in Tokyo?"
    }
]

input_text = tokenizer.apply_chat_template(
    test_messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.1,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=False
)

print(f"\n测试问题: What's the weather like in Tokyo?")
print(f"模型回复:\n{response}")

if "tool_call" in response.lower() or "get_weather" in response:
    print("\n✅ 检测到工具调用格式——SFT训练成功!")
else:
    print("\n⚠️  未检测到工具调用格式——可能需要检查")

print(f"\n📁 模型保存在: {final_model_path}")
print(f"🔜 下一步: 运行 05_grpo_training.py 进行GRPO强化学习训练")