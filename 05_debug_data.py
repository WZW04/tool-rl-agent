"""
05_debug_data.py — 诊断 data_train.jsonl 的格式
看看assistant回复到底长什么样，以便修复GRPO数据解析
"""
import json

with open("data_train.jsonl", "r", encoding="utf-8") as f:
    lines = f.readlines()

print(f"总行数: {len(lines)}")
print()

# 看前10条数据的结构
tool_call_count = 0
for i, line in enumerate(lines[:20]):
    data = json.loads(line.strip())
    messages = data.get("messages", [])
    
    print(f"=== 第 {i+1} 条 ===")
    for msg in messages:
        role = msg["role"]
        content = msg["content"][:200]  # 只看前200字符
        print(f"  [{role}]: {content}")
    print()
    
    # 检查assistant消息
    for msg in messages:
        if msg["role"] == "assistant":
            c = msg["content"]
            if "<tool_call>" in c or "function_call" in c or '"name"' in c:
                tool_call_count += 1
                print(f"  → 检测到工具调用!")
            break
    print()

# 统计所有数据的assistant回复模式
print("=" * 60)
print("统计所有数据的 assistant 回复模式:")
print("=" * 60)

patterns = {
    "has_tool_call_tag": 0,
    "has_function_call": 0,
    "has_name_field": 0,
    "has_tool_calls_field": 0,
    "plain_text": 0,
}

# 收集几个工具调用的assistant回复样例
tool_examples = []

for line in lines:
    data = json.loads(line.strip())
    messages = data.get("messages", [])
    
    for msg in messages:
        if msg["role"] == "assistant":
            c = msg["content"]
            if "<tool_call>" in c:
                patterns["has_tool_call_tag"] += 1
                if len(tool_examples) < 3:
                    tool_examples.append(c[:300])
            elif "function_call" in c:
                patterns["has_function_call"] += 1
                if len(tool_examples) < 3:
                    tool_examples.append(c[:300])
            elif '"name"' in c:
                patterns["has_name_field"] += 1
                if len(tool_examples) < 3:
                    tool_examples.append(c[:300])
            elif "tool_calls" in c:
                patterns["has_tool_calls_field"] += 1
            else:
                patterns["plain_text"] += 1
            break  # 只看第一个assistant消息

for k, v in patterns.items():
    print(f"  {k}: {v}")

print(f"\n工具调用样例 (前3个):")
for i, ex in enumerate(tool_examples):
    print(f"\n--- 样例 {i+1} ---")
    print(ex)
