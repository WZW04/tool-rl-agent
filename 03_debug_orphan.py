"""
03_debug_orphan.py
==================
诊断脚本：找出被判定为 orphan_tool_response 的数据，
看看 assistant 的原始文本到底长什么样。
这样我们才能知道漏掉了哪些 function call 格式变体。
"""

import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from datasets import load_dataset
import re
from collections import Counter

dataset = load_dataset(
    "glaiveai/glaive-function-calling-v2",
    split="train[:5000]"
)

# 找出所有包含 "FUNCTION RESPONSE:" 的样本
# 然后看看这些样本里 ASSISTANT 的回复是什么格式
function_call_patterns = Counter()  # 统计各种格式出现的次数
sample_examples = {}  # 每种格式保存一个例子

for i, sample in enumerate(dataset):
    chat = sample["chat"]
    
    # 如果这条数据包含 FUNCTION RESPONSE，说明确实有工具调用
    if "FUNCTION RESPONSE:" not in chat:
        continue
    
    # 找到 FUNCTION RESPONSE 前面的 ASSISTANT 回复
    # 看看它到底是什么格式
    parts = re.split(r'(USER:|ASSISTANT:|FUNCTION RESPONSE:)', chat)
    
    for j in range(len(parts) - 2):
        if parts[j].strip() == "ASSISTANT:":
            assistant_text = parts[j + 1].strip().replace("<|endoftext|>", "").strip()
            # 如果下一个标签是 FUNCTION RESPONSE，
            # 说明这个 assistant 回复应该是工具调用
            if j + 2 < len(parts) and parts[j + 2].strip() == "FUNCTION RESPONSE:":
                # 提取前50个字符作为"格式指纹"
                prefix = assistant_text[:80]
                
                # 分类：看看是什么开头
                if "<functioncall>" in assistant_text.lower():
                    pattern = "<functioncall>"
                elif "<tool_call>" in assistant_text.lower():
                    pattern = "<tool_call>"
                elif "functioncall" in assistant_text.lower():
                    pattern = "含functioncall(无尖括号)"
                elif assistant_text.strip().startswith("{"):
                    pattern = "直接JSON(花括号开头)"
                elif "function" in assistant_text.lower():
                    pattern = "含function关键词"
                else:
                    pattern = f"其他: {prefix[:50]}"
                
                function_call_patterns[pattern] += 1
                if pattern not in sample_examples:
                    sample_examples[pattern] = assistant_text[:300]

print("=" * 60)
print("FUNCTION RESPONSE 前面的 ASSISTANT 格式统计")
print("=" * 60)
for pattern, count in function_call_patterns.most_common():
    print(f"\n【{pattern}】出现 {count} 次")
    if pattern in sample_examples:
        print(f"  示例: {sample_examples[pattern][:200]}")