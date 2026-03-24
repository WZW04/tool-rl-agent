# 02_tool_calling.py
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import torch
import json
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# 第一部分：定义工具
# ==========================================
# 工具分两层：
# 1. "描述层"：告诉模型这个工具叫什么、能干什么、需要什么参数
#    → 这层是给模型看的，模型靠这个决定要不要调用
# 2. "执行层"：真正干活的Python函数
#    → 这层是给你的代码看的，模型调用时你来执行

# --- 描述层：JSON格式的工具定义 ---
# 为什么用JSON？因为这是业界标准格式，OpenAI/Anthropic都用这套
# 模型训练时见过大量这种格式，能很好地理解
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式。当用户需要进行数学计算时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，例如：'34 * 78' 或 '(100 + 50) / 3'"
                    }
                },
                "required": ["expression"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询某个城市的天气。当用户询问天气时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：'北京'、'上海'、'Tokyo'"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "查询两种货币之间的汇率。当用户询问汇率或货币换算时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "from_currency": {
                        "type": "string",
                        "description": "源货币代码，例如：'USD'、'CNY'、'JPY'"
                    },
                    "to_currency": {
                        "type": "string",
                        "description": "目标货币代码，例如：'USD'、'CNY'、'JPY'"
                    }
                },
                "required": ["from_currency", "to_currency"]
            }
        }
    }
]

# --- 执行层：真正干活的Python函数 ---
# 注意：天气和汇率我们先用"模拟数据"
# 为什么？因为真实API需要注册key，会分散注意力
# 后面第三周再换成真实API

def calculator(expression: str) -> str:
    """真正执行计算"""
    try:
        # eval()直接执行Python数学表达式
        # 为什么用eval？简单直接，足够演示用
        # 生产环境要用更安全的数学解析库，但现在不用担心
        result = eval(expression)
        return f"计算结果：{expression} = {result}"
    except Exception as e:
        return f"计算错误：{str(e)}"

def get_weather(city: str) -> str:
    """模拟查询天气（假数据）"""
    # 模拟数据：真实项目换成 OpenWeatherMap API
    weather_data = {
        "北京": "晴天，气温 12°C，湿度 30%",
        "上海": "多云，气温 18°C，湿度 65%",
        "Tokyo": "小雨，气温 15°C，湿度 80%",
        "深圳": "晴天，气温 25°C，湿度 70%",
    }
    return weather_data.get(city, f"{city}：晴天，气温 20°C，湿度 50%（模拟数据）")

def get_exchange_rate(from_currency: str, to_currency: str) -> str:
    """模拟查询汇率（假数据）"""
    rates = {
        ("USD", "CNY"): 7.24,
        ("CNY", "USD"): 0.138,
        ("USD", "JPY"): 149.5,
        ("JPY", "USD"): 0.0067,
        ("CNY", "JPY"): 20.6,
        ("JPY", "CNY"): 0.049,
    }
    rate = rates.get((from_currency.upper(), to_currency.upper()))
    if rate:
        return f"汇率：1 {from_currency} = {rate} {to_currency}（模拟数据）"
    return f"暂不支持 {from_currency} 到 {to_currency} 的汇率查询"

# 工具名 → 函数 的映射表
# 为什么要这个映射？模型输出的是字符串"calculator"
# 我们需要把字符串转成真正能调用的函数
TOOL_FUNCTIONS = {
    "calculator": calculator,
    "get_weather": get_weather,
    "get_exchange_rate": get_exchange_rate,
}

print("✅ 工具定义完成，共", len(TOOLS), "个工具")
print("工具列表：", [t["function"]["name"] for t in TOOLS])


# ==========================================
# 第二部分：加载模型
# ==========================================
print("\n正在加载模型...")
model_name = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda",
    trust_remote_code=True
)
print("模型加载完成 ✅")

# ==========================================
# 第三部分：核心函数 —— 让模型思考并决定是否调用工具
# ==========================================
def chat_with_tools(user_message: str, tools: list) -> dict:
    """
    输入用户消息，返回模型的决策：
    - 如果模型决定调用工具 → 返回 {"type": "tool_call", "tool": ..., "args": ...}
    - 如果模型直接回答    → 返回 {"type": "text", "content": ...}
    
    为什么要把返回值统一成这两种格式？
    因为调用方（后面的主循环）需要判断"模型想干什么"
    统一格式让判断逻辑更清晰，不容易出bug
    """
    
    # 构造消息，把工具列表告诉模型
    # 为什么工具放在这里而不是system prompt？
    # Qwen2.5的apply_chat_template支持直接传tools参数
    # 它会自动把工具描述格式化成模型训练时见过的标准格式
    # 比我们手写system prompt更准确
    messages = [
        {"role": "user", "content": user_message}
    ]
    
    # apply_chat_template + tools参数
    # 模型训练时就是用这种方式接收工具定义的
    # 所以用标准方式传入，模型理解得最好
    text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True
    )
    
    # 打印实际输入，让你看清楚模型到底收到了什么
    print("\n" + "="*50)
    print("📨 实际发给模型的内容（前500字）：")
    print(text[:500] + "...")
    print("="*50)
    
    # 生成回复
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
        )
    
    # 解码，只取新生成的部分
    new_tokens = outputs[0][len(inputs.input_ids[0]):]
    response_text = tokenizer.decode(new_tokens, skip_special_tokens=False)
    
    print("\n🤖 模型原始输出：")
    print(response_text)
    
    # ==========================================
    # 第三部分核心：解析模型输出
    # ==========================================
    # Qwen2.5调用工具时，输出格式是这样的：
    # <tool_call>
    # {"name": "calculator", "arguments": {"expression": "34 * 78"}}
    # </tool_call>
    #
    # 我们需要检测这个标记，提取JSON，转成Python字典
    
    if "<tool_call>" in response_text:
        # 找到tool_call标签之间的内容
        start = response_text.find("<tool_call>") + len("<tool_call>")
        end = response_text.find("</tool_call>")
        tool_call_str = response_text[start:end].strip()
        
        try:
            tool_call = json.loads(tool_call_str)
            return {
                "type": "tool_call",
                "tool": tool_call["name"],
                "args": tool_call["arguments"]
            }
        except json.JSONDecodeError:
            # JSON解析失败，当作普通文本处理
            return {"type": "text", "content": response_text}
    else:
        # 没有工具调用标记，模型直接回答了
        clean_response = response_text.replace("<|im_end|>", "").strip()
        return {"type": "text", "content": clean_response}


# ==========================================
# 第四部分：执行工具
# ==========================================
def execute_tool(tool_name: str, args: dict) -> str:
    """
    根据模型的决策，真正执行工具函数
    
    为什么单独抽一个函数？
    因为"决定调用什么"和"真正去调用"是两件事
    分开写，逻辑更清晰，出错也好排查
    """
    if tool_name not in TOOL_FUNCTIONS:
        return f"错误：未知工具 '{tool_name}'"
    
    func = TOOL_FUNCTIONS[tool_name]
    result = func(**args)  # **args把字典展开成关键字参数
    return result


# ==========================================
# 第五部分：主循环，跑通完整流程
# ==========================================
test_questions = [
    "34 乘以 78 等于多少？",
    "东京今天天气怎么样？",
    "1美元等于多少人民币？",
    "你好，今天是个好天气！",  # 这条不需要工具，看模型会不会乱调用
]

for question in test_questions:
    print(f"\n{'🔵'*20}")
    print(f"👤 用户：{question}")
    
    # Step 1: 让模型决策
    decision = chat_with_tools(question, TOOLS)
    
    if decision["type"] == "tool_call":
        print(f"\n🔧 模型决定调用工具：{decision['tool']}")
        print(f"   参数：{decision['args']}")
        
        # Step 2: 真正执行工具
        tool_result = execute_tool(decision["tool"], decision["args"])
        print(f"   工具返回：{tool_result}")
        
        # Step 3: 把工具结果告诉模型，让它生成最终回复
        # 为什么还要第三步？因为模型看到工具结果后
        # 才能组织成自然语言告诉用户
        final_messages = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": f"<tool_call>\n{{\"name\": \"{decision['tool']}\", \"arguments\": {json.dumps(decision['args'], ensure_ascii=False)}}}\n</tool_call>"},
            {"role": "tool", "content": tool_result, "name": decision["tool"]},
        ]
        final_text = tokenizer.apply_chat_template(
            final_messages,
            tools=TOOLS,
            tokenize=False,
            add_generation_prompt=True
        )
        final_inputs = tokenizer([final_text], return_tensors="pt").to("cuda")
        with torch.no_grad():
            final_outputs = model.generate(**final_inputs, max_new_tokens=200)
        final_new = final_outputs[0][len(final_inputs.input_ids[0]):]
        final_response = tokenizer.decode(final_new, skip_special_tokens=True)
        print(f"\n💬 最终回复：{final_response}")
        
    else:
        print(f"\n💬 模型直接回答：{decision['content']}")