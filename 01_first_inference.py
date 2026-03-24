# 01_first_inference.py
# 目标：加载Qwen2.5-3B-Instruct，跑出第一个推理结果
# 这是整个项目的起点，后续SFT和GRPO都建立在这个基础上
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ===== 第一步：加载tokenizer =====
# tokenizer的作用：把人类的文字转换成模型能理解的数字序列
# 比如 "你好" → [15339, 220] 这样的token id
# 为什么要单独加载tokenizer？因为模型只认识数字，不认识文字

print("正在加载tokenizer...")
model_name = "Qwen/Qwen2.5-3B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(
    model_name,
    trust_remote_code=True  # Qwen有自定义代码，需要信任
)
print("tokenizer加载完成 ✅")

# ===== 第二步：加载模型 =====
# torch_dtype=torch.float16：用半精度浮点数，显存占用减半
# 为什么不用float32？3B模型float32需要约12GB，float16只需约6GB
# device_map="cuda"：自动把模型放到GPU上
# 为什么要放GPU？GPU有几千个核心可以并行计算，CPU只有几十个

print("正在加载模型（第一次需要下载，约6GB，请耐心等待）...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,
    device_map="cuda",
    trust_remote_code=True
)
print("模型加载完成 ✅")

# ===== 第三步：构造对话消息 =====
# Instruct模型使用"对话格式"，不是直接输入文本
# 必须告诉模型：这是system说的话，这是user说的话
# 为什么？因为训练时就是用这种格式，格式不对模型会"蒙圈"

messages = [
    {
        "role": "system",
        "content": "你是一个有用的AI助手。"
    },
    {
        "role": "user", 
        "content": "请用一句话解释什么是强化学习。"
    }
]

# ===== 第四步：用tokenizer处理消息 =====
# apply_chat_template：把上面的消息列表转成模型训练时用的标准格式
# tokenize=False先看看转成什么样的文本
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True  # 在末尾加上"模型开始回复"的标记
)
print("\n📝 实际输入给模型的文本格式：")
print(text)
print("-" * 50)

# 再转成token ids
model_inputs = tokenizer([text], return_tensors="pt").to("cuda")
# return_tensors="pt"：返回PyTorch张量
# .to("cuda")：把输入数据也放到GPU上（模型在GPU，数据也要在GPU）

# ===== 第五步：生成回复 =====
print("\n模型正在思考...")
with torch.no_grad():  # 推理时不需要计算梯度，节省显存
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=200,   # 最多生成200个token
        temperature=0.7,      # 控制随机性，0=完全确定，1=较随机
        do_sample=True        # 启用采样，让回复更自然
    )

# ===== 第六步：解码输出 =====
# 模型输出的是数字序列，需要转回文字
# 只取新生成的部分（去掉输入的token）
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):]
response = tokenizer.decode(output_ids, skip_special_tokens=True)

print("\n🤖 模型回复：")
print(response)

# ===== 第七步：查看显存使用 =====
# 养成习惯：每次跑完看看显存用了多少
# 这样后面加LoRA/做训练时知道还有多少余量
memory_used = torch.cuda.memory_allocated() / 1024**3
memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
print(f"\n📊 显存使用：{memory_used:.1f}GB / {memory_total:.1f}GB")