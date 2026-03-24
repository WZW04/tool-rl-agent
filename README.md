# Teaching LLMs to Use Tools via Reinforcement Learning

**A GRPO Approach on Qwen2.5-3B-Instruct**

> Train a small language model to master tool calling through reinforcement learning, using Group Relative Policy Optimization (GRPO) on consumer hardware (RTX 3080 Ti, 16GB VRAM).

## Highlights

- **Full GRPO implementation from scratch** — no dependency on TRL's GRPOTrainer or vLLM
- **Multi-dimensional reward function** — format correctness, tool selection, hallucination penalty, response quality
- **100-case evaluation benchmark** — 5 categories, 5 metrics, systematic comparison across 3 model stages
- **Memory-efficient training** — LoRA weight hot-swapping for reference model, batch generation, all within 16GB VRAM
- **Reproducible pipeline** — from data preparation to SFT to GRPO to evaluation

## Results

| Metric | Base | SFT | GRPO |
|--------|------|-----|------|
| Format Accuracy | 0% | 90% | **96%** |
| Tool Selection | 0% | 90% | **96%** |
| Confusing Cases (Reward) | 0.500 | 0.760 | **0.840** |
| Complex Params (Reward) | 0.000 | 0.680 | **0.720** |
| Hallucination Rate ↓ | 0% | 8% | 10% |

GRPO improved core tool-calling capabilities (format +6%, tool selection +6%, ambiguous handling +8%) while revealing a reward shaping tradeoff in hallucination resistance — a known challenge in RL alignment.

## Project Structure

```
tool-rl-agent/
├── 01_first_inference.py      # Week 1: Model loading & basic inference
├── 02_tool_calling.py         # Week 2: Tool calling pipeline
├── 03_data_preparation.py     # Week 3: Data cleaning & formatting (4,142 samples)
├── 04_sft_training.py         # Week 4: QLoRA supervised fine-tuning
├── 04b_sft_verify.py          # Week 4: SFT verification
├── 05_grpo_training.py        # Week 5: GRPO from scratch ⭐
├── 05b_rejection_sampling.py  # Week 5: Rejection sampling baseline
├── 06_benchmark_eval.py       # Week 6: 100-case benchmark evaluation
├── sft_model/                 # SFT LoRA weights
├── grpo_model/                # GRPO LoRA weights
├── data_train.jsonl           # Training data (4,142 samples)
├── data_val.jsonl             # Validation data (460 samples)
├── benchmark_100.json         # Evaluation benchmark
└── benchmark_results.json     # Evaluation results
```

## Method

### Training Pipeline

```
Qwen2.5-3B-Instruct (Base)
    │
    ▼  SFT (QLoRA, 3 epochs, 4142 samples)
    │  Loss: 0.4445 → learns tool-call format
    │
    ▼  GRPO (150 prompts, 2 epochs, group_size=4)
    │  Reward function: format + tool_choice + quality - hallucination
    │
    ▼  Evaluation (100 cases, 5 categories, 5 metrics)
```

### GRPO Algorithm

For each prompt:
1. Generate G=4 different responses (temperature=1.0 for diversity)
2. Score each response with the multi-dimensional reward function
3. Compute advantage: `A_i = (reward_i - mean) / std`
4. Update policy: `L = -advantage × mean(log_probs) + β × KL`

Key innovations for consumer hardware:
- **No critic model needed** — GRPO uses group statistics as baseline
- **LoRA weight hot-swapping** — reference model shares base weights, only swaps ~105MB of LoRA parameters during KL computation
- **Batch generation** — 4 responses generated in one forward pass (~3x faster than sequential)

### Reward Function

| Dimension | Range | Purpose |
|-----------|-------|---------|
| Format Score | 0 ~ 0.2 | JSON parseability of tool calls |
| Tool Choice | 0 ~ 0.3 | Correct tool selection |
| Hallucination Penalty | -0.3 ~ 0 | Penalize inventing nonexistent tools |
| Quality Score | 0 ~ 0.3 | Parameter completeness, response quality |

Design principle: **penalties > rewards** — calling a fake tool (-0.3) costs more than a perfect format (+0.2).

## Quick Start

### Requirements

- Python 3.10
- PyTorch 2.6.0 + CUDA 12.4
- GPU with ≥16GB VRAM (tested on RTX 3080 Ti)

### Installation

```bash
conda create -n tool-rl python=3.10
conda activate tool-rl

pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
pip install transformers datasets peft accelerate bitsandbytes
pip install sentencepiece einops wandb
```

### Run the Pipeline

```bash
# Step 1: Verify model loading
python 01_first_inference.py

# Step 2: Test tool calling
python 02_tool_calling.py

# Step 3: Prepare training data
python 03_data_preparation.py

# Step 4: SFT training (~4 hours)
python 04_sft_training.py
python 04b_sft_verify.py

# Step 5: GRPO training (~1 hour)
python 05_grpo_training.py

# Step 6: Evaluation
python 06_benchmark_eval.py
```

## Key Findings

**What GRPO improved:**
- Format accuracy: 90% → 96% (model generates valid JSON more consistently)
- Tool selection: 90% → 96% (better at picking the right tool)
- Ambiguous requests: +8 points (better judgment on borderline cases)
- Complex parameters: +4 points (better extraction from natural language)

**What needs improvement:**
- Anti-hallucination: reward dropped from 0.550 to 0.400
- Root cause: asymmetric reward signal — correct calls get stronger rewards than correct rejections
- Solution: increase hallucination penalty weight and oversample rejection scenarios

## Technical Challenges Solved

1. **Data format mismatch** — training data used `role="tool"` messages instead of `<tool_call>` tags; rewrote parser to detect the correct pattern
2. **Zero advantage problem** — temperature=0.7 produced identical responses; raised to 1.0 with fine-grained reward scoring
3. **VRAM optimization** — LoRA hot-swapping saved ~2GB vs loading two full models
4. **Windows compatibility** — built GRPO from scratch since TRL requires vLLM (Linux-only)

## Future Work

- Reward rebalancing: increase hallucination penalty, add explicit rejection rewards
- Scale up: WSL2/Linux + vLLM for faster generation, larger group sizes
- LLM-as-a-Judge: replace heuristic quality scores with GPT-4o/Claude evaluation
- Multi-step tool chains: sequential tool-calling scenarios

## Hardware

- GPU: NVIDIA RTX 3080 Ti Laptop (16GB VRAM)
- Training time: SFT ~4 hours, GRPO ~1 hour
- Evaluation: ~30 minutes for 100 cases × 3 models

## License

MIT
