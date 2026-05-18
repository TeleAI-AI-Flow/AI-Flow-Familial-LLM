# AI-Flow-Familial-LLM (Familial-LLM)

English | [Simplified Chinese](README.md)

## Introduction

**Familial-LLM (AI-Flow-Familial-LLM)** is developed by the AI Flow team at the Institute of Artificial Intelligence (TeleAI), China Telecom. It is a **familial model** designed for the next-generation device-edge-cloud model-serving architecture. Built on Qwen3-14B, Familial-LLM introduces a new "Train Once, Deploy Many" paradigm. Its core design shares backbone parameters across three nested branches: 1.7B for devices, 8B for edge servers, and 14B for cloud servers. A dynamic early-exit mechanism enables adaptive inference across different compute environments.

For device-side deployment, the model introduces DaE (Decompose after Expansion), combined with Stable Block Expansion (SBE) and SVD-based post-training compression. This design reduces incremental parameters by 40% while significantly improving the reasoning capability of the smaller branch, enabling efficient device-edge-cloud collaboration and high-performance edge intelligence.

## Familial-LLM

To further advance the next-generation device-edge-cloud collaborative computing paradigm and provide the community with an efficient familial model architecture, we open-source Familial-LLM (AI-Flow-Familial-LLM). Familial-LLM was released on February 14, 2026 and is built on Qwen3-14B. Its largest branch contains 14B parameters, while early-exit branches provide equivalent model sizes of 1.7B and 8B.

* **1.7B branch**: Designed for deployment on end devices. With DaE (Decompose after Expansion) and SVD compression, it preserves dense knowledge and reasoning ability under very limited resource budgets. Its strengths are fast response and efficient deployment.
* **8B branch**: Positioned as the main model for edge servers. It performs strongly on benchmarks such as MMLU and GSM8K, offering a balance between performance and compute cost for general-purpose tasks.
* **14B branch**: The full cloud-server branch. It targets complex and advanced applications, showing strong overall advantages in logical reasoning, mathematics, and comprehensive knowledge tasks.

| Index | Early-Exit Layer | Equivalent Model Size | Branch Name | Scenario |
| :---: | :---: | :---: | :---: | :---: |
| 1 | Layer 2 | 1.7B | AI-Flow-Familial-LLM-1.7B | Fast device-side inference / simple tasks |
| 2 | Layer 21 | 8B | AI-Flow-Familial-LLM-8B | Edge computing / general balanced use |
| 3 | Layer 39 | 14B | AI-Flow-Familial-LLM-14B | Cloud-side full capability / complex problems |

### Training Process

Before training, the 14B main branch was initialized from the [Qwen3-14B-Base](https://doi.org/10.48550/arXiv.2505.09388) model pretrained by the Qwen team. For the 1.7B and 8B early-exit branches, decoder layers were initialized from the layer immediately after each early-exit position.

After initialization, we adopted **multi-branch joint pretraining** and continued pretraining on a private high-quality dataset with approximately 800B tokens, resulting in the Familial-LLM base model (Familial-LLM-Base).

Next, each branch was trained with **joint instruction-following fine-tuning** on approximately 4M high-quality instruction samples. On this basis, the 1.7B branch further introduced the DaE framework and SVD compression, and GRPO reinforcement learning was used to further enhance logical reasoning capability. The final result is Familial-LLM.

### Evaluation

Evaluations are conducted with [OpenCompass](https://github.com/open-compass/opencompass) and its official configuration files. Compared with Qwen3 baseline models, the Familial-LLM family demonstrates strong scaling efficiency and competitive performance. Across model sizes, Familial-LLM shows strong capabilities in knowledge understanding and reasoning.

* **Familial-LLM-1.7B**: A breakthrough in device-side efficiency and knowledge density. As a lightweight branch designed for mobile and edge devices, Familial-LLM-1.7B preserves notable knowledge capacity at a very small parameter scale through DaE and SVD-based post-training compression. It reaches an MMLU score of 62.77, outperforming the same-scale Qwen3-1.7B baseline by more than 23 percentage points. This makes it an efficient solution for knowledge-intensive tasks under strict memory and latency constraints.
* **Familial-LLM-8B**: A balanced edge-side model with strong overall performance. As the main edge-server branch, Familial-LLM-8B leads in general knowledge understanding with an MMLU score of 79.68, and shows strong logical reasoning with a GSM8K score of 92.19. It provides near top-tier reasoning experience with moderate compute requirements.
* **Familial-LLM-14B**: The flagship cloud-side branch. Familial-LLM-14B makes full use of the shared backbone and achieves strong results across key benchmarks. It reaches an MMLU score of 81.84, and its GSM8K score of 94.24 and Math score of 86.52 surpass Qwen3-14B. It is suitable for advanced complex problems and long-chain reasoning.

<details>
<summary>Performance Comparison: Familial-LLM vs Qwen3</summary>

| Model | MMLU | MMLU-P | CMMLU | BBH | ARC-c | Hella | IFEval | Human | Math | GSM8K | Avg. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3-1.7B | 39.31 | 39.82 | 61.61 | 35.81 | 67.12 | 54.25 | 67.65 | 62.20 | 70.32 | 75.89 | 57.40 |
| Qwen3-8B | 48.64 | 55.63 | 78.84 | 55.11 | 82.03 | 77.32 | 81.89 | 87.20 | 82.30 | 85.37 | 73.43 |
| Qwen3-14B | 60.43 | 64.11 | 82.06 | 64.70 | 81.69 | 80.80 | 85.77 | 87.80 | 84.42 | 85.90 | 77.77 |
| **Familial-LLM-1.7B** | 62.77 | 9.60 | 22.68 | 19.95 | 27.46 | 58.77 | 47.13 | 47.56 | 39.14 | 75.97 | 41.10 |
| **Familial-LLM-8B** | 79.68 | 56.12 | 74.72 | 59.38 | 82.71 | 78.19 | 73.94 | 71.95 | 72.96 | 92.19 | 74.18 |
| **Familial-LLM-14B** | 81.84 | 71.55 | 82.15 | 77.86 | 84.41 | 83.94 | 81.52 | 84.76 | 86.52 | 94.24 | 82.88 |

</details>

## Usage

Step 1. Create and activate a virtual environment.

```sh
conda create -n familial_llm python=3.12
conda activate familial_llm
```

Step 2. Clone this repository.

```sh
git clone https://github.com/TeleAI-AI-Flow/AI-Flow-Familial-LLM.git
cd AI-Flow-Familial-LLM
```

Step 3. Install from source.

Note: compiling `flash_attn` can take a long time. We recommend downloading a wheel manually from the [official flash-attention release page](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.7.4.post1) when possible.

```sh
pip install -e .
```

Step 4. Download the model weights.

```sh
git clone https://huggingface.co/TeleAI-AI-Flow/AI-Flow-Familial-LLM models/AI-Flow-Familial-LLM
```

Step 5. Run the demo.

```sh
python demo.py
```

<details>
<summary>View Demo Code</summary>

```py
import torch
from familial_llm.global_var import set_global_val
from transformers import GenerationConfig
from transformers import AutoModelForCausalLM, AutoTokenizer


model_path = f"models/AI-Flow-Familial-LLM"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, attn_implementation='flash_attention_2', torch_dtype=torch.bfloat16).to('cuda')


generation_config = GenerationConfig(
    do_sample=True,
    top_k=30,
    top_p=0.95,
    temperature=0.6,
    repetition_penalty=1.2,
    no_repeat_ngram_size=3,
    max_new_tokens=8192
)

# Input text
messages = [
    {"role": "user", "content": "Hello, please introduce yourself in one sentence."},
]

# Apply the chat template
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")

# Generate with the model
with torch.no_grad():
    # Set the early-exit point
    # - 2: first early-exit point, corresponding to about 1.7B
    # - 21: second early-exit point, corresponding to about 8B
    # - 39: third early-exit point, corresponding to about 14B
    set_global_val("early_exit_point", 39)

    output = model.generate(
        inputs["input_ids"].to('cuda'),
        generation_config=generation_config
    )

# Decode and print the result
generated_text = tokenizer.decode(output[0], skip_special_tokens=False)
print(generated_text)
```

</details>
