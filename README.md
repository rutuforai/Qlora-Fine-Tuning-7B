<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=160&section=header&text=QLoRA%20Fine-Tuning%20%26%20Knowledge%20Distillation&fontSize=28&fontColor=fff&animation=twinkling&fontAlignY=38&desc=Mistral-7B%20fine-tuned%20on%20Medical%20QA%20%E2%80%94%20distilled%20to%20TinyLlama-1.1B&descAlignY=58&descSize=14"/>

[![Typing SVG](https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=500&size=16&pause=1000&color=7B68EE&center=true&vCenter=true&width=700&lines=4-bit+NF4+quantisation+on+single+T4+GPU;Teacher%3A+Mistral-7B+%E2%86%92+Student%3A+TinyLlama-1.1B;Knowledge+Distillation+with+temperature+scaling+%26+KL+divergence;Medical+QA+domain+adaptation)](https://git.io/typing-svg)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/🤗_Transformers-FFD21E?style=flat-square&logoColor=black)
![PEFT](https://img.shields.io/badge/PEFT_LoRA-8B5CF6?style=flat-square&logoColor=white)
![TRL](https://img.shields.io/badge/TRL_SFTTrainer-FF6B6B?style=flat-square&logoColor=white)
![BitsAndBytes](https://img.shields.io/badge/BitsAndBytes_4bit-00C9A7?style=flat-square&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)

</div>

---

## `$ cat overview.txt`

This notebook demonstrates a full **QLoRA fine-tuning + knowledge distillation** workflow on a single T4 GPU (16 GB VRAM) — no multi-GPU cluster required.

**Teacher model** (`Mistral-7B-v0.1`) is fine-tuned with QLoRA on a Medical QA dataset (fallback: Alpaca), producing a domain-adapted 7B model. The teacher's soft probability distributions are then used to train a lightweight **Student model** (`TinyLlama-1.1B`) via knowledge distillation — preserving most of the teacher's quality at a fraction of the inference cost.

---

## `$ cat architecture.md`

```
PHASE 1 — QLoRA Fine-Tuning (Teacher)
──────────────────────────────────────
Mistral-7B-v0.1
  └─ 4-bit NF4 quantisation (BitsAndBytes)
  └─ Double quantisation enabled
  └─ LoRA adapters injected into:
       q_proj · k_proj · v_proj · o_proj
       gate_proj · up_proj · down_proj
  └─ r=16, alpha=32, dropout=0.05
  └─ Trained with SFTTrainer + paged_adamw_32bit
  └─ Cosine LR schedule · warmup_ratio=0.03
  └─ FP16 mixed precision

PHASE 2 — Knowledge Distillation (Student)
────────────────────────────────────────────
TinyLlama-1.1B-Chat
  └─ Soft labels collected from fine-tuned teacher
  └─ KD Temperature = 4.0  (softer distributions)
  └─ KD Alpha       = 0.7  (70% distill / 30% hard labels)
  └─ Loss = α × KL(student || teacher_soft) + (1-α) × CE(student, labels)
  └─ LoRA adapters applied to student as well
  └─ Result: faster inference · minimal quality loss
```

---

## `$ cat dataset.md`

| Setting | Value |
|---|---|
| Primary dataset | `medalpaca/medical_meadow_medqa` |
| Fallback dataset | `tatsu-lab/alpaca` |
| Train samples | 3,000 |
| Eval samples | 200 |
| Format | Llama-2 Instruct (`[INST] <<SYS>> ... <</SYS>> ... [/INST]`) |
| Max sequence length | 512 tokens |
| Train / eval split | 95% / 5% (seed=42) |

---

## `$ cat hyperparams.py`

```python
# Teacher (Mistral-7B QLoRA)
TEACHER_EPOCHS  = 2
LR_TEACHER      = 2e-4
BATCH_SIZE      = 2          # single T4 16 GB
GRAD_ACCUM      = 8          # effective batch = 16
LORA_R          = 16
LORA_ALPHA      = 32
LORA_DROPOUT    = 0.05

# Student (TinyLlama-1.1B KD)
STUDENT_EPOCHS  = 3
LR_STUDENT      = 3e-4
KD_TEMPERATURE  = 4.0        # higher = softer teacher distributions
KD_ALPHA        = 0.7        # weight on distillation loss
```

---

## `$ cat vram_optimisations.md`

Running 7B fine-tuning on a single 16 GB T4 requires careful memory management. Several techniques are applied:

- **4-bit NF4 quantisation** via BitsAndBytes — halves the model footprint vs FP16
- **Double quantisation** — further compresses quantisation constants
- **Gradient accumulation** (steps=8) — simulates larger batches without VRAM cost
- **paged_adamw_32bit** — offloads optimiser states to CPU memory
- **Explicit VRAM flush between phases** — `gc.collect()` + `cuda.empty_cache()` + 5s sleep before loading student

---

## `$ python inference.py`

```python
prompt = (
    "<s>[INST] <<SYS>>\nYou are a helpful medical assistant.\n<</SYS>>\n\n"
    "What is the first-line treatment for hypertension? [/INST]"
)

# Teacher output (Mistral-7B fine-tuned)
teacher_response = generate(teacher_model, teacher_tokenizer, prompt)

# Student output (TinyLlama distilled)
student_response = generate(student_model, student_tokenizer, prompt)
```

---

## `$ cat quickstart.md`

**1. Open in Google Colab** (T4 GPU runtime required)

**2. Add your HuggingFace token** in Colab Secrets → `HF_TOKEN`
> Required to access `mistralai/Mistral-7B-v0.1`

**3. Mount Google Drive** (recommended) — outputs persist across sessions at:
```
/content/drive/MyDrive/qlora_project/teacher_qlora
/content/drive/MyDrive/qlora_project/student_distilled
```

**4. Run all cells** in order — Phase 1 (teacher fine-tuning) then Phase 2 (student distillation)

---

## `$ pip install -r requirements.txt`

```
transformers==4.44.2
tokenizers==0.19.1
peft==0.13.0
trl==0.11.4
accelerate==0.34.2
datasets==2.21.0
bitsandbytes==0.45.3
scipy
einops
sentencepiece
```

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=6,11,20&height=80&section=footer"/>

*Part of [Ruturaj's](https://github.com/rutuforai) LLM Systems portfolio — alongside RAG-Flow, PromptPlayground, and DocuVision*

</div>
