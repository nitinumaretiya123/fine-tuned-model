# Fine-Tuned Model

End-to-end pipeline for fine-tuning large language models (LLMs) using parameter-efficient techniques (LoRA, QLoRA). Includes data preparation, training, evaluation, and serving the fine-tuned model via an API.

## Architecture Diagram

```
┌──────────────────────────────────────────────────────────┐
│                   Fine-Tuning Pipeline                   │
│                                                          │
│  ┌─────────┐   ┌──────────┐   ┌──────────┐             │
│  │  Raw    │──▶│  Data    │──▶│ Tokenize │             │
│  │  Data   │   │  Clean & │   │ & Format │             │
│  └─────────┘   │  Format  │   └────┬─────┘             │
│                └──────────┘        │                    │
│                              ┌─────▼──────┐             │
│                              │  Base LLM  │             │
│                              │ (Llama-3 / │             │
│                              │  Mistral)  │             │
│                              └─────┬──────┘             │
│                                    │ LoRA Adapters       │
│                              ┌─────▼──────┐             │
│                              │  Fine-Tune │             │
│                              │  Training  │             │
│                              └─────┬──────┘             │
│                 ┌──────────────────┤                    │
│          ┌──────▼──────┐   ┌──────▼──────┐             │
│          │  Evaluate   │   │   Merge &   │             │
│          │  (ROUGE,    │   │   Quantize  │             │
│          │  BERTScore) │   │   & Serve   │             │
│          └─────────────┘   └─────────────┘             │
└──────────────────────────────────────────────────────────┘
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Base Models | Llama 3, Mistral 7B, Phi-3 |
| Fine-Tuning | Hugging Face PEFT, LoRA, QLoRA |
| Training | Hugging Face Trainer, TRL (SFT) |
| Quantization | bitsandbytes (4-bit, 8-bit) |
| Evaluation | ROUGE, BERTScore, LangChain Evals |
| Data | Hugging Face Datasets |
| Experiment Tracking | Weights & Biases (W&B) |
| Serving | vLLM, FastAPI, Ollama |

## Setup Instructions

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (16GB+ VRAM recommended for QLoRA)
- Hugging Face account and token
- Weights & Biases account (optional)

### Installation

```bash
git clone https://github.com/nitinumaretiya123/fine-tuned-model.git
cd fine-tuned-model

python -m venv venv
source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add your HuggingFace token, W&B API key, etc.
```

### Training

```bash
# Prepare and format your dataset
python scripts/prepare_data.py --input data/raw/ --output data/processed/

# Start fine-tuning with LoRA
python train.py \
  --base_model "meta-llama/Meta-Llama-3-8B" \
  --dataset data/processed/train.jsonl \
  --output_dir ./checkpoints \
  --lora_r 16 \
  --epochs 3

# Evaluate the fine-tuned model
python evaluate.py --model_path ./checkpoints --benchmark data/test.jsonl

# Merge LoRA weights and export
python scripts/merge_and_export.py --checkpoint ./checkpoints --output ./model_export
```

### Inference

```bash
# Serve the fine-tuned model
python serve.py --model ./model_export --port 8080

# Query the model
curl -X POST http://localhost:8080/generate \
  -d '{"prompt": "Explain transformer attention in simple terms:"}'
```

## Demo Link

> [Live Demo Placeholder](https://your-demo-url.com) — Try the fine-tuned model on domain-specific tasks. Hosted inference endpoint coming soon!
