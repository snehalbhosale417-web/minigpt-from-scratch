
# MiniGPT — Build a GPT Language Model from Scratch

A decoder-only Transformer language model implemented from scratch using PyTorch.

This project demonstrates the core components of a modern Large Language Model (LLM), including tokenization, causal self-attention, Transformer blocks, model training, evaluation, text generation, and deployment.

## Project Overview

MiniGPT is trained on the Tiny Shakespeare dataset and generates Shakespeare-style text.

The project uses a custom character-level tokenizer and a GPT-style Transformer architecture.

## Current Model Architecture

| Component | Configuration |
|---|---|
| Architecture | Decoder-only Transformer |
| Tokenizer | Character-level |
| Vocabulary size | 65 |
| Embedding dimension | 128 |
| Transformer layers | 4 |
| Attention heads | 4 |
| Context length | 128 |
| Dropout | 0.1 |
| Optimizer | AdamW |
| Framework | PyTorch |

## Training Results

| Metric | Result |
|---|---:|
| Training loss | 1.4976 |
| Best validation loss | 1.6897 |
| Training perplexity | 4.7764 |
| Validation perplexity | 5.6528 |

Note: Loss and perplexity values were measured in separate evaluation runs and may vary slightly with sampling.

## Technology Stack

- Python
- PyTorch
- CUDA
- Streamlit
- Git and GitHub

## Project Structure

```text
minigpt-from-scratch/
├── data/
├── tokenizer/
├── model/
├── training/
├── generation/
├── evaluation/
├── tests/
├── app.py
├── prepare_data.py
└── README.md
```

## Features

- Custom character-level tokenizer
- GPT-style decoder-only Transformer
- Masked multi-head self-attention
- Feed-forward neural networks
- Layer normalization and residual connections
- GPU-accelerated training
- Model evaluation using loss and perplexity
- Temperature and Top-K sampling
- Interactive Streamlit application

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd minigpt-from-scratch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install torch streamlit
```

## Dataset

This project uses the Tiny Shakespeare dataset.

The dataset is not included in Git. Download it and place it at:

```text
data/input.txt
```

## Run the Application

```bash
streamlit run app.py
```

Open:

http://localhost:8501

## Current Limitations

- Character-level tokenization is less efficient than BPE.
- The model is small and trained on a limited dataset.
- Generated text is not guaranteed to be grammatically correct.
- This is a language model, not an instruction-following chatbot.

## Future Improvements

- Byte Pair Encoding (BPE) tokenizer
- Improved training pipeline
- Learning-rate scheduling
- Training checkpoint recovery
- Expanded evaluation suite
- FastAPI inference endpoint
- Model comparison and experiment tracking
- Deployment and documentation

## Author

Built as a hands-on project to understand and implement GPT architecture and the end-to-end LLM development pipeline.
