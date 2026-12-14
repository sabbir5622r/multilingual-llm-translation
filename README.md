<div align="center">

# 🌐 When Translation Changes What We Measure

### Component-Level Diagnostics for Bangla–English LLMs

**A reproducible evaluation separating released English counterparts from actual translate-test interventions.**

**Models:** Qwen3 4B · Gemma 3 4B · Llama 3.1 8B

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## Overview

This project diagnoses how English-source interventions change Bangla–English LLM evaluation. It independently varies the passage and question–option component in reading comprehension, and the premise and hypothesis in natural language inference, producing LL, EL, LE, and EE conditions.

Released aligned English and Bangla-to-English NLLB translations are evaluated as separate interventions. M2M100 provides a matched translation-system replication on Belebele. These mixed-language conditions are controlled probes, not natural code-switching claims.

## Key findings

| Dataset | Model | Bangla LL | Released EE | NLLB EE |
|---|---|---:|---:|---:|
| Belebele | Qwen3 4B | 72.7 | **87.4** | 57.2 |
| Belebele | Gemma 3 4B | 66.0 | **86.9** | 54.9 |
| Belebele | Llama 3.1 8B | 43.6 | **88.3** | 57.1 |
| IndicXNLI | Qwen3 4B | 62.8 | **73.1** | 63.4 |
| IndicXNLI | Gemma 3 4B | 66.7 | **76.5** | 67.4 |
| IndicXNLI | Llama 3.1 8B | 41.4 | **52.9** | 49.0 |

Released English EE exceeds NLLB EE by 30.2–32.0 points on Belebele and 3.9–9.7 points on IndicXNLI. NLI component effects are asymmetric and jointly non-additive. A 57-example audit finds the benchmark answer preserved in 70.2% of released English versions, 61.4% of NLLB translations, and 57.9% of M2M100 translations.

## Experimental design

| Dataset | Task | Examples | Groups |
|---|---|---:|---:|
| Belebele | Four-choice reading comprehension | 900 | 488 passages |
| Bengali IndicXNLI | Natural language inference | 2,490 | 830 premises |

The main protocol uses deterministic generation, fixed English instructions, an eight-token output limit, strict answer parsing, a 4,096-token input limit, seed 42, and no silent truncation. Qwen and Llama use float16; Gemma uses float32. All model, dataset, and translation revisions are immutable.

## Reproduction

### 1. Install

```bash
git clone https://github.com/sabbir5622r/multilingual-llm-translation.git
cd multilingual-llm-translation
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Gemma and Llama require accepting their Hugging Face terms and providing an authorized `HF_TOKEN`.

### 2. Prepare the main data

```bash
python bangla.py prepare --config configs/main_bn.lock.json
python run.py translate --config configs/main_bn.lock.json --system nllb --device cuda
python run.py build --config configs/main_bn.lock.json --systems nllb
```

### 3. Run a smoke test

```bash
python run.py tokens --config configs/main_bn.lock.json --model qwen --dataset belebele --language bn --track aligned
python run.py evaluate --config configs/main_bn.lock.json --model qwen --dataset belebele --language bn --track aligned --smoke 2
```

### 4. Run the main matrix

For each model in `qwen`, `gemma`, and `llama`, run `tokens` and `evaluate` for both datasets (`belebele`, `xnli`) and both tracks (`aligned`, `mt_nllb`). Omit `--smoke` for complete runs. Checkpoints are atomic and resumable.

### 5. Run the M2M100 replication

```bash
python run.py prepare --config configs/m2m_belebele.lock.json
python run.py translate --config configs/m2m_belebele.lock.json --system m2m --device cuda
python run.py build --config configs/m2m_belebele.lock.json --systems m2m
python prepare_m2m_subset.py --config configs/m2m_belebele.lock.json
```

Run `tokens` and `evaluate` with track `mt_m2m` for Qwen and Gemma.

### 6. Reproduce tables and figures

Place complete checkpoint directories or result archives under `results/`. Dataset preparation and audit inputs are documented in [`data/README.md`](data/README.md).

```bash
python analysis/analyze_results.py --results results --audit data/audit/translation_validity_audit.csv
python analysis/make_figures.py
```

The analysis writes validated CSV tables and PDF/PNG figures to `results/paper_analysis/`. Figure generation requires Times New Roman; pass `--font-dir` when the font is not installed system-wide.

## Repository structure

```text
multilingual-llm-translation/
├── analysis/                 # tables, statistics, and figures
├── configs/                  # immutable main and replication protocols
├── data/                     # dataset and audit documentation
├── src/                      # preparation, translation, evaluation, and analysis
├── bangla.py                 # Bengali IndicXNLI preparation
├── prepare_m2m_subset.py     # matched replication construction
├── run.py                    # command-line entry point
├── requirements.txt
└── LICENSE
```

Datasets, model weights, translation caches, raw predictions, and generated outputs are excluded from Git.

## Citation

```bibtex
@misc{hossen2026translation,
  title = {When Translation Changes What We Measure: Component-Level Diagnostics for Bangla--English LLMs},
  author = {Hossen, Md. Sabbir and others},
  year = {2026},
  howpublished = {Research code repository},
  url = {https://github.com/sabbir5622r/multilingual-llm-translation}
}
```

---

<div align="center">

**Built with love ❤️ for reliable multilingual language-model evaluation.**

*If this repository supports your research, consider giving it a ⭐ and citing the study.*

**❤️ Md. Sabbir Hossen ❤️**

</div>
