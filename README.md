<div align="center">

# 🌐 When Translation Changes What We Measure

### Component-Level Diagnostics for Bangla–English LLM Evaluation

**A reproducible evaluation separating released English counterparts from actual translate-test interventions.**

**Models:** Qwen3 4B · Gemma 3 4B · Llama 3.1 8B

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)](https://huggingface.co/docs/transformers/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

<p align="center">
  <img src="assets/intro.webp" alt="Bangla and English components in the four evaluation conditions" width="95%">
</p>

## Overview

This project diagnoses how English-source interventions change Bangla–English LLM evaluation. It independently varies the passage and question–option component in reading comprehension, and the premise and hypothesis in natural language inference, producing LL, EL, LE, and EE conditions.

Released aligned English and Bangla-to-English NLLB translations are evaluated as separate interventions. M2M100 provides a matched translation-system replication on Belebele. These mixed-language conditions are controlled probes, not natural code-switching claims.

## Experimental design

<p align="center">
  <img src="assets/method.webp" alt="Matched English sources, model inference, paired analysis and translation checks" width="100%">
</p>

| Dataset | Task | Examples | Groups |
|---|---|---:|---:|
| Belebele | Four-choice reading comprehension | 900 | 488 passages |
| Bengali IndicXNLI | Natural language inference | 2,490 | 830 premises |

The main protocol uses deterministic generation, fixed English instructions, an eight-token output limit, strict answer parsing, a 4,096-token context limit including generation, seed 42, and no silent truncation. Qwen and Llama use float16; Gemma uses float32. All model, dataset, and translation revisions are immutable.

## Results

| Dataset | Model | Bangla LL | Released EE | NLLB EE |
|---|---|---:|---:|---:|
| Belebele | Qwen3 4B | 72.7 | **87.4** | 57.2 |
| Belebele | Gemma 3 4B | 66.0 | **86.9** | 54.9 |
| Belebele | Llama 3.1 8B | 43.6 | **88.3** | 57.1 |
| IndicXNLI | Qwen3 4B | 62.8 | **73.1** | 63.4 |
| IndicXNLI | Gemma 3 4B | 66.7 | **76.5** | 67.4 |
| IndicXNLI | Llama 3.1 8B | 41.4 | **52.9** | 49.0 |

Released English EE exceeds NLLB EE by 30.2–32.0 points on Belebele and 3.9–9.7 points on IndicXNLI. NLI component effects are asymmetric and jointly non-additive. Three reviewers assessed 57 Belebele questions (Fleiss’ κ = 0.787). The consensus answer matched an identifiable Bangla answer in 51 released English versions (89.5%), 37 NLLB translations (64.9%) and 35 M2M100 translations (61.4%).

<p align="center">
  <img src="assets/01_condition_profiles.png" alt="Accuracy across LL, EL, LE and EE for Belebele and IndicXNLI" width="95%">
</p>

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

If you have the five original result ZIPs, go directly to step 6 for CPU analysis. Steps 2–5 regenerate predictions and require model access.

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

For each model in `qwen`, `gemma`, and `llama`, run `tokens` and `evaluate` for both datasets (`belebele`, `xnli`) and both tracks (`aligned`, `mt_nllb`). Omit `--smoke` for complete runs. Checkpoints are atomic and resumable. Each model should produce 3,980 Belebele and 10,200 IndicXNLI rows per track. For example:

```bash
python run.py evaluate --config configs/main_bn.lock.json --model qwen --dataset belebele --language bn --track aligned
```

### 5. Run the M2M100 replication

```bash
python run.py prepare --config configs/m2m_belebele.lock.json
python run.py translate --config configs/m2m_belebele.lock.json --system m2m --device cuda
python run.py build --config configs/m2m_belebele.lock.json --systems m2m
python prepare_m2m_subset.py --config configs/m2m_belebele.lock.json
```

Repeat both commands for Gemma by replacing `qwen` with `gemma`. Expect 564 new responses per model.

```bash
python run.py tokens --config configs/m2m_belebele.lock.json --model qwen --dataset belebele --language bn --track mt_m2m
python run.py evaluate --config configs/m2m_belebele.lock.json --model qwen --dataset belebele --language bn --track mt_m2m
```

### 6. Reproduce tables and figures

Place either the five original ZIPs or the full checkpoint directories under `results/`. Keep pilot and unrelated archives elsewhere. See [data preparation and inputs](data/README.md).

```bash
python analysis/analyze_results.py --results results
python analysis/make_figures.py
```

Analysis checks 14 complete runs, 86,208 generations and 376 reused LL predictions. It writes tables and figures under `results/paper_analysis/`. The default plots cover Figures 3–10, including the three separate Figure 9 panels. Figures 1 and 2 are conceptual illustrations. Use `--font-dir` for local Times New Roman files. The fallback is Liberation Serif. Use `--all` for additional exploratory plots.

## Repository structure

```text
multilingual-llm-translation/
├── analysis/                 # tables, statistics, and figures
├── assets/                   # README figures
├── configs/                  # immutable main and replication protocols
├── data/                     # dataset and audit documentation
├── src/                      # preparation, translation, evaluation, and analysis
├── bangla.py                 # Bengali IndicXNLI preparation
├── prepare_m2m_subset.py     # matched replication construction
├── run.py                    # command-line entry point
├── requirements.txt
└── LICENSE
```

Datasets, model weights, translation caches, raw predictions, and full analysis outputs are excluded from Git.

## Citation

```bibtex
@misc{hossen2026translation,
  title = {When Translation Changes What We Measure: Component-Level Diagnostics for Bangla--English LLM Evaluation},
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
