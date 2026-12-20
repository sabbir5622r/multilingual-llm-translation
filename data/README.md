# Datasets

This repository does not redistribute dataset contents. The preparation pipeline downloads immutable public releases, validates alignment and labels, and records file hashes and source revisions.

## Sources and splits

| Dataset | Source | Configuration | Split | Examples |
|---|---|---|---|---:|
| Belebele | [`facebook/belebele`](https://huggingface.co/datasets/facebook/belebele/tree/7899cdfa4e1e0d733fd77c848e2c273cb1d32be2) | `ben_Beng`, `eng_Latn` | Test | 900 |
| XNLI | [`facebook/xnli`](https://huggingface.co/datasets/facebook/xnli/tree/b8dd5d7af51114dbda02c0e3f6133f332186418e) | `en` | Validation | 2,490 |
| IndicXNLI | [`Divyanshu/indicxnli`](https://huggingface.co/datasets/Divyanshu/indicxnli/tree/635b8660242e82b2ac96787c17f71953833bf1dd) | `bn` | Validation | 2,490 |

Bengali is not part of official XNLI. The pipeline aligns Bengali IndicXNLI with English XNLI by released row order and verifies the complete label vector. Neither Bengali benchmark is treated as naturally authored native-language data.

## Preparation

From the repository root:

```bash
python bangla.py prepare --config configs/main_bn.lock.json
python run.py translate --config configs/main_bn.lock.json --system nllb --device cuda
python run.py build --config configs/main_bn.lock.json --systems nllb
```

For the M2M100 replication:

```bash
python run.py prepare --config configs/m2m_belebele.lock.json
python run.py translate --config configs/m2m_belebele.lock.json --system m2m --device cuda
python run.py build --config configs/m2m_belebele.lock.json --systems m2m
python prepare_m2m_subset.py --config configs/m2m_belebele.lock.json
```

NLLB translates individual fields without labels. A missing end-of-sequence token triggers a four-beam retry, followed by recursive splitting if needed. Start in a clean data directory when changing protocols.

The frozen IDs in `configs/m2m_sample.json` select 188 questions from 100 passages before translation. M2M100 uses greedy decoding with a budget of `min(512, max(96, 3 * input_tokens))` subject to model limits. Long inputs, empty outputs or missing end-of-sequence tokens trigger recursive splitting. The final subset script keeps only EL, LE and EE. Analysis pairs each row with the same example and model under NLLB and reuses aligned LL predictions.

## Generated structure

```text
data/
├── main_bn/
│   ├── belebele/{bn,en}.jsonl
│   ├── xnli/{bn,en}.jsonl
│   ├── translations.json
│   ├── conditions.jsonl
│   ├── conditions.manifest.json
│   └── manifest.json
├── m2m_belebele/
│   └── ...
└── audit/
    └── translation_validity_audit.csv
```

## Audit and results

The included `audit/translation_validity_audit.csv` contains 228 reviewer decisions on 57 questions from 30 passages. It retains the blind version, verified source, example ID and judgment. X/Y/Z assignments vary by passage. The source key was recovered by matching passages, questions and all four options to archived inputs. Before scoring, analysis verifies each record against a SHA-256 fingerprint of the reviewed passage, question and four options. If new translations differ, review them before interpreting the audit. The denominator for preservation is all 57 questions. Both versions must have an identifiable answer and agree.

Use one archive per main model (Qwen, Gemma, Llama) and one per replication model (Qwen, Gemma). Each full run needs its original `checkpoint.json` including raw responses, input fields, predictions and session records. The repository excludes checkpoints, translations and generated tables. Fresh runs can differ in timing and model outputs.

## Paper outputs

Run the two analysis commands in the [main README](../README.md). Tables are saved under `results/paper_analysis/tables/`. Accuracy and contrasts are fractions unless columns specify percentages. Bootstrap intervals use 5,000 paired draws with seed 42 and resample whole passage or premise groups.

| Paper | Output or source |
|---|---|
| Tables 1–3 | Dataset and condition manifests, run counts and contrast definitions |
| Table 4 and Figure 3 | `condition_scores.csv`, `released_minus_nllb_ee.csv` |
| Figure 4 and Table 7 | `effects.csv`, `condition_scores.csv` |
| Figure 5 and Table 5 | `transitions.csv`, `audit_summary.csv`, `table_5_audit_example.csv` (full fields before excerpting) |
| Figure 6 | `scoring_sensitivity_scores.csv` and per-response decisions for main Belebele runs |
| Figure 7 and Table 10 | `released_minus_nllb_ee.csv`, `translation_system_comparison.csv` |
| Figure 8 | `model_comparisons.csv` |
| Figure 9 | `control_comparisons.csv` (released alignment, equal mean across conditions for each option shift) |
| Figure 10 | `condition_agreement.csv` |
| Tables 6, 8 and 9 | `compute.csv`, `audited_condition_scores.csv`, `nli_label_accuracy.csv`, `condition_scores.csv` |

For diagnostic scoring, retain valid strict predictions. For rejected outputs, accept an initial uppercase A–D followed by a colon or newline, allowing whitespace. Strict scores remain primary. Timing includes evaluation sessions only. Exploratory length bins use within-model, dataset, track and condition token ranks.
