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
    ├── reviewer_judgments.csv
    └── translation_validity_audit.csv
```

## Audit and results

We sampled 30 of the 100 matched passage groups with `random.Random(42).sample(sorted(groups), 30)` and kept all 57 questions. Three reviewers assessed each question in Bangla and three English versions. The English source codes X/Y/Z vary by passage. After completing the human audit, one reviewer cross-checked their judgments against AI-generated annotations without modifying them. The AI-generated annotations were excluded from the final aggregation.

`reviewer_judgments.csv` stores 684 judgments in 228 rows. Two matching votes determine the answer. Three different votes count as `unsure`. Analysis checks the consensus against `translation_validity_audit.csv` and verifies the reviewed text and options by SHA-256. If translations change, repeat the audit on the new inputs.

An answer is identifiable when two or more reviewers agree on A–D. Preservation requires the same identifiable option in Bangla and English. Both rates use all 57 questions. The [analysis commands](../README.md) save Fleiss’ κ, pairwise agreement and Cohen’s κ in `results/paper_analysis/tables/reviewer_agreement.json`.

Use one archive per main model (Qwen, Gemma, Llama) and one per replication model (Qwen, Gemma). Each full run needs its original `checkpoint.json` including raw responses, input fields, predictions and session records. The repository excludes checkpoints, translations and generated tables. Fresh runs can differ in timing and model outputs.
