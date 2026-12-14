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

Translation systems never receive gold labels. Translation outputs are cached, failures are explicit, and no example is silently skipped.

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

Place the reviewed 57-question audit sheet at `data/audit/translation_validity_audit.csv`. Required fields are `audit_id`, `version`, `passage`, `question`, `A`, `B`, `C`, `D`, and `supported_answer`.

Place complete result ZIP files or extracted checkpoint directories under `results/`. Final analysis uses six released-alignment runs, six NLLB runs, and two M2M100 runs. Generated data, audit files, and result archives are excluded from Git.
