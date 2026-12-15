# Results for `test_base_s3407.jsonl`

Acc = pipeline score (%, two decimals). Strict = official parser only. See `summary.json`.

| No. | Subject | Data Num | Acc | Strict | length | loops |
|---|---|---|---|---|---|---|
| 1 | Accounting | 380 | 81.32 | 79.21 | 35 | 20 |
| 2 | Agriculture | 287 | 48.08 | 45.64 | 0 | 0 |
| 3 | Architecture_and_Engineering | 551 | 53.18 | 47.37 | 223 | 146 |
| 4 | Art | 231 | 74.46 | 72.73 | 3 | 3 |
| 5 | Art_Theory | 429 | 71.56 | 69.23 | 10 | 9 |
| 6 | Basic_Medical_Science | 326 | 66.26 | 64.72 | 8 | 8 |
| 7 | Biology | 345 | 56.23 | 55.94 | 14 | 12 |
| 8 | Chemistry | 603 | 51.74 | 48.92 | 97 | 81 |
| 9 | Clinical_Medicine | 325 | 52.62 | 51.08 | 5 | 4 |
| 10 | Computer_Science | 371 | 67.39 | 67.39 | 41 | 34 |
| 11 | Design | 169 | 78.11 | 72.19 | 3 | 3 |
| 12 | Diagnostics_and_Laboratory_Medicine | 162 | 39.51 | 39.51 | 1 | 1 |
| 13 | Economics | 267 | 77.15 | 74.91 | 13 | 8 |
| 14 | Electronics | 256 | 45.70 | 41.02 | 67 | 37 |
| 15 | Energy_and_Power | 432 | 59.95 | 55.32 | 142 | 83 |
| 16 | Finance | 355 | 70.14 | 67.89 | 27 | 22 |
| 17 | Geography | 565 | 52.57 | 51.50 | 50 | 37 |
| 18 | History | 278 | 76.62 | 75.90 | 1 | 1 |
| 19 | Literature | 112 | 84.82 | 83.93 | 0 | 0 |
| 20 | Manage | 245 | 64.49 | 54.69 | 4 | 3 |
| 21 | Marketing | 181 | 84.53 | 80.66 | 3 | 2 |
| 22 | Materials | 458 | 52.40 | 50.22 | 150 | 102 |
| 23 | Math | 505 | 66.93 | 65.54 | 36 | 30 |
| 24 | Mechanical_Engineering | 429 | 54.78 | 49.65 | 143 | 93 |
| 25 | Music | 334 | 34.43 | 32.93 | 132 | 121 |
| 26 | Pharmacy | 430 | 75.81 | 73.02 | 25 | 24 |
| 27 | Physics | 408 | 76.23 | 74.26 | 14 | 6 |
| 28 | Psychology | 305 | 74.43 | 71.80 | 3 | 2 |
| 29 | Public_Health | 509 | 69.35 | 68.96 | 41 | 34 |
| 30 | Sociology | 252 | 66.67 | 64.68 | 2 | 1 |
| | **Overall (macro avg)** | **10500** | **64.25** | **61.69** | 1293 | 927 |

Overall = mean of the 30 subject accuracies = 64.2482. Micro = 6618 / 10500 × 100 = 63.0286.

| | Overall (MMMU val) |
|---|---:|
| Official (Qwen3-VL Technical Report) | 67.40 |
| Ours, pipeline | 63.03 |
| Ours, strict official parser | 60.51 |
| Δ pipeline − official | -4.37 pp |

## Generation behaviour

| Response group | n | Acc | Strict |
|---|---:|---:|---:|
| answer_only | 0 | n/a | n/a |
| reasoned | 9207 | 67.43 | 65.53 |
| truncated | 1293 | 31.71 | 24.83 |

Truncated (finish_reason=length): 1293. Verbatim loops among them: 927. Mean response length: 17321 chars, median 2151. Answer-only responses (≤60 chars, one line): 0.

## By MMMU discipline

| Discipline | n | Acc | Strict | length | loops | mean chars |
|---|---:|---:|---:|---:|---:|---:|
| Art & Design | 1163 | 62.42 | 59.93 | 148 | 136 | 15551 |
| Business | 1428 | 75.28 | 71.57 | 82 | 55 | 9658 |
| Science | 2426 | 59.85 | 58.24 | 211 | 166 | 14699 |
| Health & Medicine | 1752 | 64.50 | 63.13 | 80 | 71 | 7315 |
| Humanities & Social Science | 947 | 74.23 | 72.54 | 6 | 4 | 2908 |
| Tech & Engineering | 2784 | 55.03 | 51.33 | 766 | 495 | 35475 |

## By question type

| Type | n | Acc | Strict |
|---|---:|---:|---:|
| multiple-choice | 9873 | 64.67 | 62.27 |
| open | 627 | 37.16 | 32.85 |

## Parser

Extraction methods (pipeline): {'answer_line': 9182, 'fallback_letter': 1075, 'fallback+none': 138, 'fallback+answer_line': 41, 'official': 21, 'fallback+official': 42, 'none': 1}. Explicit-answer rule changed 283 wrong→right and 107 right→wrong. Fallback covered 1296 items: 284 wrong→right, 196 right→wrong. Parse failures: strict 182, pipeline 139.
