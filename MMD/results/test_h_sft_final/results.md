# Results for `test_h_sft_final.jsonl`

Acc = pipeline score (%, two decimals). Strict = official parser only. See `summary.json`.

| No. | Subject | Data Num | Acc | Strict | length | loops |
|---|---|---|---|---|---|---|
| 1 | Accounting | 380 | 82.37 | 81.05 | 15 | 9 |
| 2 | Agriculture | 287 | 49.13 | 46.69 | 0 | 0 |
| 3 | Architecture_and_Engineering | 551 | 54.26 | 49.73 | 124 | 68 |
| 4 | Art | 231 | 73.16 | 69.70 | 1 | 0 |
| 5 | Art_Theory | 429 | 72.73 | 68.53 | 4 | 3 |
| 6 | Basic_Medical_Science | 326 | 64.72 | 61.96 | 3 | 1 |
| 7 | Biology | 345 | 55.07 | 52.75 | 6 | 6 |
| 8 | Chemistry | 603 | 55.39 | 51.74 | 41 | 32 |
| 9 | Clinical_Medicine | 325 | 56.31 | 55.08 | 0 | 0 |
| 10 | Computer_Science | 371 | 64.42 | 63.07 | 23 | 13 |
| 11 | Design | 169 | 74.56 | 70.41 | 0 | 0 |
| 12 | Diagnostics_and_Laboratory_Medicine | 162 | 40.12 | 40.74 | 0 | 0 |
| 13 | Economics | 267 | 75.66 | 75.28 | 3 | 1 |
| 14 | Electronics | 256 | 48.44 | 46.48 | 42 | 23 |
| 15 | Energy_and_Power | 432 | 64.58 | 61.57 | 68 | 29 |
| 16 | Finance | 355 | 72.68 | 68.73 | 13 | 6 |
| 17 | Geography | 565 | 52.74 | 52.92 | 18 | 12 |
| 18 | History | 278 | 74.82 | 73.02 | 0 | 0 |
| 19 | Literature | 112 | 87.50 | 84.82 | 0 | 0 |
| 20 | Manage | 245 | 62.45 | 54.69 | 3 | 2 |
| 21 | Marketing | 181 | 87.85 | 85.08 | 2 | 2 |
| 22 | Materials | 458 | 53.28 | 51.09 | 81 | 33 |
| 23 | Math | 505 | 67.92 | 66.53 | 19 | 13 |
| 24 | Mechanical_Engineering | 429 | 56.41 | 55.01 | 77 | 37 |
| 25 | Music | 334 | 30.84 | 31.44 | 93 | 71 |
| 26 | Pharmacy | 430 | 74.65 | 73.49 | 13 | 8 |
| 27 | Physics | 408 | 77.21 | 75.49 | 7 | 4 |
| 28 | Psychology | 305 | 75.08 | 73.77 | 1 | 0 |
| 29 | Public_Health | 509 | 70.53 | 69.74 | 20 | 8 |
| 30 | Sociology | 252 | 65.08 | 63.49 | 0 | 0 |
| | **Overall (macro avg)** | **10500** | **64.66** | **62.47** | 677 | 381 |

Overall = mean of the 30 subject accuracies = 64.6649. Micro = 6681 / 10500 × 100 = 63.6286.

| | Overall (MMMU val) |
|---|---:|
| Official (Qwen3-VL Technical Report) | 67.40 |
| Ours, pipeline | 63.63 |
| Ours, strict official parser | 61.48 |
| Δ pipeline − official | -3.77 pp |

## Generation behaviour

| Response group | n | Acc | Strict |
|---|---:|---:|---:|
| answer_only | 0 | n/a | n/a |
| reasoned | 9823 | 65.90 | 63.92 |
| truncated | 677 | 30.72 | 26.00 |

Truncated (finish_reason=length): 677. Verbatim loops among them: 381. Mean response length: 11785 chars, median 1987. Answer-only responses (≤60 chars, one line): 0.

## By MMMU discipline

| Discipline | n | Acc | Strict | length | loops | mean chars |
|---|---:|---:|---:|---:|---:|---:|
| Art & Design | 1163 | 61.05 | 58.38 | 98 | 74 | 12491 |
| Business | 1428 | 75.98 | 72.90 | 36 | 20 | 6330 |
| Science | 2426 | 61.01 | 59.23 | 91 | 67 | 8819 |
| Health & Medicine | 1752 | 65.01 | 63.81 | 36 | 17 | 4746 |
| Humanities & Social Science | 947 | 73.81 | 72.12 | 1 | 0 | 1967 |
| Tech & Engineering | 2784 | 56.32 | 53.77 | 415 | 203 | 24642 |

## By question type

| Type | n | Acc | Strict |
|---|---:|---:|---:|
| multiple-choice | 9873 | 65.29 | 63.25 |
| open | 627 | 37.48 | 33.49 |

## Parser

Extraction methods (pipeline): {'answer_line': 9740, 'fallback+none': 57, 'fallback_letter': 605, 'official': 47, 'fallback+official': 23, 'fallback+answer_line': 27, 'none': 1}. Explicit-answer rule changed 307 wrong→right and 111 right→wrong. Fallback covered 712 items: 137 wrong→right, 107 right→wrong. Parse failures: strict 87, pipeline 58.
