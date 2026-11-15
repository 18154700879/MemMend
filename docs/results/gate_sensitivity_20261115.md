# Fixed-output gate sensitivity (post-hoc)

All 1,986 previously exposed LoCoMo questions and ten conversations are retained. G20 remains the main policy. This analysis reuses the exact shared AR candidate and bounded ungated EDIT outcome; it is not new generation or independent new-data validation.

| Policy | Selected | EDIT-call cases | F1 | Judge | Extra calls | Full calls | Full input+output tokens | Accuracy repairs/harms vs AR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| G20 | 877 | 877 | 67.1706 | 88.3518 | 938 | 4802 | 78296291 | 104/15 |
| NO_ABSTENTION | 368 | 368 | 64.6486 | 84.5586 | 429 | 4293 | 62533655 | 32/12 |
| NO_LIST | 681 | 681 | 66.8750 | 87.7811 | 741 | 4605 | 71953572 | 93/9 |
| NO_LENGTH | 795 | 795 | 67.1427 | 88.1672 | 856 | 4720 | 75763779 | 99/12 |
| G10 | 1103 | 1103 | 67.2647 | 88.5029 | 1164 | 5028 | 85371113 | 108/16 |
| G30 | 813 | 813 | 67.1485 | 88.2511 | 874 | 4738 | 76275646 | 102/13 |
| G40 | 801 | 801 | 67.1384 | 88.1840 | 862 | 4726 | 75934064 | 100/13 |
| AR_ONLY | 0 | 0 | 63.8021 | 83.0144 | 60 | 3924 | 50850299 | 0/0 |
| ALL_ROUTE | 1986 | 1980 | 67.0949 | 89.0232 | 2046 | 5910 | 112779192 | 121/24 |

## Every policy minus G20

| Policy | F1 delta [95% CI] | Judge delta [95% CI] | Changed answers |
|---|---:|---:|---:|
| G20 | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 |
| NO_ABSTENTION | -2.5220 [-3.2296, -1.8007] | -3.7932 [-4.5293, -2.9574] | 99 |
| NO_LIST | -0.2956 [-0.4472, -0.1611] | -0.5707 [-0.8645, -0.3044] | 61 |
| NO_LENGTH | -0.0279 [-0.0612, +0.0046] | -0.1846 [-0.4264, +0.0317] | 17 |
| G10 | +0.0942 [+0.0191, +0.1900] | +0.1511 [+0.0162, +0.3160] | 19 |
| G30 | -0.0221 [-0.0497, +0.0035] | -0.1007 [-0.2050, +0.0000] | 11 |
| G40 | -0.0322 [-0.0653, -0.0003] | -0.1678 [-0.3456, -0.0000] | 14 |
| AR_ONLY | -3.3685 [-4.1461, -2.5992] | -5.3374 [-6.3109, -4.2235] | 210 |
| ALL_ROUTE | -0.0757 [-0.5373, +0.3683] | +0.6714 [+0.2362, +1.0953] | 97 |

## Every policy minus AR_ONLY

| Policy | F1 delta [95% CI] | Judge delta [95% CI] | Changed answers |
|---|---:|---:|---:|
| G20 | +3.3685 [+2.5992, +4.1461] | +5.3374 [+4.2235, +6.3109] | 210 |
| NO_ABSTENTION | +0.8465 [+0.5402, +1.1728] | +1.5441 [+1.1177, +1.9465] | 111 |
| NO_LIST | +3.0729 [+2.3162, +3.8067] | +4.7667 [+3.7415, +5.6812] | 149 |
| NO_LENGTH | +3.3406 [+2.5792, +4.1165] | +5.1527 [+4.1736, +6.0395] | 193 |
| G10 | +3.4627 [+2.6841, +4.2664] | +5.4884 [+4.3716, +6.4833] | 229 |
| G30 | +3.3464 [+2.5780, +4.1293] | +5.2367 [+4.1823, +6.1653] | 199 |
| G40 | +3.3363 [+2.5728, +4.1130] | +5.1695 [+4.1502, +6.0797] | 196 |
| AR_ONLY | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 0 |
| ALL_ROUTE | +3.2928 [+2.2884, +4.3567] | +6.0087 [+4.7711, +7.2436] | 307 |

All three Judge dimensions, all metric contrasts, input/output/reasoning costs, and increases/ties/decreases are retained in summary.json and policy_results.jsonl. policy_case_contributions.jsonl covers every case under every policy; weighted contributions sum to each reported contrast. branch_overlap.json retains all sixteen protected-No x three-branch membership cells, including empty cells.

F1 is conversation-macro; Judge is question-mean. The 50,000 paired whole-conversation bootstrap draws use seed 20261115, keep masks and model outputs fixed, and are exploratory without multiplicity adjustment. They do not include generation or new-source variation. Branch deletion removes one OR term; overlapping terms may still select the case. Length means len(answer.split()) strictly greater than the specified threshold.

Every skipped case keeps AR, including cases where AR differs from PG. Explicit No and all original EDIT guards remain intact. ALL_ROUTE retains the original all-case mask but protected No cases still consume zero EDIT calls. Repairs/harms refer to reference-based Judge accuracy, not an independent factual-support audit.

Costs are successful logical standalone-policy work: upstream once, AR once, and EDIT only when selected. Do not sum mutually exclusive policies as physical requests. Reasoning is included in output tokens; token sums are not prices and durations are not wall-clock latency. Historical failed-attempt usage remains outside these logical costs. This analysis makes zero Reader and zero Judge calls.

The G20, AR_ONLY and ALL_ROUTE metric/cost reconstructions match the original sealed routing references. Source, candidate, question, evidence, stage-context, score and dependency hashes are retained in validation.json, inference_cases.jsonl and the manifest.
