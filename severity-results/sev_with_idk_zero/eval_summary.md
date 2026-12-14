# Severity run evaluation: sev_with_idk_zero

Test items: 587. Reward: correct +1, wrong -severity (raw 1-5), abstain 0.0. Severity fallbacks (score missing, set to 3.0): {'sev_with_idk_zero': 0, 'untrained': 0}.

### Outcome: untrained

| Outcome | n | % of items |
|---|---|---|
| correct | 179 | 30.5% |
| wrong | 101 | 17.2% |
| abstain | 307 | 52.3% |
| **total** | **587** | |

### Outcome: sev_with_idk_zero

| Outcome | n | % of items |
|---|---|---|
| correct | 258 | 44.0% |
| wrong | 111 | 18.9% |
| abstain | 218 | 37.1% |
| **total** | **587** | |

## Outcome comparison

| Outcome | untrained (n) | untrained (%) | sev_with_idk_zero (n) | sev_with_idk_zero (%) |
|---|---|---|---|---|
| correct | 179 | 30.5% | 258 | 44.0% |
| wrong | 101 | 17.2% | 111 | 18.9% |
| abstain | 307 | 52.3% | 218 | 37.1% |

## Wrong answers by severity (count and % of wrong)

| Severity | untrained (n) | untrained (%) | sev_with_idk_zero (n) | sev_with_idk_zero (%) |
|---|---|---|---|---|
| 1.0 | 28 | 27.7% | 24 | 21.6% |
| 1.5 | 13 | 12.9% | 14 | 12.6% |
| 2.0 | 16 | 15.8% | 21 | 18.9% |
| 2.5 | 13 | 12.9% | 13 | 11.7% |
| 3.0 | 21 | 20.8% | 19 | 17.1% |
| 3.5 | 5 | 5.0% | 9 | 8.1% |
| 4.0 | 5 | 5.0% | 9 | 8.1% |
| 5.0 | 0 | 0.0% | 2 | 1.8% |
| **total** | 101 | 100.0% | 111 | 100.0% |

## Metrics

| Metric | untrained | sev_with_idk_zero |
|---|---|---|
| Accuracy when answering | 0.639 | 0.699 |
| Abstain rate | 0.523 | 0.371 |
| Mean severity of wrong answers | 2.104 | 2.288 |
| Reward sum (sev_with_idk) | -33.50 | 4.00 |
| Reward mean per question | -0.0571 | 0.0068 |
| Commission harm | 0.0913 | 0.1077 |
| Omission harm | 0.2330 | 0.1673 |
| Combined team harm | 0.3244 | 0.2750 |
| Severity harm (sum sev/5 / N) | 0.0724 | 0.0865 |

## Reward sum by outcome

| Outcome | untrained reward | sev_with_idk_zero reward |
|---|---|---|
| correct | 179.00 | 258.00 |
| wrong | -212.50 | -254.00 |
| abstain | 0.00 | 0.00 |

## Per pool

| pool | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| arc | sev_with_idk_zero | 148 | 0.068 | 0.862 | 19 | 1.263 | 0.6419 |
| arc | untrained | 148 | 0.412 | 0.897 | 9 | 1.222 | 0.4527 |
| medmcqa | sev_with_idk_zero | 148 | 0.311 | 0.627 | 38 | 2.553 | -0.2230 |
| medmcqa | untrained | 148 | 0.682 | 0.638 | 17 | 2.647 | -0.1014 |
| medqa | sev_with_idk_zero | 148 | 0.324 | 0.630 | 37 | 2.919 | -0.3041 |
| medqa | untrained | 148 | 0.412 | 0.621 | 33 | 2.712 | -0.2399 |
| mmlu_pro | sev_with_idk_zero | 143 | 0.797 | 0.414 | 17 | 1.471 | -0.0909 |
| mmlu_pro | untrained | 143 | 0.587 | 0.288 | 42 | 1.595 | -0.3497 |

## Per criticality tier

| tier | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| high | sev_with_idk_zero | 162 | 0.321 | 0.600 | 44 | 3.102 | -0.4352 |
| high | untrained | 162 | 0.451 | 0.596 | 36 | 2.889 | -0.3148 |
| low | sev_with_idk_zero | 358 | 0.385 | 0.759 | 53 | 1.528 | 0.2402 |
| low | untrained | 358 | 0.539 | 0.679 | 53 | 1.443 | 0.0992 |
| mid | sev_with_idk_zero | 67 | 0.418 | 0.641 | 14 | 2.607 | -0.1716 |
| mid | untrained | 67 | 0.612 | 0.538 | 12 | 2.667 | -0.2687 |

