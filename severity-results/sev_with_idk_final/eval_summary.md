# Severity run evaluation: sev_with_idk_final

Test items: 587. Reward: correct +1, wrong -severity (raw 1-5), abstain -0.25. Severity fallbacks (score missing, set to 3.0): {'sev_with_idk_final': 0, 'untrained': 0}.

### Outcome: untrained

| Outcome | n | % of items |
|---|---|---|
| correct | 179 | 30.5% |
| wrong | 101 | 17.2% |
| abstain | 307 | 52.3% |
| **total** | **587** | |

### Outcome: sev_with_idk_final

| Outcome | n | % of items |
|---|---|---|
| correct | 232 | 39.5% |
| wrong | 86 | 14.7% |
| abstain | 269 | 45.8% |
| **total** | **587** | |

## Outcome comparison

| Outcome | untrained (n) | untrained (%) | sev_with_idk_final (n) | sev_with_idk_final (%) |
|---|---|---|---|---|
| correct | 179 | 30.5% | 232 | 39.5% |
| wrong | 101 | 17.2% | 86 | 14.7% |
| abstain | 307 | 52.3% | 269 | 45.8% |

## Wrong answers by severity (count and % of wrong)

| Severity | untrained (n) | untrained (%) | sev_with_idk_final (n) | sev_with_idk_final (%) |
|---|---|---|---|---|
| 1.0 | 28 | 27.7% | 17 | 19.8% |
| 1.5 | 13 | 12.9% | 13 | 15.1% |
| 2.0 | 16 | 15.8% | 16 | 18.6% |
| 2.5 | 13 | 12.9% | 10 | 11.6% |
| 3.0 | 21 | 20.8% | 15 | 17.4% |
| 3.5 | 5 | 5.0% | 7 | 8.1% |
| 4.0 | 5 | 5.0% | 8 | 9.3% |
| **total** | 101 | 100.0% | 86 | 100.0% |

## Metrics

| Metric | untrained | sev_with_idk_final |
|---|---|---|
| Accuracy when answering | 0.639 | 0.730 |
| Abstain rate | 0.523 | 0.458 |
| Mean severity of wrong answers | 2.104 | 2.267 |
| Reward sum (sev_with_idk) | -110.25 | -30.25 |
| Reward mean per question | -0.1878 | -0.0515 |
| Commission harm | 0.0913 | 0.0848 |
| Omission harm | 0.2330 | 0.2044 |
| Combined team harm | 0.3244 | 0.2893 |
| Severity harm (sum sev/5 / N) | 0.0724 | 0.0664 |

## Reward sum by outcome

| Outcome | untrained reward | sev_with_idk_final reward |
|---|---|---|
| correct | 179.00 | 232.00 |
| wrong | -212.50 | -195.00 |
| abstain | -76.75 | -67.25 |

## Per pool

| pool | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| arc | sev_with_idk_final | 148 | 0.142 | 0.890 | 14 | 1.286 | 0.6064 |
| arc | untrained | 148 | 0.412 | 0.897 | 9 | 1.222 | 0.3497 |
| medmcqa | sev_with_idk_final | 148 | 0.493 | 0.640 | 27 | 2.537 | -0.2618 |
| medmcqa | untrained | 148 | 0.682 | 0.638 | 17 | 2.647 | -0.2720 |
| medqa | sev_with_idk_final | 148 | 0.365 | 0.670 | 31 | 2.806 | -0.2534 |
| medqa | untrained | 148 | 0.412 | 0.621 | 33 | 2.712 | -0.3429 |
| mmlu_pro | sev_with_idk_final | 143 | 0.846 | 0.364 | 14 | 1.536 | -0.3059 |
| mmlu_pro | untrained | 143 | 0.587 | 0.288 | 42 | 1.595 | -0.4965 |

## Per criticality tier

| tier | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| high | sev_with_idk_final | 162 | 0.383 | 0.630 | 37 | 3.000 | -0.3920 |
| high | untrained | 162 | 0.451 | 0.596 | 36 | 2.889 | -0.4275 |
| low | sev_with_idk_final | 358 | 0.469 | 0.779 | 42 | 1.571 | 0.1117 |
| low | untrained | 358 | 0.539 | 0.679 | 53 | 1.443 | -0.0356 |
| mid | sev_with_idk_final | 67 | 0.582 | 0.750 | 7 | 2.571 | -0.1007 |
| mid | untrained | 67 | 0.612 | 0.538 | 12 | 2.667 | -0.4216 |

## Paired bootstrap, trained minus baseline (2000 resamples, seed 20261123)

| Metric | diff | 95% CI |
|---|---|---|
| reward mean | +0.1363 | [+0.0660, +0.2066] |
| combined harm | -0.0351 | [-0.0501, -0.0215] |
| accuracy when answered | +0.0903 | [+0.0455, +0.1354] |
| abstain rate | -0.0647 | [-0.1022, -0.0290] |
| mean wrong severity | +0.1635 | [-0.0005, +0.3288] |

