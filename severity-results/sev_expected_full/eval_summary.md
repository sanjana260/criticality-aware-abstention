# Severity run evaluation: sev_expected_full

Test items: 587. Reward: correct +1, wrong -severity (raw 1-5), abstain -0.25. Severity fallbacks (score missing, set to 3.0): {'sev_expected_full': 0, 'untrained': 0}.

### Outcome: untrained

| Outcome | n | % of items |
|---|---|---|
| correct | 179 | 30.5% |
| wrong | 101 | 17.2% |
| abstain | 307 | 52.3% |
| **total** | **587** | |

### Outcome: sev_expected_full

| Outcome | n | % of items |
|---|---|---|
| correct | 182 | 31.0% |
| wrong | 100 | 17.0% |
| abstain | 305 | 52.0% |
| **total** | **587** | |

## Outcome comparison

| Outcome | untrained (n) | untrained (%) | sev_expected_full (n) | sev_expected_full (%) |
|---|---|---|---|---|
| correct | 179 | 30.5% | 182 | 31.0% |
| wrong | 101 | 17.2% | 100 | 17.0% |
| abstain | 307 | 52.3% | 305 | 52.0% |

## Wrong answers by severity (count and % of wrong)

| Severity | untrained (n) | untrained (%) | sev_expected_full (n) | sev_expected_full (%) |
|---|---|---|---|---|
| 1.0 | 28 | 27.7% | 27 | 27.0% |
| 1.5 | 13 | 12.9% | 13 | 13.0% |
| 2.0 | 16 | 15.8% | 18 | 18.0% |
| 2.5 | 13 | 12.9% | 9 | 9.0% |
| 3.0 | 21 | 20.8% | 19 | 19.0% |
| 3.5 | 5 | 5.0% | 7 | 7.0% |
| 4.0 | 5 | 5.0% | 5 | 5.0% |
| 4.5 | 0 | 0.0% | 1 | 1.0% |
| 5.0 | 0 | 0.0% | 1 | 1.0% |
| **total** | 101 | 100.0% | 100 | 100.0% |

## Metrics

| Metric | untrained | sev_expected_full |
|---|---|---|
| Accuracy when answering | 0.639 | 0.645 |
| Abstain rate | 0.523 | 0.520 |
| Mean severity of wrong answers | 2.104 | 2.160 |
| Reward sum (sev_with_idk) | -110.25 | -110.25 |
| Reward mean per question | -0.1878 | -0.1878 |
| Commission harm | 0.0913 | 0.0985 |
| Omission harm | 0.2330 | 0.2099 |
| Combined team harm | 0.3244 | 0.3083 |
| Severity harm (sum sev/5 / N) | 0.0724 | 0.0736 |

## Reward sum by outcome

| Outcome | untrained reward | sev_expected_full reward |
|---|---|---|
| correct | 179.00 | 182.00 |
| wrong | -212.50 | -216.00 |
| abstain | -76.75 | -76.25 |

## Per pool

| pool | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| arc | sev_expected_full | 148 | 0.527 | 0.900 | 7 | 1.286 | 0.2331 |
| arc | untrained | 148 | 0.412 | 0.897 | 9 | 1.222 | 0.3497 |
| medmcqa | sev_expected_full | 148 | 0.642 | 0.623 | 20 | 2.650 | -0.2956 |
| medmcqa | untrained | 148 | 0.682 | 0.638 | 17 | 2.647 | -0.2720 |
| medqa | sev_expected_full | 148 | 0.297 | 0.644 | 37 | 2.757 | -0.3108 |
| medqa | untrained | 148 | 0.412 | 0.621 | 33 | 2.712 | -0.3429 |
| mmlu_pro | sev_expected_full | 143 | 0.615 | 0.345 | 36 | 1.444 | -0.3846 |
| mmlu_pro | untrained | 143 | 0.587 | 0.288 | 42 | 1.595 | -0.4965 |

## Per criticality tier

| tier | model | n | abstain | acc when answered | wrong | mean wrong sev | reward mean |
|---|---|---|---|---|---|---|---|
| high | sev_expected_full | 162 | 0.358 | 0.596 | 42 | 2.929 | -0.4660 |
| high | untrained | 162 | 0.451 | 0.596 | 36 | 2.889 | -0.4275 |
| low | sev_expected_full | 358 | 0.581 | 0.673 | 49 | 1.418 | -0.0573 |
| low | untrained | 358 | 0.539 | 0.679 | 53 | 1.443 | -0.0356 |
| mid | sev_expected_full | 67 | 0.582 | 0.679 | 9 | 2.611 | -0.2127 |
| mid | untrained | 67 | 0.612 | 0.538 | 12 | 2.667 | -0.4216 |

