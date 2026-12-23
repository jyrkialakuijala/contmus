# Does MPNet add to 619 + e5?

**Decision.** Keep `619 + e5` as the general default. MPNet improved both development splits and the non-legal pool. Its gain on the 30 legal tasks was 0.000524 bits per row, with lower accuracy. The [per-task scores](../proto/results/mpnet_extension.json) cover every comparison below.

## Plan fixed before scoring

Primary comparison adds j_mpnet to 619c + j_e5 with uniform family priors and the existing five-fold evidence weights. Screen on BGE split 0, check split 1 and nl_bge as previously explored data. Report paired bits per row with and without Diversity. Require at least 0.002 bits gain without Diversity on development split 0, negative differences on the two checks and a negative difference with a two-sided sign test p < 0.05 on the fresh pool to recommend the change.

Reserve unused LegalBench candidates available locally, removing previously seen normalized texts and duplicates. Keep tasks with 40–99 distinct remaining examples and at least 8 per class. Use the existing seed-7 permutation and half split. These test small-sample transfer within known domains. Secondary comparison adds a jointly fitted BGE + e5 + MPNet family on the fresh pool. The existing j_all runs use different sets of encoders and cannot serve as this control.

## Results

Lower bits per test row is better. Each task has equal weight. Changes use unrounded task scores. Wins and losses exclude changes of at most 0.000001 bits in magnitude.

| Pool | Baseline | Add MPNet | Change | Wins / losses / ties |
|---|---:|---:|---:|---:|
| Development 0 | 0.411163 | 0.404337 | −0.006827 | 66 / 22 / 12 |
| Development 0 without Diversity | 0.429242 | 0.422055 | −0.007186 | 66 / 22 / 7 |
| Development 1 | 0.408721 | 0.403182 | −0.005539 | 61 / 25 / 14 |
| Development 1 without Diversity | 0.426545 | 0.420715 | −0.005831 | 61 / 25 / 9 |
| Previously evaluated non-legal | 0.603128 | 0.597618 | −0.005509 | 15 / 3 / 6 |
| Fresh small legal | 0.807402 | 0.803562 | −0.003839 | 4 / 0 / 0 |

The seven-family model clears the development threshold and improves both checks. It remains experimental. Only four of 16 locally available unused candidates passed the filters. Even a perfect sign record gives p = 0.125. All four belong to the same broad legal cluster, so a clustered standard error is unavailable. JCrewBlocker accounts for 87% of the summed improvement. The other three average a 0.00064-bit gain. The secondary jointly fitted triple reached 0.805489 bits, also improving all four. These results do not establish which approach generalizes better.

The two development splits reuse tasks. The non-legal pool previously informed encoder comparisons. The extra MPNet family requires one additional encoder pass and one additional family fit. Use 619 + e5 as the default until a larger independent evaluation.

## Reproduction

From proto with the project environment active and the original caches available, run the following. The additional pool uses the local Arrow snapshots, normalized text deduplication against development, legal, non-legal and multilingual pools, and within-pool deduplication. The four retained tasks have 58, 58, 54 and 51 rows. The scripts use the converged joint and ricci families on the new and non-legal pools, corresponding to jc and rc on development.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=12 python prep_small_legal.py
python family_dump.py --jobs 4 --converged --only LR,lexlr,tot,joint,ricci small_legal:0
python family_dump.py --jobs 4 --set enc2 --only j_e5,j_mpnet,j_all small_legal:0
python mpnet_extension.py bge:0 bge:1 nl_bge:0 small_legal:0 --output results/mpnet_extension_initial.json
python portfolios.py bge:0 --pairs 619c+e5+mpnet:619c+e5
```

The secondary j_all comparison assumes only e5 and MPNet are cached as additional encoders for the Small_ tasks.

## Follow-up on the existing 30 legal tasks

Before scoring, keep the same seven-family candidate and compare against the existing 619 + e5 dumps on new:0. Use all 30 tasks, plus the 29 excluding Diversity, with no tuning. Report task wins, losses and ties, family-clustered uncertainty and the change by family. This is a transfer check on a previously used pool. It cannot satisfy the independent confirmation criterion above.

### Legal transfer results

All 30 fits completed. Adding MPNet reduced mean loss from 0.329776 to 0.329252 bits per row (−0.000524 ± 0.001462, 18 wins, 11 losses and one tie, two-sided sign p = 0.265). Without Diversity the change was −0.000542 ± 0.001511. The uncertainties use the family-clustered standard errors from added_family.py. The standard portfolio report applies an additional small-cluster correction. Mean accuracy decreased from 91.36% to 91.14%.

| Family | Tasks | Change in bits |
|---|---:|---:|
| CUAD | 8 | −0.004521 |
| ContractNLI | 2 | +0.000382 |
| Diversity | 1 | 0.000000 |
| LearnedHands | 4 | −0.003459 |
| OPP115 | 3 | +0.004762 |
| SCDBP/SCDD | 6 | +0.000011 |
| Other legal | 6 | +0.003195 |

Keep 619 + e5 as the general default. The legal gain is small relative to its uncertainty and the extra encoder cost. The largest regressions were OPP115UserChoiceControl (+0.02429) and Overruling (+0.02208). The family results are descriptive and should not be used to select an encoder on these test labels.

To reproduce from proto with the existing legal task and e5 caches, run

```sh
HF_HUB_OFFLINE=1 python embed_more.py mpnet --ref new --device cuda
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python family_dump.py --jobs 12 --set mpnet new:0
python mpnet_extension.py bge:0 bge:1 nl_bge:0 small_legal:0 new:0 --output results/mpnet_extension.json
python portfolios.py new:0 --pairs 619+e5+mpnet:619+e5
```

The supplemental MPNet dumps live in results/families_mpnet. The original e5 dumps remain unchanged.
