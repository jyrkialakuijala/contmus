# Sources for a test on texts newer than the language model

2026-12-31. A proposal: nothing has been downloaded beyond counts and samples. Counts are from the services' own interfaces.

**Why:** blending the local language model into the champion gained 0.0261 ± 0.0107 bits on 25 fresh tasks, but the model may have read those public datasets. Its weights were published on 2026-12-03, and the encoders between 2023 and January 2024. Texts written from **2026-12-04** on cannot have been in the training data of any of them.

## Proposed tasks

The labels come from authors, editors or officials. Whatever states the label is removed from the text.

| # | Source | Task | Texts since 4 December | Kind |
|---:|---|---|---|---|
| 1 | Wikipedia deletion discussions | position of a comment: keep, delete, merge, redirect | 63 to 129 discussions on each of 3 sampled days; 91 to 101 positions in the first 40 of each | judgement |
| 2 | Wikipedia "In the news" candidates | support or oppose | 96 on the current page; may be too few | judgement |
| 3 | GitHub issues | bug, enhancement, question, documentation | 1262327 / 1190140 / 23806 / 136833 | judgement |
| 4 | PubMed structured abstracts | role of a sentence | 41874 abstracts | judgement |
| 5 | PubMed | trial, case report or review | 759 / 4051 / 14362 | document type |
| 6 | ClinicalTrials.gov | interventional or observational | 2603 / 797 | document type |
| 7 | US Federal Register | rule, proposed rule or notice | 231 / 142 / 1568 | document type |
| 8 | US Federal Register | issuing agency, 8 largest | 112 to 275 each | topic |
| 9 | GOV.UK | document type from title and summary | 177 to 1378 for each of 12 types | document type |
| 10 | UK Parliament written questions | department asked, 12 largest | 5342 questions | topic |
| 11 | arXiv | main field | 2236 in cs.CL alone | topic |
| 12 | arXiv | subfield within computer science | as above | topic, hard |
| 13 | bioRxiv | subject, up to 26 classes | 4106 new papers | topic |
| 14 | medRxiv | subject | 1250 new papers | topic |
| 15 | Stack Exchange | which of about 8 sites | 654 on the largest, 45 to 457 on most others | topic |

15 tasks from 11 services. Tasks of one service count as one source in the errors.

## Design

- **Old twin of every task:** the same source, labels and sizes from December 2022, which the language model may have read. If the gain is as large on new texts as on old ones, it does not come from memory.
- **Rows:** up to 1000 training and 1000 test rows, at least 10 rows for each class, no copies between the halves. Comments of one Wikipedia discussion stay in one half.
- **Frozen:** champion, prompt and weight 0.10 as in `proto/fresh_llm.py`. Class names and the plan are committed before any score.
- **Passes** if the gain on the new texts is at least 0.005 bits with a two-sided sign test p < 0.05. **Memory is suspected** if the gain on old texts is larger by more than 0.01 bits, with the 95 % interval excluding zero.
- **Cost:** up to 30000 questions, about 8 hours at 1 s each if nobody else uses the box; embeddings on the graphics card under 14 GB.

## Limits

- Only 4 tasks need judgement, where the gain was largest before. The mean may come out smaller for that reason alone; the old twins show whether it does.
- With 15 tasks the test may end undecided: at the earlier spread of 0.044 bits per task the standard error is about 0.011.
- A PubMed record or a paper can be new while its text was public earlier, for example as a preprint. Such records are filtered by their first public date where one is given.
- Some new texts are themselves written with language models.
- Texts stay on this computer and are not committed; user names are removed. Terms read so far (2026-12-31): arXiv titles and abstracts are free to use (CC0), and Stack Exchange texts are CC BY-SA 4.0. bioRxiv offers its articles for text mining. GitHub allows research use of public, non-personal information only if resulting publications are open access. The page of the National Library of Medicine leaves the copyright of PubMed abstracts to the user. The other services still have to be read.

## Looked at and left out

- **Reviews with stars:** the Steam and App Store addresses tried returned no reviews.
- **Consumer complaints (CFPB) and court decisions (CourtListener):** access refused without an account or for programs.
- **Datasets labelled by annotators:** a search found none made from texts after 3 December. [TruthStance](https://arxiv.org/html/2602.14406v1) (February 2026) and [StanceEval 2026](https://arxiv.org/pdf/2610.03215) are newer than the encoders but older than the language model.
