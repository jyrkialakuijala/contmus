# contmus: Contrastive Multi-Scale Softmax

*Data and parameter efficient prediction.*

Finding small, explicit, reviewable models that predict signals and decisions
from little data and with few parameters, scored in bits, with neural
networks used only as untrusted proposers or perception front-ends.

| document | what it covers |
|---|---|
| [STORY.md](STORY.md) | plain-language intro (linear vs logistic regression, softmax subtleties), how the project shifted to SSLR on BGE/MiniLM, and explainability |
| [DESIGN.md](DESIGN.md) | overall design: bits as the objective, the predictor language, trusted core vs untrusted search, levels of proof |
| [ContrastiveSoftmax.md](ContrastiveSoftmax.md) | soft key–value context models read at several temperatures; detailed experiment log |
| [RulesToCode.md](RulesToCode.md) | the same structure as a fuzzy rule system with defaults and exceptions; precedent tables over embeddings |
| [LUTNetworks.md](LUTNetworks.md) | soft lookup tables as differentiable functions; stacking, butterfly wiring, width expansion |
| [research/paper.md](research/paper.md) | the method and empirical findings written up as a draft paper |
| [research/idea_trials.md](research/idea_trials.md) | pre-registered predictions vs measured results across the 78-idea MTEB improvement search |
| [research/synthesis_2026-12-15.md](research/synthesis_2026-12-15.md) | dump audit, exact full-grid BMA + fairness controls, winning-bank complementarity, and ablations |
| [research/search_status.md](research/search_status.md) | current queue state and how to resume the benchmark workers |
| [proto/](proto/README.md) | prototype code, MTEB/multilingual/LM harnesses, and results |

Status: evaluated on a synthetic Bayes-floor task, Banking77, NLU++, 100 MTEB
classification tasks (with ablations, exact full-grid BMA, and a 78-idea
improvement search), 29 encoders, multilingual benchmarks, images, tabular data,
and language-model experiments (kNN-LM and TinyLM). Next steps: running the
multi-bank BMA combinations (`500`–`506`), full two-part MDL bit accounting, and
continuous signal-prediction experiments.

License: [Apache License 2.0](LICENSE).
