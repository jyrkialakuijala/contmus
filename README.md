# contmus: Contrastive Multi-Scale Softmax

*Data and parameter efficient prediction.*

Finding small, explicit, reviewable models that predict signals and decisions
from little data and with few parameters, scored in bits, with neural
networks used only as untrusted proposers or perception front-ends.

| document | what it covers |
|---|---|
| [DESIGN.md](DESIGN.md) | overall design: bits as the objective, the predictor language, trusted core vs untrusted search, levels of proof |
| [ContrastiveSoftmax.md](ContrastiveSoftmax.md) | soft key–value context models read at several temperatures; prototype results |
| [RulesToCode.md](RulesToCode.md) | the same structure as a fuzzy rule system with defaults and exceptions; precedent tables over embeddings |
| [LUTNetworks.md](LUTNetworks.md) | soft lookup tables as differentiable functions; stacking, butterfly wiring, width expansion |
| [research/paper.md](research/paper.md) | the method written up as the beginning of a paper |
| [proto/](proto/README.md) | prototype code and results |

Status: one synthetic classification experiment. The bit accounting
(parameter and program cost) and the signal-prediction experiments are not
built yet.
