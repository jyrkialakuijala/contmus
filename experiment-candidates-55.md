# Candidate experiments from a panel of 55 experts

2026-12-30. The panel made 385 proposals. Merging the duplicates left **181 different experiments**, all listed below. I ran the first tests of several of them on stored data, and those results changed the order of what to do next.

## What I would do next

1. **Add the local language model to the classifier** ([83](#experiment-83)). This is the largest gain in sight: −0.0131 ± 0.0028 bits on development tasks, from answers that were already stored. It must now be repeated on tasks where the language model has not been asked, and best on texts it cannot have read ([37](#experiment-37)).
2. **Fit plain logistic regression on the champion's own inputs** ([2](#experiment-2), [98](#experiment-98)). The headline compares the champion on three encoders with logistic regression on one. Nobody knows how much of the 0.15 bits comes from the neighbour readings. The first test is one new fit for each of the 29 fresh tasks.
3. **Correct the missing vote in the training readings** ([97](#experiment-97)). A training row sees its own class one row short, while a test row sees every class whole. 17 of the 55 experts found this independently. It should matter most for small classes.
4. **Put English translations into the English encoder's slot for Swahili** ([133](#experiment-133)). The first test is two fits on embeddings that are recorded as stored.
5. **Take the answers out of the Diversity texts and refit** ([1](#experiment-1)). Until then, report means without these tasks, and do not call them a test of rules.
6. **Split legal tasks by contract** ([6](#experiment-6), [14](#experiment-14)). The legal held-out pool is less independent than the documents suggest (quick check 4).
7. **Give the layer-16 block its missing control** ([161](#experiment-161)). That block is centred and the final layer is not, so depth and centring were never separated.
8. **Remove parts of the fused family one at a time** ([160](#experiment-160)). It has nine parts and may not need them all. This decides what a packaged classifier must contain.
9. **Compare with a properly fine-tuned encoder** ([3](#experiment-3)). This is the rival that readers will ask about; only a very small encoder has been tuned so far.
10. **Build one new sealed pool with texts newer than the encoders** ([5](#experiment-5), [4](#experiment-4)). 12 experts asked for it. All claims from the points above can be tested on it at once, so it should come after them.

Points 1, 2, 3, 4, 7 and 8 need the graphics card or the local language model. Points 5 and 6 are mostly processor work.

**What I would not spend time on:** better weighting of the seven families ([86](#experiment-86), [95](#experiment-95), [132](#experiment-132)) where quick check 3 shows almost nothing left to gain, and recalibration ([91](#experiment-91)), which the checker gives an 8 % chance because earlier attempts failed.

## What the quick checks showed

No model was trained for these. Rerun them with `python candidate_checks.py` in `proto/`.

**1. The local language model adds information that the encoders lack.** Its stored answers (run 336, eight labelled examples in the prompt) were multiplied into the probabilities of the fused family `j_me5l_m3_tap`, with one weight learnt on the other task families.

| Blended into the fused family | Change in bits | Tasks better / worse |
|---|---:|---:|
| Language model with 8 examples | **−0.0131 ± 0.0028** | 80 / 19 |
| Language model without examples | −0.0027 ± 0.0011 | 59 / 40 |
| Control: words-only model | 0 | weight 0 chosen |
| Control: the same answers, shuffled | +0.0007 ± 0.0004 | 2 / 12 |

29 of 35 task families improve, and the gain is the same without Diversity. Earlier the language model was only tested as a rival, where it lost clearly. Limits: these are development tasks, only the first 150 test rows of each, and the language model may have read these public datasets.

**2. The Diversity tasks state their own answer.** Every text ends with sentences such as "The parties are diverse. The Amount-in-controversy was not met." The label is 1 exactly when neither contains "not": 1836 of 1836 rows. The notes explain these tasks by state names and dollar amounts, which is not needed.

**3. Better family weighting cannot gain much.** Choosing the best family for each task with sight of the test labels would gain only 0.001 to 0.009 bits. Weights learnt on half of the test rows did worse than the fused family alone in six of seven pools; the exception is the multilingual pool with BGE-M3 as its own encoder. The evidence is overconfident (a lead of 3 to 10 nats promises at least 95 % and is right in 79 %), but softening it does not help on average. I also told the panel that one family has over 0.99 of the weight on most tasks. That is true for the fresh (79 %) and multilingual (91 %) tasks, but not for the development tasks (31 %) or the older held-out pools (44 %).

**4. The legal held-out pool shares its texts with the development tasks.** In 23 of its 30 tasks, 60 to 100 % of the texts also occur in a development task, with a different question asked about them. The non-legal and fresh pools share almost nothing. So the legal results show that the method carries over to new questions, not to new documents. Within single tasks, 26 of 230 have near-copies in training for over 10 % of their test rows.

**5. Silently removed test rows matter little.** The loader drops test rows whose class has no training row. Only 6 of 257 tasks lose 5 or more rows; the worst is IFlyTek with 4.5 %.

## How the list was made

- **Panel:** Lenses wrote 55 experts for this project, from kernel methods to law, linguistics and labelling work. Each read a frozen copy of the project with its notes on earlier trials, and proposed 7 experiments.
- **Not a normal Lenses review:** `lenses review` looks for defects and tries to refute each finding, which would reject most ideas for experiments. I used its panel with a question about experiments instead.
- **Merging:** I merged duplicates by hand.
- **Checking:** separate checkers looked up every merged experiment in the project's records and code. They found an earlier related trial for 90 and none for 91; no experiment was judged an exact repeat. A program confirmed that all 172 quotations from the records exist. I did not check the other statements one by one.
- **Limits:** experts and checkers are language models. Their gains and chances are guesses, and agreement between experts is weaker evidence than it looks, because they all read the same briefing.
- **Raw material:** all 385 proposals and the checks are in [research/experiment-candidates-55.json](research/experiment-candidates-55.json).

## All 181 experiments at a glance

Sorted by area, then by value. **Experts**: how many of the 55 proposed it. **Value** (1 to 5) and **chance** (of meeting its success mark) are the checkers' guesses, made before the quick checks. **Bits** is the guessed mean change; negative is better, and 0 often means that the experiment measures something else.


**Benchmarks and statistics**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [1](#experiment-1) | Do the Diversity texts already state their own answer? | 6 | 5 | 85 % | 0 | hours |
| [2](#experiment-2) | Same inputs without neighbour readings: is the gain method or encoders? | 5 | 5 | 80 % | −0.0180 | hours |
| [3](#experiment-3) | Frozen champion against fairly tuned base-size encoders and SetFit | 2 | 5 | 65 % | −0.0100 | days |
| [4](#experiment-4) | One sealed new pool with a fixed testing order | 1 | 5 | 40 % | +0.0005 | days |
| [5](#experiment-5) | New pool of texts dated after the encoders, with matched older texts | 12 | 4 | 85 % | −0.0350 | days |
| [6](#experiment-6) | Hold out whole source documents instead of single rows | 9 | 4 | 35 % | +0.0040 | days |
| [7](#experiment-7) | Measure score noise from fold seed, row order and encoder precision | 7 | 4 | 75 % | −0.0007 | a day |
| [8](#experiment-8) | Measure how much remaining loss is disagreement between human raters | 7 | 4 | 60 % | 0 | days |
| [9](#experiment-9) | Count and score the test rows whose class was silently removed | 4 | 4 | 90 % | +0.0200 | hours |
| [10](#experiment-10) | Is one fused family no worse than the seven-family champion? | 4 | 4 | 70 % | +0.0005 | days |
| [11](#experiment-11) | Price list: tasks, rows and splits needed to resolve 0.002 bits | 3 | 4 | 60 % | 0 | hours |
| [12](#experiment-12) | How much human review does the champion's gain save? | 3 | 4 | 50 % | 0 | hours |
| [13](#experiment-13) | Do rare classes share in the champion's gain? | 2 | 4 | 25 % | 0 | hours |
| [14](#experiment-14) | Measure which tasks in all pools share the same documents | 1 | 4 | 80 % | 0 | hours |
| [15](#experiment-15) | Table of remaining headroom per task and per research direction | 1 | 4 | 65 % | 0 | hours |
| [16](#experiment-16) | Do the gains hold on never-used rows of the same tasks? | 1 | 4 | 55 % | 0 | days |
| [17](#experiment-17) | Do rewritten article siblings across the split explain the OneStopEnglish gain? | 1 | 4 | 40 % | 0 | a day |
| [18](#experiment-18) | Split by whole templates instead of rows and re-rank the models | 1 | 4 | 35 % | 0 | days |
| [19](#experiment-19) | Re-test headline claims by source and measure the pass rule's error rate | 1 | 4 | 30 % | 0 | hours |
| [20](#experiment-20) | Does hidden shared origin between training and test inflate the gains? | 1 | 4 | 25 % | 0 | a day |
| [21](#experiment-21) | Which test rows decide the champion's gains, small effects and recorded losses? | 3 | 3 | 75 % | 0 | hours |
| [22](#experiment-22) | Labels planted on real embeddings: how many bits are still learnable? | 3 | 3 | 60 % | 0 | days |
| [23](#experiment-23) | Split benchmark noise into sources, training draws, folds and test rows | 3 | 3 | 50 % | 0 | days |
| [24](#experiment-24) | False positive rate of the project's confirmation rule | 2 | 3 | 75 % | 0 | hours |
| [25](#experiment-25) | Plant faults in each stage and see which tests notice | 1 | 3 | 75 % | 0 | a day |
| [26](#experiment-26) | Do the headline results hold on data licensed for commercial use? | 1 | 3 | 55 % | 0 | hours |
| [27](#experiment-27) | Is the layer 16 gain depth or merely extra weight on one encoder? | 1 | 3 | 50 % | −0.0030 | a day |
| [28](#experiment-28) | Are the champion's costliest errors wrong predictions or doubtful labels? | 1 | 3 | 45 % | 0 | days |
| [29](#experiment-29) | Plan pool sizes from source, task, split and test-row variance | 1 | 3 | 40 % | 0 | hours |
| [30](#experiment-30) | Random labels, shuffled encoders and planted signal through the whole champion | 1 | 3 | 30 % | 0 | a day |
| [31](#experiment-31) | How many training labels are the large encoders worth? | 1 | 3 | 25 % | 0 | a day |
| [32](#experiment-32) | Test five shelved small gains as one bundle on the fused family | 1 | 3 | 20 % | −0.0020 | days |
| [33](#experiment-33) | Does the encoding path (precision, batching, version) change scores? | 3 | 2 | 85 % | +0.0002 | hours |
| [34](#experiment-34) | Do recorded verdicts survive other averages and a class-prior scale? | 2 | 2 | 80 % | 0 | hours |
| [35](#experiment-35) | A small weighted task panel to replace the 100 development tasks | 2 | 2 | 25 % | 0 | hours |
| [36](#experiment-36) | Which old verdicts could change under the corrected leave-one-out prior? | 2 | 2 | 12 % | 0 | a day |
| [37](#experiment-37) | Check whether the local language model has memorised the benchmark rows | 1 | 2 | 50 % | 0 | days |
| [38](#experiment-38) | Score the project's own forecasts and the shrinkage of first results | 1 | 2 | 30 % | 0 | hours |
| [39](#experiment-39) | How many independent directions do the recorded trials really contain? | 1 | 2 | 30 % | 0 | hours |
| [40](#experiment-40) | Estimate label error with several raters, checked on annotator votes | 1 | 2 | 20 % | 0 | days |
| [41](#experiment-41) | Forecast a new pool's gain from task features before scoring | 1 | 2 | 15 % | 0 | hours |
| [42](#experiment-42) | Choose new test tasks where the champion is forecast to lose | 1 | 2 | 5 % | 0 | weeks |
| [43](#experiment-43) | Does the mix of task types explain the larger gain on fresh tasks? | 1 | 1 | 15 % | 0 | a day |

**Explanation and use by people**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [44](#experiment-44) | Do the five displayed neighbours really drive the prediction? | 9 | 5 | 65 % | 0 | a day |
| [45](#experiment-45) | Measure the gap between leave-one-out training readings and full-memory test readings | 4 | 4 | 75 % | 0 | hours |
| [46](#experiment-46) | Does deleting a training row really remove it from the model? | 2 | 4 | 65 % | 0 | a day |
| [47](#experiment-47) | Planted labels: do neighbour readings gain when the truth is linear? | 2 | 4 | 65 % | 0 | a day |
| [48](#experiment-48) | Trace large losses and encoder gains to training rows and sibling groups | 2 | 4 | 40 % | 0 | days |
| [49](#experiment-49) | Can a language model reader correct the champion's doubtful rows? | 1 | 4 | 25 % | −0.0050 | days |
| [50](#experiment-50) | What does a simplified probability display cost in bits? | 4 | 3 | 50 % | +0.0200 | hours |
| [51](#experiment-51) | Do shown predictions and neighbours mislead human reviewers? | 3 | 3 | 45 % | 0 | weeks |
| [52](#experiment-52) | Can a newcomer choose the right model from the README alone? | 2 | 3 | 50 % | 0 | a day |
| [53](#experiment-53) | What removing one training row changes, split into separate routes | 1 | 3 | 45 % | 0 | days |
| [54](#experiment-54) | How often do retrained or equally good models change their answers? | 1 | 3 | 25 % | 0 | a day |
| [55](#experiment-55) | Rebuild the fused family from its written description alone | 3 | 2 | 75 % | 0 | days |
| [56](#experiment-56) | Do a few hub rows cause errors in the fused model? | 3 | 2 | 12 % | 0 | hours |
| [57](#experiment-57) | How many distinct predictors stand behind the project's model names? | 2 | 2 | 45 % | 0 | hours |
| [58](#experiment-58) | Which confusing project terms cause wrong decisions by readers? | 2 | 2 | 35 % | 0 | a day |
| [59](#experiment-59) | Can readers see one bit of difference in displayed confidence? | 1 | 2 | 50 % | 0 | days |
| [60](#experiment-60) | Time a person labelling hard and easy rows, blocked or interleaved | 1 | 2 | 40 % | 0 | a day |
| [61](#experiment-61) | Do the eight most influential training rows teach a reader the task? | 1 | 2 | 15 % | 0 | days |
| [62](#experiment-62) | Does a clear display matter more than a better model for decisions? | 1 | 2 | 10 % | 0 | weeks |
| [63](#experiment-63) | Is a small explanation card read as well as a full one? | 1 | 1 | 40 % | 0 | weeks |
| [64](#experiment-64) | Do easy rows mixed into a review queue keep reviewers accurate? | 1 | 1 | 5 % | 0 | weeks |

**Active learning, noise and drift**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [65](#experiment-65) | Fixed labelling budget: second opinions or new rows? | 3 | 4 | 30 % | 0 | days |
| [66](#experiment-66) | Planted label errors: damage by error shape, finding them, undoing them | 2 | 4 | 55 % | −0.0100 | days |
| [67](#experiment-67) | Train and score on real annotator votes, and compare with uniform label flips | 2 | 4 | 50 % | −0.0150 | days |
| [68](#experiment-68) | Why did active learning lose: outlier tasks, borrowed penalties or skewed classes? | 2 | 4 | 35 % | −0.0060 | a day |
| [69](#experiment-69) | Does textbook class prior correction work on the champion's stored probabilities? | 1 | 4 | 70 % | −0.0500 | hours |
| [70](#experiment-70) | Enrich the rare critical class when labelling, then correct its prevalence | 1 | 4 | 55 % | −0.0040 | days |
| [71](#experiment-71) | Score re-encoded queries against the cached fit, with planted encoder faults | 3 | 3 | 75 % | 0 | a day |
| [72](#experiment-72) | How often does a claimed saving in labels appear by chance? | 1 | 3 | 65 % | 0 | days |
| [73](#experiment-73) | Do redundant encoders protect against altered test text? | 1 | 3 | 45 % | 0 | days |
| [74](#experiment-74) | Do novel rows and disputed rows need different actions? | 1 | 3 | 35 % | 0 | days |
| [75](#experiment-75) | Reviewers who accept wrong suggestions: self-confirming label errors in training | 1 | 3 | 35 % | +0.0050 | days |
| [76](#experiment-76) | Active learning with a budget in minutes and a fallible annotator | 3 | 2 | 20 % | −0.0030 | days |
| [77](#experiment-77) | Do human time and error rise with model uncertainty on CIFAR-10H? | 1 | 2 | 55 % | 0 | a day |
| [78](#experiment-78) | Annotator-time break-even between margin and random label selection | 1 | 2 | 40 % | 0 | a day |
| [79](#experiment-79) | Detect and repair a planted change of label definition during annotation | 1 | 2 | 35 % | −0.0200 | a day |
| [80](#experiment-80) | Replay stored trials to learn a cheap, safe order of testing | 1 | 2 | 35 % | 0 | hours |
| [81](#experiment-81) | Two-class answers from annotators as split labels in loss and memory | 1 | 2 | 15 % | −0.0050 | days |
| [82](#experiment-82) | Soften the most harmful training labels after a language model check | 1 | 2 | 5 % | 0 | days |

**Calibration and evidence weighting**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [83](#experiment-83) | Blend stored language-model answers with the champion and measure shared error | 2 | 5 | 27 % | −0.0030 | hours |
| [84](#experiment-84) | Do classes missing from a fold corrupt the evidence for penalties and families? | 4 | 4 | 30 % | −0.0020 | a day |
| [85](#experiment-85) | Share of texts handled without review at a promised error rate | 2 | 4 | 45 % | 0 | hours |
| [86](#experiment-86) | Ceiling on what any reweighting of the seven stored families could gain | 2 | 4 | 20 % | 0 | hours |
| [87](#experiment-87) | Do neighbour readings give rare classes too much probability on test rows? | 1 | 4 | 35 % | 0 | hours |
| [88](#experiment-88) | Do the evidence odds between families come true on test rows? | 3 | 3 | 70 % | 0 | hours |
| [89](#experiment-89) | Do evidence weights still work best with only 50 to 200 rows? | 1 | 3 | 20 % | −0.0020 | days |
| [90](#experiment-90) | Plain stacking and neighbour voting on the champion's encoders as a baseline | 1 | 3 | 12 % | +0.0120 | a day |
| [91](#experiment-91) | Is the champion miscalibrated, and can one shared map correct it? | 4 | 2 | 8 % | −0.0007 | hours |
| [92](#experiment-92) | How fragile is the winning family: fold seed, single labels, few rows | 2 | 2 | 35 % | 0 | a day |
| [93](#experiment-93) | Replace the seven families by block-scale settings of one fused model | 1 | 2 | 20 % | −0.0010 | days |
| [94](#experiment-94) | Does the spread over refits predict errors beyond the probability itself? | 1 | 2 | 20 % | 0 | hours |
| [95](#experiment-95) | One log-linear family-combining rule learnt across all tasks | 1 | 2 | 12 % | −0.0010 | a day |
| [96](#experiment-96) | Exact posterior sampling as a ceiling for averaging within the fused family | 1 | 2 | 12 % | 0 | days |

**Many classes and label structure**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [97](#experiment-97) | Give every class the same missing vote in leave-one-out readings | 17 | 5 | 35 % | −0.0060 | a day |
| [98](#experiment-98) | Add a twin of the fused model without any neighbour readings | 3 | 4 | 50 % | −0.0020 | a day |
| [99](#experiment-99) | Do class names help by meaning, and how many rows are they worth? | 2 | 4 | 70 % | −0.0100 | a day |
| [100](#experiment-100) | Is it many classes or many tiny classes that make readings hurt? | 2 | 4 | 45 % | 0 | a day |
| [101](#experiment-101) | How many labelled rows is a new class's description worth? | 1 | 4 | 45 % | −0.0100 | days |
| [102](#experiment-102) | Let evidence choose how strongly the neighbour readings count | 2 | 3 | 25 % | −0.0040 | a day |
| [103](#experiment-103) | Do top-five label shortlists hide the rare classes from annotators? | 1 | 3 | 42 % | 0 | hours |
| [104](#experiment-104) | Split classes by coin flips to price the number of classes exactly | 1 | 3 | 30 % | 0 | a day |
| [105](#experiment-105) | Merge classes before or after training: does the answer agree? | 1 | 3 | 30 % | −0.0020 | a day |
| [106](#experiment-106) | Cut one class at a time to find when neighbour readings start helping | 1 | 3 | 25 % | 0 | days |
| [107](#experiment-107) | Count and remove the old split's hidden filter on rare classes | 1 | 3 | 20 % | −0.0010 | hours |
| [108](#experiment-108) | Shrink many-class logistic regression towards a pooled-covariance discriminant | 1 | 3 | 12 % | −0.0020 | a day |
| [109](#experiment-109) | Do leftover classes such as 'other' explain the champion's losses? | 1 | 2 | 20 % | −0.0005 | hours |

**Kernel and geometry**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [110](#experiment-110) | Replace the readings by one multinomial kernel logistic regression | 3 | 4 | 17 % | +0.0080 | a day |
| [111](#experiment-111) | Price in bits of a memory limited to five shown precedents | 1 | 4 | 45 % | +0.0080 | days |
| [112](#experiment-112) | Ceiling map: how much can kernel settings still give the joint model | 1 | 4 | 15 % | 0 | a day |
| [113](#experiment-113) | How many smooth components of the sixteen temperature readings matter? | 7 | 3 | 60 % | +0.0010 | a day |
| [114](#experiment-114) | One neighbour bank on the summed distance instead of four banks | 2 | 3 | 35 % | +0.0030 | a day |
| [115](#experiment-115) | Test the 0.17 temperature law on data of known dimension | 1 | 3 | 75 % | 0 | hours |
| [116](#experiment-116) | Do training rows and new rows get the same neighbour readings? | 1 | 3 | 50 % | −0.0005 | hours |
| [117](#experiment-117) | Does the temperature ladder recover a planted distance scale? | 2 | 2 | 60 % | 0 | hours |
| [118](#experiment-118) | Re-test flexible level-weight ideas without the label-revealing prior | 2 | 2 | 8 % | 0 | a day |
| [119](#experiment-119) | One temperature rule for all encoders, or no own-encoder bank | 1 | 2 | 65 % | 0 | hours |
| [120](#experiment-120) | Extra bank on the joint distance of several encoders | 1 | 2 | 10 % | −0.0007 | hours |
| [121](#experiment-121) | One bank on a combined distance from several encoders, with few learned weights | 1 | 2 | 6 % | −0.0010 | days |

**Fitting and regularization**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [122](#experiment-122) | Collapse the averaged penalty settings into one coefficient set | 1 | 4 | 80 % | +0.0002 | hours |
| [123](#experiment-123) | Replace cross-validation by a few fixed penalty settings | 1 | 4 | 35 % | +0.0040 | hours |
| [124](#experiment-124) | One relative temperature profile with one gain per reading bank | 3 | 3 | 45 % | +0.0010 | a day |
| [125](#experiment-125) | Average the five cross-validation models with the full fit | 1 | 3 | 30 % | −0.0015 | a day |
| [126](#experiment-126) | Separate penalty strength for each feature block, pooled across tasks | 1 | 3 | 25 % | −0.0015 | days |
| [127](#experiment-127) | Score each label by refitting with the test row added under it | 2 | 2 | 6 % | +0.0050 | days |
| [128](#experiment-128) | Paper-derived limit tests for the reading core, and empty declared labels | 1 | 2 | 90 % | 0 | hours |
| [129](#experiment-129) | Duality gap for each fit, and the pull of the sum-to-one constraint | 1 | 2 | 85 % | 0 | a day |
| [130](#experiment-130) | Sensitivity of the fused model to its hand-set constants | 1 | 2 | 60 % | 0 | days |
| [131](#experiment-131) | Map the penalty and temperature optimum, including fold-seed noise | 1 | 2 | 50 % | +0.0010 | days |
| [132](#experiment-132) | Soften the averaging over penalty settings inside the single fused family | 1 | 2 | 7 % | −0.0005 | a day |

**Languages**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [133](#experiment-133) | English translations in the champion's English encoder slot, with native-text control | 4 | 5 | 60 % | −0.0400 | hours |
| [134](#experiment-134) | Fresh pool written in African languages, champion unchanged | 3 | 5 | 70 % | −0.0200 | days |
| [135](#experiment-135) | Do translated copies or new foreign rows give the pooling gain? | 1 | 4 | 65 % | −0.0400 | days |
| [136](#experiment-136) | Add the BGE-M3 layer-16 tap to the fused model outside English | 1 | 3 | 40 % | −0.0040 | days |
| [137](#experiment-137) | Split multilingual loss by sentence, category and language on parallel rows | 1 | 3 | 40 % | 0 | hours |
| [138](#experiment-138) | Shorter character n-grams or subword tokens for Chinese and Japanese text features | 1 | 3 | 35 % | −0.0040 | a day |
| [139](#experiment-139) | Spread of confidence across eight translations of the same row | 1 | 2 | 65 % | 0 | hours |
| [140](#experiment-140) | Resample the subword segmentation to see whether fragmentation costs bits | 1 | 2 | 12 % | −0.0020 | days |
| [141](#experiment-141) | Match class names to unlabelled clusters by optimal transport, in eight languages | 1 | 1 | 20 % | 0 | a day |

**Rules and language models**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [142](#experiment-142) | Language model writes small programs or questions as extra features | 5 | 4 | 25 % | −0.0030 | days |
| [143](#experiment-143) | Written class definitions as a shrinkage target or as a relay | 4 | 4 | 20 % | −0.0080 | days |
| [144](#experiment-144) | Language model or weak model as second opinion on selected rows | 3 | 4 | 30 % | −0.0030 | hours |
| [145](#experiment-145) | Plant known rules in real texts and grade each model stage | 1 | 4 | 60 % | 0 | a day |
| [146](#experiment-146) | Model-written example texts for classes with almost no rows | 1 | 4 | 40 % | −0.0100 | days |
| [147](#experiment-147) | Generated jurisdiction cases: is the rule learned or its vocabulary | 1 | 3 | 65 % | 0 | a day |
| [148](#experiment-148) | Hide one decisive clause in documents of growing length | 1 | 3 | 65 % | 0 | a day |
| [149](#experiment-149) | Language model as fallible annotator of unlabelled rows | 1 | 2 | 12 % | −0.0040 | weeks |
| [150](#experiment-150) | Label-blind short gist of long texts as a second view | 1 | 2 | 8 % | −0.0010 | days |

**Scale and cost**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [151](#experiment-151) | Does the readings' gain and fixed backoff hold at 8000 training rows? | 3 | 4 | 45 % | −0.0010 | days |
| [152](#experiment-152) | One-encoder edition: a single family on BGE-M3 or multilingual-e5-large, with measured cost | 1 | 4 | 45 % | +0.0100 | days |
| [153](#experiment-153) | Send only uncertain texts to the two large encoders | 1 | 4 | 35 % | +0.0080 | hours |
| [154](#experiment-154) | Drop BGE and BGE-M3: multilingual-e5-large with its layer-16 tap only | 1 | 4 | 35 % | +0.0080 | days |
| [155](#experiment-155) | Shortest definition of the fused family that keeps its score | 1 | 4 | 35 % | +0.0020 | days |
| [156](#experiment-156) | Trace a one-text-at-a-time classifier against recorded predictions, stage by stage | 1 | 3 | 75 % | 0 | hours |
| [157](#experiment-157) | Learn penalty weights across tasks and skip per-task cross-validation | 1 | 3 | 35 % | +0.0020 | a day |
| [158](#experiment-158) | Fit label-free preprocessing once instead of in every fold | 1 | 2 | 80 % | 0 | hours |
| [159](#experiment-159) | Replay champion fits without encoder libraries, on processor and graphics card | 1 | 1 | 80 % | 0 | hours |

**Encoders and layers**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [160](#experiment-160) | Which parts of the fused family can be removed without loss? | 5 | 5 | 60 % | +0.0010 | days |
| [161](#experiment-161) | Is the layer-16 gain due to depth, or to rescaling and pooling? | 9 | 4 | 25 % | 0 | hours |
| [162](#experiment-162) | Replace BGE and BGE-M3 by linear predictions from multilingual-e5-large | 4 | 3 | 12 % | +0.0040 | days |
| [163](#experiment-163) | Add neighbour readings on layer 16 of multilingual-e5-large | 2 | 3 | 20 % | −0.0010 | a day |
| [164](#experiment-164) | MPNet as third small encoder, retested on the fresh pool | 1 | 3 | 60 % | −0.0040 | hours |
| [165](#experiment-165) | Slow components across layer depth instead of a hand-picked layer 16 | 1 | 3 | 45 % | 0 | a day |
| [166](#experiment-166) | Leave prefix and special tokens out of the layer-16 average | 1 | 3 | 20 % | −0.0010 | hours |
| [167](#experiment-167) | Rank new encoders by how they align with the joint model's errors | 3 | 2 | 35 % | 0 | a day |

**Unlabelled data and adaptation**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [168](#experiment-168) | Cross-fitted low-rank tuning of multilingual-e5-large as extra voter or reading bank | 5 | 5 | 25 % | −0.0050 | days |
| [169](#experiment-169) | Fifty human labels plus machine-labelled texts instead of several hundred labels | 1 | 5 | 33 % | −0.0500 | days |
| [170](#experiment-170) | Ten thousand separate unlabelled rows: label spreading and mixture model, priced in labels | 2 | 4 | 20 % | −0.0020 | days |
| [171](#experiment-171) | Use sister contract tasks' labelled clauses as extra input columns | 4 | 3 | 17 % | −0.0040 | a day |
| [172](#experiment-172) | One small encoder trained once to imitate the three large encoders | 1 | 3 | 10 % | −0.0050 | weeks |
| [173](#experiment-173) | One low-rank adapter trained across tasks, then frozen for all | 3 | 2 | 8 % | 0 | weeks |
| [174](#experiment-174) | Linear map from Swahili sentence vectors to English BGE vectors | 2 | 2 | 6 % | −0.0030 | a day |
| [175](#experiment-175) | Rewrite legal clauses in another style to test reliance on drafting habits | 1 | 2 | 10 % | −0.0010 | weeks |

**Features and readings**

| | Experiment | Experts | Value | Chance | Bits | Effort |
|---:|---|---:|---:|---:|---:|---|
| [176](#experiment-176) | Character n-gram readings whose vocabulary and weights leave the row out | 5 | 4 | 15 % | −0.0008 | hours |
| [177](#experiment-177) | Long documents: is the gain from later text, attention or averaging? | 2 | 4 | 35 % | −0.0050 | a day |
| [178](#experiment-178) | Replace 64 signed neighbour weights by four plain non-negative votes | 2 | 4 | 30 % | +0.0050 | a day |
| [179](#experiment-179) | Keep a finished classifier alive under a different encoder by linear translation | 1 | 4 | 25 % | +0.0700 | a day |
| [180](#experiment-180) | Three or four temperatures per bank instead of sixteen | 3 | 3 | 45 % | +0.0015 | a day |
| [181](#experiment-181) | Which tasks can be solved without any content words? | 1 | 3 | 45 % | 0 | a day |

## The experiments in full

"Why" is the proposer's own expectation, not a finding. "Earlier work" is the closest record that a checker found.

### Benchmarks and statistics

<a id="experiment-1"></a>
#### 1. Do the Diversity texts already state their own answer?

6 experts · value 5 · chance 85 % · hours

- **Status:** First test run: confirmed. The label is exactly "neither verdict sentence contains *not*" in all 1836 rows of the six tasks. Left to do: delete the two sentences and refit.
- **Why:** The Diversity texts appear to tell the model the answer. The examples printed in research/analyses.md:157-169 (tasks 1 and 3) end with 'The parties are (not) diverse. The Amount-in-controversy was (not) met.', and all their printed labels equal the conjunction of those two sentences. I expect a one-line check for the word 'not' in those sentences to be nearly perfect, and the champion's low scores to collapse towards the class prior once the sentences are removed.
- **Design:** Extract the two verdict sentences from every row of the six Diversity tasks and tabulate the label against 'diverse and met'. Then make three text versions with the same rows and folds: original, verdict sentences removed, and only the verdict sentences; as control, remove the two residence sentences instead. Re-embed with BGE, e5-small, multilingual-e5-large with its layer 16 and BGE-M3 through prep_fresh.py, and score logistic regression, 619 + e5 and the champion with champion.py on splits 0 and 1. Run the same search for stated answers on the other LegalBench tasks, then correct the panel's briefing and reprint the headline means with this group marked.
- **Success and stop:** Proved if the two sentences alone give at least 99 % of labels in all six tasks and removing them costs the champion at least 0.3 bits on average. Rejected if they agree with under 90 % of labels or removal costs under 0.05 bits.
- **First test:** One regular expression over the cached texts of the six tasks, counting how often 'neither sentence is negated' equals the label.
- **Earlier work:** [research/idea_notes.md:225](research/idea_notes.md#L225) — The notes explain the Diversity labels by state names and amounts and never mention that the texts state both findings. Later trials replaced names and amounts (707) or flipped negations (709), but nobody removed or isolated the two verdict sentences.
- **Facts checked (confirmed in the files):** In research/analyses.md:157-169 all twelve printed texts contain both verdict sentences, and all six printed labels equal 'diverse and amount met'. Only tasks 1 and 3 are shown, so the rule for the other four is likely but unchecked; the sharp gain from sentence-wise reading (0.433 to 0.026 bits, idea_notes.md:874) fits it.

<a id="experiment-2"></a>
#### 2. Same inputs without neighbour readings: is the gain method or encoders?

5 experts · value 5 · chance 80 % · hours

- **Why:** Most of the headline gain comes from the encoders, not the readings. I expect tuned logistic regression on exactly the champion's inputs to recover at least 80% of the gap between LR on BGE (0.8141) and the champion (0.6639) on the 29 fresh tasks. The readings should be worth only about 0.01 to 0.02 bits.
- **Design:** Fit logistic regression on exactly the inputs of j_me5l_m3_tap (BGE, multilingual-e5-large, BGE-M3, half-weight layer 16, TF-IDF), with the same 5 folds and averaging over 21 penalties. Compare with the stored j_me5l_m3_tap scores on the fresh, non-legal, legal, second development split and multilingual pools. Add linear BGE plus TF-IDF to complete the two-by-two table, one arm with only the character readings, and one with a single temperature per encoder. Report by number of classes and with and without Diversity.
- **Success and stop:** The readings stand if the fused model beats its linear twin by more than 0.005 bits over the fresh, non-legal and legal pools, with a source-clustered 95 % interval excluding 0 and the same sign in each pool. They are not needed if the gain is under 0.002 bits.
- **First test:** Fit only the linear twin on the 29 fresh tasks and compare it with the stored j_me5l_m3_tap scores in proto/results/champion_fresh.json.
- **Earlier work:** [research/synthesis_2026-12-15.md:92](research/synthesis_2026-12-15.md#L92) — Removing the readings was tested only with one BGE encoder; at equal data the readings gave -0.0191 (research/idea_notes.md:723). It was never done inside the fused model on matching inputs, solver and folds.
- **Facts checked (confirmed in the files):** The headline comparison uses logistic regression on BGE only (proto/champion.py:210). The near-match is a ridge model at 0.4166 on 99 tasks against 0.3945 on 100 (research/idea_notes.md:1223 and 1178). A further hint: a similar linear mix without English BGE averages about 0.995 on the 37 non-English tasks (my sum of proto/results/ml_generalization_test.json) against 0.8985 for the champion, though solver and averaging differ.
- **Needs:** The converged solver cannot take an empty reading block (proto/precond_fit.py:58-65), so the linear arm needs the existing logistic regression path with rotated inputs. Check that the chosen penalty is not at a grid edge.

<a id="experiment-3"></a>
#### 3. Frozen champion against fairly tuned base-size encoders and SetFit

2 experts · value 5 · chance 65 % · days

- **Why:** The usual alternative in a purchasing meeting is a fine-tuned small encoder, and the project has only tested the weak MiniLM. I expect the frozen champion to win in bits at 300 to 1000 labels, but accuracy to be close, with the fine-tuned model winning on long-pattern and sentiment tasks.
- **Design:** Rivals on the same training rows: (a) contrastive tuning of BGE-base followed by logistic regression, (b) full fine-tuning of BGE-base, (c) full fine-tuning of DeBERTa-v3-base. Fix one learning rate and epoch rule per rival on 12 development tasks. Then refit on all rows, average three seeds and fit one temperature on out-of-fold outputs. Test on the 29 fresh and 24 non-legal tasks against the stored champion and the single fused family, reporting bits, accuracy, time and storage. Add a half-and-half average of champion and best rival, which shows whether light adaptation is worth a research line. These pools count as fresh for the rivals only.
- **Success and stop:** The frozen approach is defended if the champion beats the best rival (chosen on development tasks) by at least 0.02 bits with a source-clustered 95 % interval excluding zero and loses no more than 0.5 points of accuracy. Any rival better by 0.005 bits, or an average that gains 0.015 bits over the champion, makes adaptation the next main line.
- **First test:** Contrastively tuned BGE-base plus logistic regression, one seed, on 12 development tasks (6 with two classes, 6 with more): more than 0.05 bits behind the single fused family on both groups drops that arm.
- **Earlier work:** [research/synthesis_2026-12-15.md:120](research/synthesis_2026-12-15.md#L120) — Only MiniLM was tuned, with one seed, fixed settings and a quarter of the rows held out. Contrastive tuning reached 0.5303 against 0.5845 for the frozen MiniLM reference, a large gain that was never followed up. The idea uses base-size or larger encoders, all rows, a fitted temperature and today's champion.
- **Facts checked (confirmed in the files):** proto/xp_finetune.py:29, 95-100 and 126-136 show MiniLM only, one fixed learning rate and early stopping on the validation quarter for full tuning. research/paper.md:531-533 gives frozen MiniLM 0.6179 (logistic regression) and 0.5845 (readings), so tuning did beat the readings on that encoder.
- **Needs:** The base-size arms fit easily in 14 GB. Contrastive tuning of the 560M encoder is slow and should be an optional last arm. Learning-rate and epoch rules must be fixed on development tasks and written down first.

<a id="experiment-4"></a>
#### 4. One sealed new pool with a fixed testing order

1 expert · value 5 · chance 40 % · days

- **Why:** The open claims do not each need a fresh pool. A single pool with one task per independent source and a fixed order of tests can settle them at 5 % overall error, and j_me5l_m3_tap alone will prove no worse than the seven-family champion within 0.002 bits.
- **Design:** First simulate power by resampling per-source differences from all recorded pools, including the outlying tasks, and fix the number of sources and the margin. Extend prep_fresh.py with one task per new source, set quotas for domain and class count, and commit the list, text hash and analysis script before opening. Test in fixed order: fused family alone not worse than the champion, fused family better than 619+e5, 619+e5+mpnet better than 619+e5, then one frozen candidate. Give MPNet its own share of the 5 % error so that it can be judged even if the first test is undecided.
- **Success and stop:** The fused family replaces the champion if the one-sided 95 % upper limit of the difference is below the margin fixed beforehand (0.002 bits as proposed). It fails if the mean itself exceeds the margin; anything between is reported as undecided.
- **First test:** Power simulation on recorded per-source differences; if over 60 sources are needed for 80 % power, change the margin or drop the first test.
- **Earlier work:** [research/idea_notes.md:1401](research/idea_notes.md#L1401) — This was seen afterwards and not planned, so it is still a hypothesis. The fresh pool tested one primary contrast and is used up; no equivalence margin or fixed testing order was found.
- **Facts checked (partly right):** The recorded differences are quoted correctly. The guess of 30 to 45 sources is doubtful: by my estimate the spread on the fresh pool implies about 22 sources for the first test, but the spread on the non-legal pool implies over 100, because single tasks such as MeSHDescriptors differ by 0.04 bits.
- **Needs:** Fix the margin or the measure after the power simulation, for instance a wider margin. Do not let an unresolved first test block the MPNet question. Enough untouched English sources must be found.

<a id="experiment-5"></a>
#### 5. New pool of texts dated after the encoders, with matched older texts

12 experts · value 4 · chance 85 % · days

- **Why:** The champion's advantage over 619 + e5 will hold in direction on texts the encoders cannot have seen, but will be smaller than on public benchmark datasets. The larger encoders may have met those texts, or tasks like them, in training.
- **Design:** From about 12 to 20 sources with dates and native labels (new preprints, forum tags, court decisions, regulator notices), draw one task from 2025-2026 and one from before 2020. Match classes, class counts and text length. Fix sources, filters and models before any score. Fit logistic regression on BGE, a TF-IDF model, the fused linear model, 619 + e5, j_me5l_m3_tap and the champion. The new half also serves as the unseen pool for the single-family question.
- **Success and stop:** Primary: champion minus 619 + e5 on new texts below -0.002 bits, with a source-clustered 95 % interval excluding 0. Contamination is indicated if the gain on old texts exceeds that on new texts by more than 0.01 bits with the interval excluding 0.
- **First test:** Four arXiv pairs of old and new abstracts with three redraws, fitting the champion once each, to see whether the two gains differ by more than 0.01 bits.
- **Earlier work:** [research/idea_notes.md:1346](research/idea_notes.md#L1346) — This is stated as a limit and was never tested. The dated tweet stream (ideas 220 and 240) studied ageing of the memory, not what the encoders had seen.
- **Facts checked (confirmed in the files):** The fresh pool consists of well-known public datasets (proto/prep_fresh.py:23-57), and the gain to be tested is -0.0470 (research/idea_notes.md:1334). The encoders' own release and training dates are not recorded in the files.
- **Needs:** The collection must be built from downloads, with a list of encoder release dates fixed beforehand. The small encoders may also have seen the old texts, so a common effect stays hidden; include a character-only model as a control for changing difficulty.

<a id="experiment-6"></a>
#### 6. Hold out whole source documents instead of single rows

9 experts · value 4 · chance 35 % · days

- **Status:** Related quick check: near-copies are common in 26 of 230 tasks (quick check 4). The split by document itself is still to be done.
- **Why:** Leave-one-out makes a row step down from its own case, but not its siblings from the same contract or article. I expect the champion's advantage over a linear model to shrink when a test row's siblings are removed from training, most of all on contract tasks and on OneStopEnglish.
- **Design:** Recover contract names for the CUAD and ContractNLI tasks and article groups for OneStopEnglish. Keep the test rows fixed and compare training on all rows, on rows without documents that occur in the test half, and on equally many random rows with the same class counts. Fit the linear model on the champion's inputs and j_me5l_m3_tap alone. In the document-free setting, also compare ordinary with document-grouped evidence folds and leave-document-out readings. Cluster errors by contract.
- **Success and stop:** Shared documents matter if the extra loss of the reading model exceeds that of the linear model by more than 0.005 bits with sign test p < 0.05; harmless below 0.002. The legal claim survives if the reading model still beats the linear one by 0.005 bits on unseen contracts.
- **First test:** Group OneStopEnglish by text similarity, split by article, and refit logistic regression and j_me5l_m3_tap; in parallel count the test clauses whose contract also occurs in training.
- **Earlier work:** [research/analyses.md:421](research/analyses.md#L421) — Only near-copies were audited; different clauses of one contract were not. Splits by contract were planned as item 621 (research/experiment_roadmap.md:56), but I found no program or result.
- **Facts checked (partly right):** The project itself says the 23 CUAD tasks ask different questions 'over the same contracts' (research/idea_notes.md:283). OneStopEnglish has 565 rows in 3 classes and falls from 0.83801 to 0.11162 (proto/results/champion_fresh.json:376-379). That these are 189 articles in three versions, and that contract names can be recovered, is not in the files.
- **Needs:** Document names must be joined from the original releases, as the cache holds only texts and labels. Siblings in OneStopEnglish carry different labels, so sharing an article may help or hurt; it is a separate case from contracts.

<a id="experiment-7"></a>
#### 7. Measure score noise from fold seed, row order and encoder precision

7 experts · value 4 · chance 75 % · a day

- **Why:** The fold seed, not the solver or the hardware, is the largest arbitrary contribution. On single tasks it will often move the champion by more than 0.002 bits because the evidence is nearly winner-take-all. Averaging predictions over several fold seeds should then also give a small real gain.
- **Design:** On the 54 non-legal and legal held-out tasks, refit j_me5l_m3_tap and 619 + e5 under fold seeds 13 to 17, reusing the full-data fits. On a smaller set, vary row order, processor against GPU, and embeddings in 32-bit against 16-bit precision, one at a time. Report the spread per task, per pool mean and per paired difference, how often the top family changes, and the score of evidence averaged over five seeds. Write up the forgotten 3170 result alongside.
- **Success and stop:** The 0.002 rule is safe if the standard deviation of a paired pool difference is below 0.0007 bits and no same-model pair passes the project's test; it is too low if the deviation exceeds 0.001. Adopt seed averaging only if it gains 0.002 bits on both pools.
- **First test:** Seeds 13 and 14 on the 30 legal held-out tasks for j_me5l_m3_tap alone, with seed 13 reproducing the stored scores within 0.0001.
- **Earlier work:** [proto/ideas_a.py:215](proto/ideas_a.py#L215) — Contrary to the proposers, item 317 was run: 100 BGE result files lie in proto/results/ideas/3170, but no conclusion was written. On 17 tasks I compared with idea 0, scores moved by 0.039 bits on average. That was the old single-split method, not today's 5-fold averaging.
- **Facts checked (confirmed in the files):** The fold seed is fixed at 13 (proto/champion.py:140) and the large encoders run in half precision (proto/big_enc_bench.py:31, proto/midlayer_screen.py:50). Processor and GPU have already given different choices on one task (research/idea_notes.md:11).
- **Needs:** The seed must be an option and part of the output path. For the full champion, champion.py:124 and 163-171 reuse stored seed-13 evidence for two families, which must be switched off. Store per-row fold predictions; the full-data fits need to be done only once.

<a id="experiment-8"></a>
#### 8. Measure how much remaining loss is disagreement between human raters

7 experts · value 4 · chance 60 % · days

- **Why:** The champion still spends 0.6639 bits per text on the fresh pool, and nobody knows how much of that any model could remove. Where many raters judged each text, I expect at least half of the champion's loss to be disagreement between people.
- **Design:** Build 4 to 6 tasks from releases with many votes per text, such as ChaosNLI, Civil Comments rows with many raters, Wikipedia Talk toxicity and Measuring Hate Speech. Label each training and test row by one randomly drawn vote. Estimate the floor as the corrected mean entropy of the vote shares, checked by thinning 100 votes to 10. Score logistic regression, 619 + e5, j_me5l_m3_tap and the champion once, plus a second arm with majority labels, and report ChaosNLI apart.
- **Success and stop:** Usable if the floor is known within 0.05 bits on at least 3 datasets. Hypothesis holds if the floor is at least half of the champion's bits on most of them, and fails if it is under a quarter; stop if ten votes cannot give the entropy within 0.05 bits.
- **First test:** No fitting: thin the ChaosNLI votes from 100 to 10 and 5 and check the corrected entropy, and join the published vote counts to the stored HateSpeechOffensive predictions to see how much loss falls on split votes.
- **Earlier work:** [research/idea_notes.md:167](research/idea_notes.md#L167) — The idea of using rater distributions was set aside and never run. The existing noise estimate of 0.010 (research/analyses.md:29) comes from the model's own neighbour readings, not from people.
- **Facts checked (confirmed in the files):** The champion's 0.6639 bits on the fresh pool and 0.4926 on HateSpeechOffensive are recorded (research/idea_notes.md:1330, proto/results/champion_fresh.json:264). Whether the public vote files are complete cannot be checked here.
- **Needs:** New data must be downloaded and embedded. The floor holds exactly only when labels are single random votes; for the project's existing majority labels it is not a floor. Civil Comments may overlap the toxicity development tasks, so run the duplicate filter. Datasets with 3 to 5 votes give only bounds.

<a id="experiment-9"></a>
#### 9. Count and score the test rows whose class was silently removed

4 experts · value 4 · chance 90 % · hours

- **Status:** First test run: only 6 of 257 tasks lose 5 or more test rows (quick check 5). Left to do: score them.
- **Why:** The data loader drops every test and validation row whose class does not occur among the stored rows, so all published bits are conditional on 'the diagnosis was already in the memory'. I expect the full-test score of tasks with 50 or more classes to be worse by more than the champion's gain on some of them, and a Good-Turing reserve (share of training classes seen once) to limit the damage to close to the best possible constant reserve.
- **Design:** Step 1: for every pool and split, count removed test rows, removed training rows and removed classes, separating classes that did have training rows in the old validation quarter and could simply be kept. Step 2: re-score stored predictions on the full test set, with a reserved probability u shared among declared classes that have no training row. Compare u from the share of classes seen once, u = 1/(n+1), and the best constant in hindsight; report bits and accuracy. Step 3, only if step 1 shows many cases: refit the affected tasks with all training rows kept. Restoring the classes under 10 rows (proto/prep_nonlegal.py:20) is a separate, longer follow-up on ContractProvision and ClincIntent.
- **Success and stop:** A finding if at least 5 tasks lose 5 or more test rows, or if full-test bits differ from the published ones by more than 0.02 on at least 5 tasks. The reserve is adopted if it is within 0.01 bits of the best constant on affected tasks and costs under 0.002 on the others.
- **First test:** Count removed rows on the 43 multilingual and 29 fresh tasks from the cached labels; fewer than 5 tasks losing any test row reduces this to a note.
- **Earlier work:** [research/synthesis_2026-12-15.md:136](research/synthesis_2026-12-15.md#L136) — That test removed whole classes on purpose and judged rejection on 17 tasks with the old model. Nobody counted or scored the rows that the benchmark itself discards.
- **Facts checked (confirmed in the files):** proto/sslr.py:384-386 and proto/ideas_x.py:40-43 drop these rows. The accuracies stored in the score files imply about 955 scored test rows of 1000 for IFlyTek, 980 and 985 for the two MTOPIntent tasks, 913 of 921 for ClincIntent and about 903 of 912 for ContractProvision. Dropped classes also cost training rows (N = 990 and 992 where 1000 were available).
- **Needs:** Counting needs only the cached labels, re-scoring the stored predictions on the original machine. A reserve shared by all models leaves the order of models on a task unchanged and only shrinks the gaps slightly, so it corrects absolute scores, not rankings. The extension with rare classes needs new texts and embeddings.

<a id="experiment-10"></a>
#### 10. Is one fused family no worse than the seven-family champion?

4 experts · value 4 · chance 70 % · days

- **Status:** First test run: stacked weights do not beat the single family in six of seven pools (quick check 3). Left to do: the planned test on a new pool.
- **Why:** Seven families under evidence weights do not beat both the fused family alone and a stacked or tempered average by more than 0.002 bits. If so, simplicity decides and the project should ship j_me5l_m3_tap alone.
- **Design:** First compute the ceiling without fits: learn the seven mixing weights on half of each task's test rows and score the other half, on the fresh and non-legal pools. Pool the six known differences by source in one model, as an exploratory answer. Then prepare a new pool from sources not yet used, with the size taken from experiment [11](#experiment-11), and fit champion.py once per task. All arms come from that one fit: single family, evidence weights, evidence with exponent 0.35 and equal weights. Fix the margin and any interim looks beforehand, and list separately the tasks where the two models differ.
- **Success and stop:** The single family replaces the champion if, on the new pool, its mean difference is below +0.002 bits and the one-sided 95 % upper limit clustered by source is below +0.004. Evidence weighting survives only if it beats both the single family and the fixed tempered average by more than 0.002 bits; anything else is reported as undecided.
- **First test:** Half-test stacking on the 53 fresh and non-legal tasks: if even these ideal weights do not beat the single family by 0.002 bits, drop stacking altogether.
- **Earlier work:** [research/idea_notes.md:1073](research/idea_notes.md#L1073) — Tempering was tried on 619+e5 and stacking on four older families (line 715, +0.0007 bits), both without useful gain. New here are the champion's own families and a planned test, with a fixed margin on unseen tasks, that one family is no worse than seven.
- **Facts checked (confirmed in the files):** research/idea_notes.md:1395-1402 gives the six differences (-0.0025 to +0.0016) and calls them a hypothesis only. proto/champion.py:145 and 154 store only the summed out-of-fold likelihood per setting, so real stacking would need a code change and refits.
- **Needs:** It needs a new unseen English pool of 25 to 48 tasks, listed before any score. The ceiling test on stored predictions needs the original machine.

<a id="experiment-11"></a>
#### 11. Price list: tasks, rows and splits needed to resolve 0.002 bits

3 experts · value 4 · chance 60 % · hours

- **Why:** Pools of about 30 tasks cannot settle 0.002-bit questions for most model pairs. For the mpnet comparison (standard error 0.0015 on 30 tasks), detecting 0.002 bits with 80 % power needs roughly 125 independent tasks, and more if tasks share a source; more test rows per task help less.
- **Design:** From the stored per-task scores, fit a source-and-task model with heavy tails for four pairs: champion minus 619+e5, single family minus champion, adding MPNet, and leave-one-out minus constant prior. Development splits 0 and 1 share a task effect. Add test-row noise by bootstrap where predictions are stored. Simulate future pools over number of sources, tasks per source and rows, for both superiority and a 'no worse by 0.002' test, and print the cheapest design for 80 % power. For the close pair, model separately how often the two models differ at all. Check by predicting the standard error of a left-out pool.
- **Success and stop:** Success: predicted standard errors for left-out pools are within a factor of 1.5 of the recorded ones for at least 80 % of the comparisons, and the table then becomes compulsory in new plans. If not, assume a spread of 0.02 per task and test in two stages.
- **First test:** Two pairs from champion_dev.json, champion_prior.json and champion_fresh.json with a simple source-and-task model: if fewer than 40 tasks suffice for both at 0.002 bits, stop.
- **Earlier work:** [research/analyses.md:383](research/analyses.md#L383) — The earlier random-effects estimate covers the old reference against logistic regression, treats runs as independent and says nothing about future pool sizes. No power calculation was found.
- **Facts checked (confirmed in the files):** The recorded errors give the quoted spreads: 0.0093 on 29 tasks is about 0.050 per task, and MPNet's 0.001462 on 30 tasks (research/mpnet_extension.md:48) is about 0.008, hence roughly 100 to 130 tasks for 0.002 bits. champion_fresh.json shows that the single family and the champion are almost identical on about 24 of 29 tasks, so that spread comes from about five tasks.
- **Needs:** The per-task part runs from the JSON files in the repository; only the test-row component needs the stored arrays. The variance between sources stays poorly known with so few sources.

<a id="experiment-12"></a>
#### 12. How much human review does the champion's gain save?

3 experts · value 4 · chance 50 % · hours

- **Why:** Much of the champion's gain may fall on rows that a person would review anyway or that were already safe. I expect clearly fewer reviews on tasks with more than two classes and little saving on two-class tasks, so mean bits would be a poor guide to staff time.
- **Design:** From stored fresh, non-legal and legal predictions, rank rows by top probability for logistic regression, 619 + e5, the champion and the single fused family. For each find the shortest review queue that leaves 1, 2 or 5 errors per hundred rows, and also the queue that halves the errors of 619 + e5. Choose thresholds on one half of the test rows, score on the other, and swap. Split the bits gain into rows always reviewed, moved out, moved in and never reviewed, and list confident errors by class size. Add reading time by word count as a secondary figure.
- **Success and stop:** Useful if the champion's queue is at least 3 rows per hundred shorter than that of 619 + e5 at 2 remaining errors per hundred on the fresh sources, with a 95% interval excluding zero. Under 1 row per hundred, bits alone should no longer decide the recommendation.
- **First test:** The 29 fresh tasks at one target, champion against 619 + e5, with one short script on the stored arrays.
- **Earlier work:** [research/analyses.md:244](research/analyses.md#L244) — The old single-encoder model hardly changed the cost of decisions at a fixed 5 to 1 cost ratio. Neither a review queue nor the champion was examined; the listed idea on selective prediction (research/improvements.md:308) has no result I could find.
- **Facts checked (partly right):** All seven families and the test labels are written per task by proto/champion.py:154, so no fitting is needed. The files are kept only on the main machine and are absent from this copy. Fresh accuracy rises only from 82.31 to 83.55% (research/idea_notes.md:1329-1330), so the saving may be modest.
- **Needs:** Tasks such as BBCNews (98.6% right) already meet a target of 2 errors per hundred, while MedicalAbstracts (66% right) needs a very long queue; report these groups separately.

<a id="experiment-13"></a>
#### 13. Do rare classes share in the champion's gain?

2 experts · value 4 · chance 25 % · hours

- **Why:** Mean bits hide the minority class. In two-class tasks where the smaller class is at most 15 % of rows, the champion's gain over 619 + e5 will come mostly from the common class, and the number of rare cases found at a fixed review workload will rise by less than 2 percentage points.
- **Design:** No fitting. From stored predictions, split the change in bits by the true class's number of training rows (0-9, 10-29, 30-99, 100 or more) for three steps: champion against 619 + e5, adding the layer-16 tap, and adding BGE-M3. Separately, for two-class tasks whose smaller class is at most 15%, report the share of rare cases found when 5, 10 and 20% of rows are flagged, and expected against observed counts. Also report the cost on rows of other classes. Cluster by source or task family and show the result without ClincIntent.
- **Success and stop:** The worry is confirmed if rare rows gain less than half as much, relatively, as common rows, with a clustered interval excluding equality. Dismissed if they gain at least as much; if confirmed, rare-row bits become a fixed second column in later tables.
- **First test:** Count qualifying tasks and rare test rows; stop if there are fewer than 12 tasks or 300 rows.
- **Earlier work:** [research/analyses.md:236](research/analyses.md#L236) — For the old single-encoder model against logistic regression, classes with under 10 stored rows gained most. The same split was never made for the champion, BGE-M3 or the layer-16 tap.
- **Facts checked (partly right):** The stored families needed exist per code (proto/big_enc_family.py:26, proto/fusion_tap_family.py:21). But rare rows are few: the earlier analysis had only 22 such classes in 200 runs, and in the fresh pool most classes with under 10 training rows must come from ClincIntent (1842 rows, 130 classes, proto/results/fresh_pool.json:14).
- **Needs:** Keep two questions apart: rare classes in many-class tasks, and a small positive class in two-class tasks. Compare only predictions with the same prior.

<a id="experiment-14"></a>
#### 14. Measure which tasks in all pools share the same documents

1 expert · value 4 · chance 80 % · hours

- **Status:** First test run: 23 of the 30 legal held-out tasks share 60 to 100 % of their texts with development tasks (quick check 4). Left to do: recompute the errors by group.
- **Why:** The 30 legal held-out tasks contain far fewer than 30 independent pieces of evidence and share many texts with development tasks, because they are siblings (CUAD, SCDBP/SCDD, LearnedHands, ContractNLI, OPP115) and prep_newpool.py has no overlap filter. The legal gain of the champion will keep its sign but have a clearly wider interval.
- **Design:** Processor only, no fitting. Normalise all texts with norm() from prep_nonlegal.py and link tasks that share texts or long runs of eight words. For each pair record the share of common rows, whether a test text of one was a training text of the other, and whether the labels ask the same question. Recompute the recorded champion gains with one value per connected group and a bootstrap over groups. End with a register giving each pool's role, metric and opening date.
- **Success and stop:** Informative if at least 20 % of the 30 legal tasks share over 10 % of their texts with a development task, or if a recorded gain's group-level interval includes zero. Dismissed if at least 27 of 30 share under 2 % and no conclusion changes.
- **First test:** Exact normalised overlap between the 4 development and 6 held-out SCDBP and SCDD tasks.
- **Earlier work:** [research/idea_notes.md:808](research/idea_notes.md#L808) — The overlap was stated as a known limit but never measured. Existing duplicate checks look between the training and test rows of one task, and only the later pools filter on texts seen before.
- **Facts checked (confirmed in the files):** prep_newpool.py has no overlap filter, while prep_nonlegal.py:94-95 and prep_fresh.py:90-91 drop tasks with over 2 % seen texts. One detail is wrong: the legal pool holds 6 SCDBP and SCDD tasks (champion_prior.json), not 8, besides 4 in development.
- **Needs:** The texts are in proto/cache on the project machine only.

<a id="experiment-15"></a>
#### 15. Table of remaining headroom per task and per research direction

1 expert · value 4 · chance 65 % · hours

- **Why:** Much of the proposed work targets parts already at their ceiling. The stored champion scores on the five dev split 0 Diversity tasks are 0.033, 0.037, 0.021, 0.074 and 0.098 bits, so solving them perfectly would lower the 100-task mean by only about 0.0026. I expect a cross-fitted oracle choice of family to gain less than 0.004 bits on the mean, and at least half of all remaining bits to sit in at most 20 tasks.
- **Design:** No fitting. From the stored champion dumps on all pools compute, per task, champion bits, a best-family oracle and a best-temperature oracle, each chosen on half the test rows and scored on the other half over 200 repeats. Split the bits into confident errors, unsure rows and under-confident correct rows, and give each task's share of the pool mean. For each open direction state the largest change of the pool mean it could bring, and mark clearly the directions that add new information, which such oracles cannot bound.
- **Success and stop:** Useful if at least two directions are bounded below 0.003 bits on all pools, or one shows over 0.010 bits on at least three pools. It fails if most intervals are wider than 0.01 bits.
- **First test:** Temperature oracle, chosen and scored on different halves, on the 29 fresh tasks; the family oracle follows from the committed scores.
- **Earlier work:** [research/idea_notes.md:849](research/idea_notes.md#L849) — The same oracles were computed for the older 624 model, scored on the rows they were chosen on, and led to the verdict that weighting and calibration are nearly exhausted. The idea adds the present champion, choosing and scoring on different rows, label floors and a bound for each direction.
- **Facts checked (confirmed in the files):** The five Diversity scores in champion_dev.json add up to about 0.26 bits, so solving them would lower the 100-task mean by about 0.0026. From champion_fresh.json I estimate that even the optimistic best-family oracle gains only about 0.0015 bits on the 29 fresh tasks, so the family part is nearly answered already.
- **Needs:** The per-row dumps are only on the project machine; the per-family task scores are in the repository.

<a id="experiment-16"></a>
#### 16. Do the gains hold on never-used rows of the same tasks?

1 expert · value 4 · chance 55 % · days

- **Why:** Hundreds of ideas were judged on the same test rows. If this inflated the gains, frozen models refitted on the original training rows will show smaller differences on never-used rows of the same tasks. I expect inflation below 0.005 bits, because the choices were few in kind and mostly large.
- **Design:** For capped development and non-legal tasks, draw up to 2000 unused rows from later positions of the same seed-7 permutation, with the same filters and class set, removing duplicates of any cached text. Encode them, refit LR, 619, 619 + e5 and the champion on the original training rows, check that old scores are reproduced, and score old and new test rows with the same fit. The primary quantity is champion minus LR on new rows minus the same on old rows, clustered by source; the fresh pool, scored once, serves as the control.
- **Success and stop:** Clean if the 90 % interval of the inflation lies within 0.005 bits either way. Inflated if the estimate exceeds +0.005 and the interval excludes zero; undecided if the interval is wider than 0.010.
- **First test:** Count tasks with at least 500 unused rows; stop below 20 tasks from 12 sources, otherwise run LR and 619 on 8 tasks to measure the noise.
- **Earlier work:** [Handover.md:127](Handover.md#L127) — Second splits were refitted, but they reuse the same rows. Idea 202 has code that draws rows beyond the first 2000 as extra training data (proto/prep_extra.py); no recorded result was found, and nobody used such rows as a fresh test.
- **Facts checked (confirmed in the files):** Both samplers cap tasks at 2000 rows (proto/prep_nonlegal.py:20, 89), and 28 of the 100 development tasks have about 1000 training rows, so they hit the cap and may have unused rows; most non-legal tasks do too. proto/prep_extra.py:41 already recovers the later positions of the same permutation.
- **Needs:** New rows need embedding with all encoders, and prep_extra.py does not remove duplicates of cached texts, so that filter must be added. The answer covers mostly non-legal tasks.

<a id="experiment-17"></a>
#### 17. Do rewritten article siblings across the split explain the OneStopEnglish gain?

1 expert · value 4 · chance 40 % · a day

- **Why:** OneStopEnglish has 567 rows in 3 classes, which fits 189 articles each rewritten at three reading levels. A random split then puts the same article, with a DIFFERENT label, into training, so the model can find the level by exclusion. I expect most of the fall from 0.838 (LR) to 0.288 (619+e5) to 0.112 bits (champion) to come from test rows whose siblings are in training, and to shrink sharply under a split by article.
- **Design:** Match each OneStopEnglish test text to its siblings in training by rare-word overlap and check 30 matches by eye. Split the stored row losses of LR, 619, 619 + e5 and the champion by 0, 1 or 2 siblings in training. Then rebuild the task with whole articles on one side and as a random row split, with equal training size and class counts, three seeds each, fitted with champion.py unchanged. If the leak is real, run the same sibling search on the densely sampled legal tasks and restate the affected task results.
- **Success and stop:** Leak confirmed if the champion's gain over LR is at least 0.25 bits smaller under the article split than under the random split in all 3 seeds. Dropped if the difference is under 0.05 bits.
- **First test:** Compare the gain over LR for test rows with 0 and with 2 siblings in training, from stored predictions; stop if they are equal.
- **Earlier work:** [research/analyses.md:421](research/analyses.md#L421) — The earlier audit counted only near-identical texts on the old tasks and found a small effect (median share of the gain 0.02). It could not see rewritten versions of one article with another label, and the fresh pool was never audited beyond identical texts.
- **Facts checked (partly right):** OneStopEnglish has 567 rows, 565 kept, 3 classes (proto/results/fresh_pool.json:6), split at random by row, and scores 0.838 / 0.288 / 0.112 bits as stated. The 189 x 3 structure fits the count but the texts are not in this copy. PubMedSentenceRole is a poor second candidate: 2000 rows drawn from 235,892 leave few sentences of the same abstract.
- **Needs:** Steps 1 and 2 need the cached texts and predictions on the working machine. For the wider audit, start with tasks sampled densely from few documents, such as the legal ones.

<a id="experiment-18"></a>
#### 18. Split by whole templates instead of rows and re-rank the models

1 expert · value 4 · chance 35 % · days

- **Why:** Where rows are variations on a few sentences, random halves put the same template on both sides. With whole templates kept on one side, all models get worse, and the advantage of the neighbour readings over plain LR shrinks more than that of the encoders.
- **Design:** Mask numbers, names, dates and amounts, cluster by shared word 5-grams, and choose the 15 most templated tasks and 10 controls before any fit. For each task make a random split and a whole-cluster split from the same rows, matched in training size and class counts, with three paired draws. Fit LR on the champion's concatenated features, j_me5l_m3_tap, and 619 + e5, reusing the cached embeddings. Run the by-row and by-cluster fold versions only on the cluster split, to see whether evidence picks the wrong penalty.
- **Success and stop:** Confirmed if the gain of the readings over LR on the same features falls by at least 0.010 bits and a third on templated tasks while controls move less than 0.003. Closed if the fall is below 0.003 bits.
- **First test:** Without any fit, compute the effective number of texts for all pools and stop if fewer than 8 splittable tasks fall below half of their row count.
- **Earlier work:** [research/analyses.md:421](research/analyses.md#L421) — Only near-copies were counted, on the old single-encoder model, and they carried a median 2 % of the gain. Group-aware splits are listed as item 621 in the roadmap, but no result exists; no trial moved whole templates to one side.
- **Facts checked (partly right):** All pools are random halves with only exact repeated texts removed (proto/prep_fresh.py:80-99), so filled-in templates can sit on both sides. But the example task CustomerSupport is already near zero (LR 0.0556, champion 0.0260 bits, proto/results/champion_fresh.json:146-149), so a fall of 0.010 bits is hard to reach there.
- **Needs:** The texts and embeddings are only on the original machine. Diversity may collapse into a handful of templates holding both classes, so it may not be splittable by template; list such tasks beforehand. Pass marks should also be relative to each task's LR bits.

<a id="experiment-19"></a>
#### 19. Re-test headline claims by source and measure the pass rule's error rate

1 expert · value 4 · chance 30 % · hours

- **Why:** The large claims (champion against 619 + e5) will survive when sources rather than tasks are the unit. Several small 'confirmed' effects of 0.002 to 0.005 bits will not. The rule 'mean below -0.002 and task-level sign test p < 0.05' probably rejects a true null more often than 5% on pools with related legal tasks.
- **Design:** Use the stored per-task scores in the champion, tap and family JSON files. For each claim in Handover.md run a sign-flip test on whole sources, a bootstrap over sources then tasks, and a leave-one-source-out range. Separately, flip signs by source 10,000 times on each pool and count how often the project's rule (mean below -0.002 and task sign test p < 0.05) fires. Publish one table with the verdicts 'holds', 'not shown' and 'contradicted'.
- **Success and stop:** The present rule is kept if it fires on at most 7 % of null data on every pool and at least 90 % of confirmed claims keep a source-level p below 0.05. Otherwise source-level tests become the pass criterion and the failing claims are reworded.
- **First test:** Four claims from the JSON files alone: champion against 619 + e5 on fresh and on legal, the layer-16 tap on legal, and champion against 619 outside English.
- **Earlier work:** [research/idea_notes.md:1363](research/idea_notes.md#L1363) — The project clusters its standard errors and prints means over sources, but every quoted sign test still counts tasks as independent. The false-positive rate of its pass rule was never measured, and Holm correction was used only once, within task families for the old reference (research/analyses.md:362).
- **Facts checked (confirmed in the files):** proto/portfolios.py:113 has the small-cluster factor G/(G-1) and proto/added_family.py:58 lacks it; the fresh pool has 22 sources and the non-English pool 15 datasets (research/idea_notes.md:1332, 1378). The guess that the rule fires too often is unproven: it also demands a mean below -0.002, so with independent tasks it fires at most about 2.5 % of the time.
- **Needs:** The legal held-out pool has only about 7 task families, so the smallest possible two-sided sign-flip p-value there is about 0.016 and most small effects can only end as 'not shown'.

<a id="experiment-20"></a>
#### 20. Does hidden shared origin between training and test inflate the gains?

1 expert · value 4 · chance 25 % · a day

- **Why:** Neighbouring rows in a source file often come from the same contract, author or batch, and random halves put them on both sides of the split. Splitting by contiguous stretches of the original order will raise bits more for models with neighbour readings than for plain LR, so part of the reported gain depends on shared origin.
- **Design:** Recover the source row number of every sampled text in the 30 legal and 29 fresh tasks, treating each upstream split separately. Test whether label agreement and text similarity fall with distance in source order, against permutation within class, and use real document names where the source has them. For tasks with detectable groups, build a random split and a blocked split with equal sizes and class counts, three seeds each, and fit LR, 619 + e5 and the champion with unchanged settings. The primary quantity is the change in champion minus LR between the two splits.
- **Success and stop:** Origin effect found if champion minus LR shrinks by at least 0.010 bits on the ordered tasks with sign test p < 0.05. Cleared if the change is below 0.003 bits; not testable by this route if fewer than 8 tasks show order.
- **First test:** The order diagnosis alone on cached embeddings for the 59 tasks; stop if fewer than 8 show significant order after correction for multiple tests.
- **Earlier work:** [FurtherImprovementThoughts.md:225](FurtherImprovementThoughts.md#L225) — Splits by contract and by time were proposed here and queued as items 620 to 623 (research/experiment_roadmap.md:56), but no result was found. Using the source row order as the sign of a shared origin is a new way in.
- **Facts checked (partly right):** Row positions can be recovered: prep_newpool.py:46-52 and prep_fresh.py:80-89 permute rows with a fixed seed of 7. Whether neighbouring source rows share an origin is not checkable here; the sampler joins the upstream splits in turn and keeps at most 2000 rows, so for large sources neighbours are rarely both kept.
- **Needs:** Upstream datasets must still be in the local download cache or be fetched again. Before relying on order alone, check whether the original source rows carry a document name, which would be better evidence.

<a id="experiment-21"></a>
#### 21. Which test rows decide the champion's gains, small effects and recorded losses?

3 experts · value 3 · chance 75 % · hours

- **Why:** Large gaps such as champion against 619 + e5 survive removing any few rows, but claims of 0.0005 to 0.005 bits change sign when fewer than about ten test rows are dropped. One 10-bit row in a 281-row task moves a 29-task mean by 0.0012; in a 50-row legal task it moves a 30-task mean by 0.0067.
- **Design:** Without fitting, rebuild per-row bits for LR, 619, 619 + e5, the fused family alone and the champion on all pools, and check that they reproduce the recorded means. For each comparison report a bootstrap interval over tasks and rows, the number of rows whose removal flips the sign (against a control with randomised signs), the result with rows capped at 10 bits, and the share of loss in the worst 1 % of rows. Then, only for MedicalAbstracts and ContractProvision plus three winning tasks chosen beforehand, draw up to 10,000 unused rows from the same source, repeat the same training fit and score all portfolios on the new rows.
- **Success and stop:** Recorded means are reproduced to 0.0001 and each comparison is classed as robust (sign kept after dropping the top 0.1 % of rows and after the 10-bit cap) or undecided. A task loss counts as real only if its 95 % interval on new rows lies above +0.002 bits.
- **First test:** On the 29 fresh files, bootstrap champion against 619 + e5 and against 619 for MedicalAbstracts and ContractProvision and count flip rows for the two pool means; stop if the intervals already settle every case.
- **Earlier work:** [research/analyses.md:326](research/analyses.md#L326) — Per-task bootstrap intervals, the spread of the gain over rows (line 318) and effect against noise (line 387) were computed only for the old single-encoder reference against logistic regression. No such account exists for the champion, no pool mean was traced to rows, and no extra test rows were drawn for a frozen fit.
- **Facts checked (partly right):** The listed losses are right: MedicalAbstracts +0.0198, ContractProvision +0.0053 against 619, SymptomDiagnosis +0.0002 (proto/results/champion_fresh.json). But MedicalAbstracts has only 5 classes, so it is no evidence about many classes, and on ContractProvision the champion beats 619 + e5; the 39.9-bit clip is at proto/portfolios.py:101.
- **Needs:** The prediction files are not in this copy and must be read on the working machine. Scoring extra test rows needs a separately named pool, because champion.py reads one fixed cached test block per task.

<a id="experiment-22"></a>
#### 22. Labels planted on real embeddings: how many bits are still learnable?

3 experts · value 3 · chance 60 % · days

- **Why:** If labels are drawn from a known probability model on the real embeddings, the unavoidable bits are known exactly and the rest is learning cost. I expect the learning cost to fall roughly as 1/n for a planted model of the champion's own form, with a floor for planted models outside it, and that this separates tasks needing more labels from those needing better encoders.
- **Design:** Take 12 development tasks, four each with 2, 3 to 20 and more than 20 classes as far as available. Teachers with known probabilities, sharpened or softened to match the observed bits: plain logistic regression on BGE, the fused family, and a small network on BGE-M3 vectors that lies outside the champion's form. Draw 3 label sets each and refit logistic regression, 619 and j_me5l_m3_tap at 250, 500 and 1000 rows. Score by the mean divergence from the teacher over the full class distribution, and split the excess into temperature error, penalty choice and the rest. The logistic-regression teacher also shows how often the family weights wrongly prefer readings, which covers the placebo question of experiment [24](#experiment-24).
- **Success and stop:** Answered if the excess is known to within 0.01 bits per class-count group and the groups keep their order under all teachers. Abandon it if the order of the three models disagrees with that on real labels for every teacher, since the planted problem would then not resemble the real one.
- **First test:** One two-class and one 20-class task, logistic-regression teacher, three label sets, 250 and 1000 rows: scoring the teacher itself must give its own entropy, and the matching student's excess must shrink clearly with more rows.
- **Earlier work:** [research/idea_notes.md:1264](research/idea_notes.md#L1264) — Only labels unrelated to the text were simulated, on artificial 64-dimensional inputs, to test the backoff prior. The older synthetic problem with a known floor (research/paper.md:354) uses invented inputs and another model; labels planted on real embeddings are new.
- **Facts checked (confirmed in the files):** research/idea_notes.md:849 gives about 0.010 bits as the most that a perfect temperature per task could gain and 0.007 to 0.008 for the best family. Line 937 records that extrapolation in 1/n gained nothing. No record measures how much of the remaining loss is avoidable.
- **Needs:** champion.py reads labels from the cached files, so planted labels need a new script or separate label files. The full plan is some hundreds of fits; cut it to three teachers, three label sets and two or three training sizes.

<a id="experiment-23"></a>
#### 23. Split benchmark noise into sources, training draws, folds and test rows

3 experts · value 3 · chance 50 % · days

- **Why:** For a comparison of two close models, the spread from drawing the training rows and from the choice of source is larger than the spread from test rows. If so, more test rows alone cannot make 0.002 bits visible, while more training draws or more sources can.
- **Design:** First do the part without fits: bootstrap test rows from the stored per-row predictions and compare with the between-task spread, for champion minus 619+e5 and for the single family minus champion. If test rows do not explain nearly everything, take 12 large fresh sources, 4 disjoint training sets of 1000 rows and one common new test set of 4000 rows. Fit champion.py on each draw and repeat draw 1 with a second fold seed. Estimate the components for source, draw, fold and row, and hand them to the sample-size table of experiment [11](#experiment-11). Report them with and without the largest source, because the differences are heavy-tailed.
- **Success and stop:** Success: the training-draw component has a relative standard error below 40 % and the table predicts the clustered error of a left-out pool within 30 % for at least 4 of 5 pools. Kill: test rows explain more than half of the variance of the close pair, in which case more test rows are the whole answer.
- **First test:** Bootstrap the stored per-row predictions of the 29 fresh tasks for both pairs; if row noise explains nearly all the spread, or under 10 % of it, skip the corresponding refits.
- **Earlier work:** [research/analyses.md:383](research/analyses.md#L383) — It gave a between-task spread of 0.0140 for the old single-encoder reference against logistic regression. It did not separate training draw, fold seed, source and test row, did not use today's models and gave no sample size.
- **Facts checked (confirmed in the files):** proto/results/fresh_pool.json lists 17 kept tasks with at least 10,000 raw rows, but Acceptability (10,657) is too small once the 2,000 used rows are set aside. The fold seed is fixed at 13 (proto/champion.py:140), and Handover.md:127 confirms that split 1 reuses the same rows.
- **Needs:** Per-row predictions and embeddings are only on the original machine. champion.py reads one fixed halving per task, so each training draw needs its own prepared pool, the fold seed must become an argument, and about 100,000 new texts must pass through the encoders.

<a id="experiment-24"></a>
#### 24. False positive rate of the project's confirmation rule

2 experts · value 3 · chance 75 % · hours

- **Why:** The rule 'gain of at least 0.002 bits on development split 0, sign test p < 0.05 on split 1, negative means on both held-out pools' has a false positive rate above its nominal level for claims about new tasks. Split 1 reuses the same 100 tasks, and tasks within one family (CUAD, ContractNLI, Wikipedia chemistry) move together.
- **Design:** Take stored per-task differences for several model pairs on development splits 0 and 1 and both held-out pools, and centre them. Simulate the null with random signs drawn independently, per task, and per task family shared by the splits and by legal held-out tasks of the same family. Run the full rule and each step alone on every draw, for the best of 1, 5, 10 and 20 candidates with their real correlation. Report the rates and the threshold that restores 5 %, then recheck past confirmations. The labels drawn from a known model belong to experiment [22](#experiment-22) and can reuse its harness to test the family weights.
- **Success and stop:** The rule stands if its false positive rate with family-shared signs is at or below 5 % for the best of 10 candidates, with simulation error under 0.3 points. Otherwise the corrected threshold replaces it, and only past conclusions that fail it are reopened.
- **First test:** Three sign schemes on the centred champion minus 619+e5 differences in champion_dev.json and champion_prior.json, one candidate, about 100 lines of code.
- **Earlier work:** [research/analyses.md:364](research/analyses.md#L364) — That was a correction for multiple tests per family on the old reference against logistic regression. The false positive rate of the project's own multi-step confirmation rule was never measured.
- **Facts checked (partly right):** Split 1 reuses the same rows (Handover.md:127), and the sign test treats tasks as independent (proto/added_family.py:59-60) although 23 of 100 tasks are CUAD and 15 Wikipedia chemistry. But the rule needs four conditions at once, including two held-out pools, so a rate above 5 % for the whole rule is unlikely; the single sign test on split 1 is the weak link.
- **Needs:** One candidate pair works from the JSON files. The best-of-20 arm needs many families scored on all pools, and those arrays are only on the original machine. Differences must be centred first, otherwise a real effect enters the null as noise.

<a id="experiment-25"></a>
#### 25. Plant faults in each stage and see which tests notice

1 expert · value 3 · chance 75 % · a day

- **Why:** Because level weights, penalties and family weights are fitted after the readings, several real faults will move mean bits by less than 0.002 and pass every existing test. The fit compensates for them, so a familiar final score is not evidence that each stage is right.
- **Design:** Build a processor-only fixture with a seeded stub encoder giving four correlated views of a Gaussian mixture with a known posterior, plus synthetic word strings. Run the fused-family path of champion.py, precond_fit.py and portfolios.py on it, with about 16 single faults planted one at a time. For each, record whether an existing test fails and how synthetic bits, fitted weights and the bits of 10 development tasks change. The control is the unmodified code run twice and with permuted rows. Add one analytic check for each fault that nothing caught.
- **Success and stop:** Informative if at least 4 of 16 faults change the 10-task mean by less than 0.002 bits and pass every test. The worry is dismissed if at least 14 are caught.
- **First test:** Plant evidence in bits instead of nats and one dropped fold on synthetic data and run the four test files.
- **Earlier work:** No planted-fault run was found; golden-file regression (improvements.md:265) was only listed. The nearest work is the set of unit tests, which cover the readings formula and the leave-one-out prior.
- **Facts checked (confirmed in the files):** The portfolio tests in test_core_regressions.py:187-198 check only errors, and test_mpnet_extension.py:29 sets every log-evidence to zero, so evidence in the wrong unit or a lost fold would pass. Tempering the family weights moved the mean by only about 0.001 bits (idea_notes.md:1071), which supports the claim that such faults hide.

<a id="experiment-26"></a>
#### 26. Do the headline results hold on data licensed for commercial use?

1 expert · value 3 · chance 55 % · hours

- **Why:** The champion's advantage and the order of the models will survive when every task whose data licence forbids commercial use, or cannot be found, is removed. A material share of tasks will probably turn out to have unclear terms.
- **Design:** Make one table with a row per encoder and per source dataset: licence text, address, date read and one of four classes (allowed, forbidden, conditional, not stated), tracing re-uploads back to the original source. Recompute LR, 619, 619 + e5, champion and the fused family alone on all tasks, on tasks not forbidden and on expressly allowed tasks. As a control, drop equally many random sources 1,000 times.
- **Success and stop:** Success if, on expressly allowed fresh tasks, champion minus (619 + e5) stays below -0.020 bits with at least 80 % of tasks better. A caveat is added if fewer than 10 sources remain or the gain leaves the central 95 % of the random-drop control.
- **First test:** Read the terms of the three encoders and the 22 fresh sources, then recompute once from champion_fresh.json.
- **Earlier work:** No licence check of datasets or encoders was found. The only hits are the project's own licence, the access token for TabPFN and task names.
- **Facts checked (confirmed in the files):** The repositories are listed at proto/prep_fresh.py:23-57 and per-task scores with their source are in proto/results/champion_fresh.json (29 tasks, 22 sources). Several are re-uploads by third parties, so unclear terms are likely, but the terms themselves are not in the files.
- **Needs:** Needs reading of public dataset and model pages and a second person for the blind check; the final legal reading is not the project's to make.

<a id="experiment-27"></a>
#### 27. Is the layer 16 gain depth or merely extra weight on one encoder?

1 expert · value 3 · chance 50 % · a day

- **Why:** Part of the tap's gain is not depth. Adding any 1024-column block made from multilingual-e5-large raises that encoder's share of the ridge penalty. I expect a retuned control block to recover a quarter to a half of the gain, with a real depth part remaining outside the legal tasks.
- **Design:** Extend fusion() in champion.py with the same folds, grid and reading banks. Arms: no extra block; 0.5 x layer 16 as now; the final layer of multilingual-e5-large entered a second time; and a random projection of the existing blocks with three seeds. Controls choose their weight from 0.25, 0.5 and 1 by cross-validation, which favours them. Drop the tanh arm unless the first screen is close. Report the 29 fresh, 24 non-legal and 30 legal tasks separately.
- **Success and stop:** Depth is confirmed if layer 16 beats the best control by more than 0.002 bits on the fresh pool (sign test p < 0.05) with the same sign on the non-legal pool. If the margin is under 0.002 on both, call it reweighting and use the cheaper control.
- **First test:** Linear models only on the 29 fresh tasks: if the repeated final layer comes within 0.001 bits of layer 16, the depth claim is in serious doubt.
- **Earlier work:** [research/idea_notes.md:1157](research/idea_notes.md#L1157) — The tap was confirmed on every pool as an addition, and the notes suspect reweighting for the rival token-maximum block, but no equal-width or repeated-final-layer control was ever run. This is that missing control.
- **Facts checked (confirmed in the files):** The fused family has fixed block weights and TAP_BETA for the tap (proto/champion.py:78), and only j_me5l_tap and j_me5l_m3_tap were fitted on the confirmation pools (idea_notes.md:1180). However, the tap also gained 0.0085 to 0.0092 bits on multilingual-e5-large alone (idea_notes.md:1153), where reweighting is largely absorbed by the tuned penalty, so some depth effect is already likely.

<a id="experiment-28"></a>
#### 28. Are the champion's costliest errors wrong predictions or doubtful labels?

1 expert · value 3 · chance 45 % · days

- **Why:** A small share of rows, each costing many bits, probably carries a large part of the champion's loss in many-class tasks. I expect at least a quarter of these to be label errors or texts that fit two classes equally, which no experiment on the model can repair.
- **Design:** Part 1, no fitting: report the share of bits in the worst 1 % and 5 % of rows per task, and compare it with labels drawn 200 times from the champion's own probabilities, after a temperature fitted on one half of the test rows and applied to the other. Part 2: from up to 10 readable English tasks take the 20 costliest and 20 random rows each, plus 40 rows with planted wrong labels. A person sees the text and two label names in random order and answers first, second, both or neither. No row is removed from the benchmark.
- **Success and stop:** Valid if the reader finds at least 70 % of the planted swaps. The label explanation holds if at least 25 % of costly rows and at most 8 % of random rows have a rejected or tied label, and fails if the rates differ by under 5 percentage points.
- **First test:** Part 1 plus 40 read rows from ClincIntent and ContractProvision; if there is no excess tail, cut the reading to two tasks.
- **Earlier work:** [research/analyses.md:322](research/analyses.md#L322) — For the old single-encoder reference, most bits fell on wrongly classified rows, calibration cost 0.0229 bits, and label noise was put at 1 % from neighbours (line 29). The champion's tail was never measured and no person ever read the worst rows.
- **Facts checked (confirmed in the files):** Line 314 confirms that the earlier split used the best single temperature on the test set itself. The zero-shot accuracy of the language model was 0.57 (research/idea_notes.md:427), so it cannot replace the human reader.
- **Needs:** Needs several hours of a careful human reader, with subject knowledge for medical and legal labels. Part 1 needs the prediction files on the working machine and overlaps with experiment [21](#experiment-21), so do them together.

<a id="experiment-29"></a>
#### 29. Plan pool sizes from source, task, split and test-row variance

1 expert · value 3 · chance 40 % · hours

- **Why:** The smallest effect the project can see depends more on which two models are compared than on the pool. At 80 % power (2.8 standard errors) the fresh pool sees 0.026 bits for champion against 619+e5 (standard error 0.0093), but about 0.002 for the fused family alone against the champion (standard error 0.0007). I expect the number of independent sources to be the binding constraint for encoder changes, and test rows to matter only for near-identical models on tasks with many classes.
- **Design:** Without new fits, take per-row bits from the stored champion dumps for contrasts present on every pool: champion against 619+e5, fused family alone against champion, 619 against logistic regression, 619+e5 against 619. Split each paired variance into source, task within source, and test row, treating the two development splits as repeats and not as new tasks. Fit on the development and non-legal pools, predict the clustered standard errors of the fresh and legal pools, and bootstrap over sources. Publish one table of smallest detectable effect per contrast and pool; leave out the convex optimisation unless the simple table proves reliable.
- **Success and stop:** Success if at least 3 of 4 contrasts have their standard error on both the fresh and legal pools predicted within a factor of 1.5. Otherwise pool size must be set from a pessimistic spread or by sequential testing.
- **First test:** On the 29 fresh tasks, compare test-row variance with total between-task variance for champion against 619+e5 and for the fused family alone against the champion.
- **Earlier work:** [research/analyses.md:383](research/analyses.md#L383) — Ideas 305 and 306 split variance only into test-row noise and between-task spread, for the old reference against logistic regression. No smallest detectable effect, source clustering or budget came of it, and the present champion was not covered.
- **Facts checked (partly right):** The two standard errors are right (0.0093 and 0.0007, idea_notes.md:1334 and :1399), and added_family.py:58 indeed lacks the small-group correction found in portfolios.py:113. But two of the six contrasts do not exist on all pools: BGE-M3 as own encoder was run only on the multilingual tasks, and no constant-prior scores are recorded for the fresh pool.
- **Needs:** Drop or replace the two contrasts that cannot be checked on both the fresh and legal pools, and lower the pass count accordingly. The per-row dumps are only on the project machine, not in the repository.

<a id="experiment-30"></a>
#### 30. Random labels, shuffled encoders and planted signal through the whole champion

1 expert · value 3 · chance 30 % · a day

- **Why:** With embeddings and texts unrelated to the labels, the champion will not beat the class prior, so there is no leak. It will be clearly WORSE than the prior when there are many classes, because the reading weights must sum to 1 and no family in the portfolio is the plain prior. That surplus cost is a candidate explanation for losses at 70 to 129 classes.
- **Design:** Add a row-permutation option to the loaders of champion.py. On 8 tasks with 2 to 75 classes run (1) labels permuted, (2) only the large-encoder arrays row-shuffled, compared with 619+e5, (3) labels drawn from a known softmax on a few BGE axes, and (4) arm 1 with an extra family that outputs the smoothed class prior. Store the log-likelihood per fold, the family weights and the bits of each family. Compare everything with the smoothed training-class prior, not with uniform guessing.
- **Success and stop:** Leak alarm if arm 1 beats the smoothed class prior by more than two standard errors. The prior family goes on to real tasks only if the champion is over 0.01 bits worse than the prior and arm 4 removes at least half of that.
- **First test:** Arm 1 on one two-class task and on Banking77, three permutations each, scored against the smoothed class prior.
- **Earlier work:** [research/idea_notes.md:1264](research/idea_notes.md#L1264) — Under today's leave-one-out prior, one readings model on random labels showed no leak and scored 5.43 to 5.44 bits against a floor of 5.322 with 40 classes. The full seven-family model with text features, fold evidence and family weights was never given such a control; ideas 313 and 314 were coded but have no recorded result.
- **Facts checked (partly right):** champion.py:28-29 confirms that no family is the plain class prior, and the surplus at 40 classes is real. About 0.07 of the 0.11 bits is the ordinary cost of estimating class frequencies. Nothing shows that the rest matters on real tasks with 70 to 129 classes, where the readings are informative.

<a id="experiment-31"></a>
#### 31. How many training labels are the large encoders worth?

1 expert · value 3 · chance 25 % · a day

- **Why:** On most tasks the fused family trained on half the labels will match 619 + e5 trained on all of them. That would turn a 0.047-bit gain into something an owner can value: several hundred labels not bought per task.
- **Design:** On the 18 fresh tasks with at least 900 training rows and at most 27 classes, draw nested class-stratified subsets of 125, 250, 500 and all rows, two draws each, with the test rows fixed. Fit LR on BGE, 619 + e5 and the fused family alone with unchanged settings. Interpolate bits in the logarithm of the row count, and report per task how many rows the cheap model needs to match the fused family, giving a bound where it never does. Add break-even volumes at two label prices.
- **Success and stop:** Success if the median label multiplier is at least 2 and two thirds of the tasks exceed 1.5. The argument from saved labels is dropped if the median is below 1.3.
- **First test:** Eight fresh tasks, one draw: the fused family on half the rows against the recorded 619 + e5 score on all rows.
- **Earlier work:** [research/synthesis_2026-12-15.md:139](research/synthesis_2026-12-15.md#L139) — The gain of the old single-encoder readings over LR was -0.0141 bits at 100 rows, -0.0116 at 300 and -0.0148 at about 750. No learning curve exists for 619 + e5 or the fused family, and no gap was turned into a number of labels.
- **Facts checked (partly right):** 18 fresh tasks have at least 900 training rows and at most 27 classes (proto/results/champion_fresh.json). A multiplier of 2 looks optimistic: with the old model, going from half to all of the training rows moved mean bits from 0.5996 to 0.5149 (research/synthesis_2026-12-15.md:134), more than the 0.047-bit gain here.
- **Needs:** champion.py has no option for training on a subset; it needs one that redoes TF-IDF, centring and folds on the subset only. The full plan is about 18 tasks x 3 sizes x 2 draws x 3 arms.

<a id="experiment-32"></a>
#### 32. Test five shelved small gains as one bundle on the fused family

1 expert · value 3 · chance 20 % · days

- **Why:** Several ideas were set aside at 0.001 to 0.002 bits, a size the pools can barely resolve one at a time. If a few are real and add up, together they give about −0.004 bits, which one test can see. I expect about half of the nominal sum to survive.
- **Design:** Base: j_me5l_m3_tap alone. All-on arm: add layer 16 of BGE-M3, sentence second moments, averaging over TF-IDF weights, Ricci columns and tempered evidence weights, each at a value fixed from the record. Fit all-on against all-off on the 100 development tasks on both splits, using the code of fusion_tap_family.py, bgem3_m3all_bench.py and m2_family.py. Run the factorial only if the bundle passes, on split 0, and confirm the reduced bundle once on a new pool.
- **Success and stop:** All-on minus all-off below −0.003 bits without Diversity on both splits, then below −0.002 with a sign test p < 0.05 on an unseen pool. Dead if either split is above −0.001.
- **First test:** All-on against all-off on 30 development tasks from different sources; stop if the mean is not below zero.
- **Earlier work:** [research/idea_notes.md:846](research/idea_notes.md#L846) — Two of the five factors were combined on the small-encoder model; the registered combination 624 was not confirmed (−0.0010 ± 0.0015). Nobody has bundled all five on top of the fused large-encoder family.
- **Facts checked (partly right):** The quoted small gains are in the records (idea_notes.md:846, 1060, 1071 and 1229). All were measured next to other baselines, though, and several shrank as the baseline grew: sentence second moments fell from −0.0054 to −0.0010. The tempering result concerned weights across families, not across the settings grid of one family.
- **Needs:** Averaging over TF-IDF weights multiplies the number of fits by up to five, so the 16-arm factorial on 100 tasks is long for one graphics card. The confirmation needs a new unseen pool that does not exist yet.

<a id="experiment-33"></a>
#### 33. Does the encoding path (precision, batching, version) change scores?

3 experts · value 2 · chance 85 % · hours

- **Why:** The large encoders ran in half precision on batches sorted by length, with training and test texts together. A user will send one text at a time, perhaps on a processor in full precision. I expect negligible mean change, but a few rows near a sharp-temperature neighbour, or from the layer-16 tap with its large constant offset, could move by more than 0.1 bits.
- **Design:** On 12 development tasks, long and short, re-encode with multilingual-e5-large (last layer and layer 16) and BGE-M3 at 2048 tokens. Arms: original batching repeated, one text at a time in half precision, one text at a time in full precision, and 20 rows per task on the processor. First keep the stored rows and the fit unchanged and re-encode only up to 200 test rows. If anything moves, re-encode everything in full precision and refit the single family, against a plain refit as control for solver noise. Report mean change, 99th percentile per row and the encoder responsible. Save repository, snapshot, precision and text checksum beside each embedding file.
- **Success and stop:** Safe to ship if every arm moves the mean by less than 0.001 bits and fewer than 1 % of rows by more than 0.05 bits. If an arm moves it by 0.002 or more, precision and batching must be stored with the model and compared models must share one embedding build.
- **First test:** One long-text and one short-text task, 100 rows each: original batching against one text at a time in half precision, with the unchanged fit.
- **Earlier work:** [research/synthesis_2026-12-15.md:121](research/synthesis_2026-12-15.md#L121) — Half precision was tested only for MiniLM with the old model, with training and test texts in the same precision. The large encoders, the layer-16 tap, batch composition and queries encoded differently from the stored rows are untested.
- **Facts checked (partly right):** The large encoders do run in half precision on batches sorted by length with training and test texts together (proto/big_enc_bench.py:31 and 47, proto/midlayer_screen.py:50 and 57-68). Expert 8 is wrong that big_enc_bench.py does not ask for half precision: line 31 does. No encoder revision is named in the loading code.
- **Needs:** The cached texts and embeddings exist only on the original machine. The runs are small and fit the card.

<a id="experiment-34"></a>
#### 34. Do recorded verdicts survive other averages and a class-prior scale?

2 experts · value 2 · chance 80 % · hours

- **Why:** 'Mean bits per test row' is in fact an unweighted mean of task means. The large decisions (the champion over 619+e5, for example) will hold under every reasonable average, but several decisions near the 0.002 threshold will change with the definition.
- **Design:** Without fitting, recompute about ten recorded comparisons from the stored per-task scores under these definitions: task mean, source mean, pooled test rows, share of class-prior bits removed (ratio of sums as the main figure), median task, with and without Diversity, and without the one-class task. Use one common standard error with the small-cluster factor and sign tests over tasks and over sources. Include the close comparisons (single family against champion, leave-one-out prior, tap, MPNet), since only those can flip. Mark flips, then choose one definition from the purpose of the metric and add a prior-bits column to the tables.
- **Success and stop:** The present practice is upheld if at most one of ten verdicts flips; if three or more flip, task mean and source mean must both pass in future plans. Fix the list of comparisons and the meaning of a verdict before computing.
- **First test:** Two comparisons, champion against 619+e5 and single family against champion, under task mean, source mean and no one-class task: if nothing moves by more than 0.002 bits, reduce the rest to a footnote.
- **Earlier work:** [research/analyses.md:417](research/analyses.md#L417) — One alternative average (by test size) and the class-prior loss (line 331) were computed once for the old single-encoder reference, and later reports add a mean over sources. Nobody checked systematically which present verdicts depend on the definition.
- **Facts checked (confirmed in the files):** portfolios.score returns 0 for a one-class task (proto/portfolios.py:90-91), so 0.3956 over 100 tasks is 0.3996 over 99. portfolios.paired has the small-cluster factor (line 113) and added_family.paired does not (line 58). Handover.md:22 gives 0.492 where the panel's briefing gives 0.4839 for logistic regression.
- **Needs:** The score files hold the number of training rows but not test labels, so pooling over test rows and the class-prior scale need the stored arrays on the original machine. The other definitions work from the repository.

<a id="experiment-35"></a>
#### 35. A small weighted task panel to replace the 100 development tasks

2 experts · value 2 · chance 25 % · hours

- **Why:** Many of the 100 development tasks are near-copies of each other (46 of 200 runs are CUAD, 20 LearnedHands, 30 Wikipedia chemistry). A weighted short form of about 20 tasks from different groups should give the same keep-or-drop verdicts as all 100, as short clinical questionnaires do.
- **Design:** Build the matrix of idea by task differences from the stored files for BGE. Compute the effective number of independent tasks after removing each idea's mean. Choose panels of 10, 15, 20, 25 and 30 tasks with non-negative weights on one set of mechanisms and test them on ideas from other mechanisms. Controls: random panels, and random panels balanced over the 12 hand-made families. Check externally on the later additions (e5, MPNet, multilingual-e5-large, BGE-M3, layer-16 tap). Use the panel for screening only, never for claims.
- **Success and stop:** Success: a panel of at most 25 tasks has a root mean square error under 0.003 bits on held-out ideas, misses none with a gain above 0.005 bits, and beats the family-balanced random panel. If the balanced random panel is as good, use that one and drop the learned weights.
- **First test:** Effective number of tasks and 1000 family-balanced random panels on the completed BGE ideas: if panels of 30 already miss by more than 0.005 bits, stop.
- **Earlier work:** [research/screening.md:3](research/screening.md#L3) — The project shortened screening by using a cheaper encoder on all 100 tasks. It never reduced the set of tasks or estimated how many independent tasks there are.
- **Facts checked (confirmed in the files):** champion_dev.json lists 23 CUAD, 10 LearnedHands and 15 Wikipedia chemistry tasks among 100, as claimed. The per-idea JSON folders are not in this copy; proto/results/ideas holds only lists here, though .gitignore excludes only their arrays, logs and lock files.
- **Needs:** It needs the per-idea result files from the original machine. Those trials change a single-encoder model, so transfer to today's fused family is doubtful and can be checked on only a few family additions.

<a id="experiment-36"></a>
#### 36. Which old verdicts could change under the corrected leave-one-out prior?

2 experts · value 2 · chance 12 % · a day

- **Why:** The leave-one-out prior fix moved most reading families as one block, but `rc` did not follow it: its two Ricci diffusion columns still use the constant prior. The size of the move can be predicted from class count, rows per class and family. If so, most verdicts recorded before the fix can be cleared or flagged without refitting.
- **Design:** First run every reading helper on fixed random inputs and list those that differ from the shared function. Then make a ledger of verdicts within 0.004 bits of their pass mark, each with prior, date and script, marked untouched, cannot flip or could flip. Refit at most four 'could flip' ideas together with their reference, on the 22 development tasks with more than two classes, under both priors. Leave out the optimal transport and the regression: three tasks carry most of the movement.
- **Success and stop:** The concern is confirmed if at least one of the four idea-minus-reference differences moves by more than 0.004 bits and two paired standard errors. It is dismissed if none moves by more than 0.002.
- **First test:** Extend audit_loo.py to all helpers on random inputs; if only the intended kernels differ, just the change of prior is left to check.
- **Earlier work:** [research/synthesis_2026-12-15.md:152](research/synthesis_2026-12-15.md#L152) — Idea 2350 already refitted the old single-encoder reference with the leave-one-out prior on 100 BGE tasks and found no change, which both proposers missed. Whether differences between ideas survive the change was not tested.
- **Facts checked (partly right):** The Newsgroups20 numbers are right (proto/results/champion_prior.json:329-342), and the Ricci columns do keep a constant prior. But most private copies already call the shared sslr.loo_prior (e.g. ideas_s5.py:36, ideas_s6.py:141, ideas_wave1b.py:50); clear exceptions are _cl_readings (ideas_wave2c.py:67) and the Ricci columns (ideas_wave2b.py:145).

<a id="experiment-37"></a>
#### 37. Check whether the local language model has memorised the benchmark rows

1 expert · value 2 · chance 50 % · days

- **Why:** If the language model has memorised benchmark rows, its few-shot accuracy will drop on newly made rows with the same rule, and it will complete real rows better than reworded ones. I expect little memorisation on Diversity and clear signs on popular sets such as DBpedia, IMDB and AG News.
- **Design:** Start with regenerated rows: write a generator for the Diversity template with new names, states, claims and amounts and matched class shares. Compare few-shot accuracy and bits on 150 original and 150 new rows per task, with the same retrieved examples. Run j_e5 on the same new rows as control for difficulty. Do the completion probe on 12 public tasks, with texts published after the model's release as reference, only if the server supports it and language-model features are actually going to be used.
- **Success and stop:** Cleared if the drop on new Diversity rows is under 5 accuracy points more than that of j_e5 and fewer than 20 % of probed tasks are flagged. Gains on public pools count as unproven if at least half are flagged.
- **First test:** Few-shot accuracy on 150 new against 150 original rows for Diversity3 and Diversity5, with j_e5 as control.
- **Earlier work:** [research/idea_notes.md:1346](research/idea_notes.md#L1346) — This was only noted as a limit, and about the encoders. No test of whether the language model or an encoder had seen the benchmark rows was found.
- **Facts checked (partly right):** Few-shot accuracy on Diversity is indeed 87 to 95 % (proto/results/xp/336). But the model beat the old reference on only 15 of 100 tasks, and its best calibrated Diversity scores (0.19 to 0.55 bits) are far worse than the champion's 0.02 to 0.10, so there is little advantage over the champion to explain.
- **Needs:** xp_llm.py asks only for the first answer token through the chat interface; the completion probe needs probabilities of prompt tokens, and whether the server returns them is unchecked. The generator must also copy the sentences that state whether the parties are diverse and the amount was met (analyses.md:157).

<a id="experiment-38"></a>
#### 38. Score the project's own forecasts and the shrinkage of first results

1 expert · value 2 · chance 30 % · hours

- **Why:** The win probabilities committed before the trials carry some ranking information but are poorly calibrated, and gains selected on split 0 shrink by a predictable factor on later pools. A shrinkage rule fitted to the archive would then forecast confirmation better than the raw split-0 number does.
- **Design:** Join the forecast table to the measured results by idea number and compute the Brier score against a constant forecast, a calibration table and the rank correlation of predicted with measured change. Separately, tabulate every comparison that has a split-0 score and a later pool, marked by whether it was selected on split 0. Fit a single shrinkage factor, holding out one line of work at a time.
- **Success and stop:** Useful if the shrinkage rule cuts the mean absolute error of later gains by at least 20 % against 'later equals first' on held-out lines of work. Dropped with fewer than 15 independent pairs; a Brier score no better than the constant means the priors stop ordering the queue.
- **First test:** Compute the Brier score and rank correlation for the roughly 80 ideas from the two existing tables.
- **Earlier work:** [research/idea_trials.md:3](research/idea_trials.md#L3) — The table puts predicted ranks beside measured results, and single notes say whether the prior was right, but no calibration score, rank correlation or shrinkage slope was found. The earlier gain predictor (ideas 308 and 309) worked per task, not per idea.
- **Facts checked (confirmed in the files):** research/idea_priors.tsv holds p_win and d_pred, and about 80 ideas in research/idea_trials.md have both a prior rank and a measured result; about a third of those gained on average. Only a few lines of work have both a split-0 score and a later pool (windows, sentence means, soft OR, e5, mpnet, large encoders, taps, sparse head).
- **Needs:** The forecasts were made for an old single-encoder reference. The split-0 against later-pool part will probably have fewer than 15 truly independent pairs.

<a id="experiment-39"></a>
#### 39. How many independent directions do the recorded trials really contain?

1 expert · value 2 · chance 30 % · hours

- **Why:** The hundreds of recorded trials are variations of a few experiments. After removing task and idea means, I expect at most six directions of per-task gain to reproduce, with many readings-only ideas loading on the same one (ContractNLI and OPP115 against small legal sets).
- **Design:** Build the table of per-task gains for every idea that ran on both BGE and MiniLM, and a second table of the champion's families on splits 0 and 1. Remove task and idea means and the noise of the shared reference, then take singular values of the product between the two replicates, so that private noise cancels. Compare with permutations of tasks within the 12 task families, with and without Diversity. Test whether a panel of 30 tasks chosen on half of the ideas predicts the full mean of the other half.
- **Success and stop:** Success if at most 6 directions exceed the 95 % permutation level and the 30-task panel predicts held-out idea means with an error under 0.002 bits. Dropped if no direction, or more than 15, exceeds it.
- **First test:** Correlate the centred per-family gains between splits 0 and 1 in champion_dev.json; stop if they do not repeat.
- **Earlier work:** [research/synthesis_2026-12-15.md:56](research/synthesis_2026-12-15.md#L56) — Correlations over tasks were computed between the gains of five or six bank ideas, and they were found highly complementary (r from -0.66 to +0.12). The proposer missed this; a decomposition of the whole table with a check across replicates is new.
- **Facts checked (partly right):** The per-task score files of the ideas are in this copy (proto/results/ideas/<number>/<encoder>__<task>_s0.json, both encoders for idea 0), contrary to the stated risk; only the prediction files of the families are missing. The 'expected correlation' column in the roadmap (line 190) is indeed a judgement, not a measurement.
- **Needs:** All ideas share the same reference, so its noise enters every column and can create a false common direction; express gains against an independent baseline or remove it explicitly.

<a id="experiment-40"></a>
#### 40. Estimate label error with several raters, checked on annotator votes

1 expert · value 2 · chance 20 % · days

- **Why:** On several poorly scored tasks (TweetEmoji 3.288, FR_MedicalAbstracts 1.186, StanceFeminist 1.038 bits for the champion) much of the remaining loss is disagreement about labels, not model error. A latent-class model fitted by expectation-maximisation can estimate that share, but only if classifier correlation is modelled; the plain version will overstate label error.
- **Design:** Calibrate on two or three sources that publish votes, such as the original hate-speech release behind FR_HateSpeechOffensive. Raters are the word-based model, a kernel-only model, an e5-only linear model, the language model and the given label. Compare a latent-class model with independent raters, one with a row-difficulty effect, and one treating all embedding models as one rater. The control is simulated rows with zero label error and the measured correlation of model errors. Only if both checks pass, estimate label error on five poorly scored tasks and read 40 disputed and 20 undisputed rows blind.
- **Success and stop:** Error rate within 3 percentage points of the vote-derived rate and below 2 % in the zero-noise simulation. Killed if the simulation reports over 5 %, or if the reader upholds at least 75 % of the disputed labels.
- **First test:** The zero-noise simulation with realistically correlated raters: if it reports over 5 % label error, stop.
- **Earlier work:** [research/analyses.md:29](research/analyses.md#L29) — The earlier estimate used one model's neighbour readings and had no truth to check against; it gave 1 % on average and 6.6 % for 'legal: other'. A latent-class model checked on sources with real annotator votes was not tried.
- **Facts checked (partly right):** The three champion scores are right (champion_fresh.json). That label disagreement causes them is a guess. The stored language-model predictions cover development tasks only, so none exist for the three named tasks.
- **Needs:** The original releases with annotator votes must be found and fetched, and the language model must be run on the fresh tasks. The hand reading should be done by a person who does not see the given label.

<a id="experiment-41"></a>
#### 41. Forecast a new pool's gain from task features before scoring

1 expert · value 2 · chance 15 % · hours

- **Why:** A Gaussian process on task-level gain, with inputs log class count, log training size, text length and plain logistic regression's out-of-fold bits plus a shared effect per source, predicts an unseen pool's mean gain with honest intervals. It should beat a constant mean with source effects, because gains differ widely by pool (-0.047 fresh, -0.013 legal).
- **Design:** Use the committed per-task differences champion minus 619+e5, with the two development splits averaged. Compare three forecasters with one whole pool left out: a constant mean with source and domain effects, the previous pool's mean with its clustered error, and a Gaussian process on log class count, log training size, text length and out-of-fold bits. Judge by log predictive density per task and by coverage of the 80 % intervals, under two or three priors.
- **Success and stop:** The Gaussian process must beat the constant-mean model by 0.05 nats per task over the held-out pools, with 70 to 90 % coverage. Otherwise only the constant-mean interval is kept.
- **First test:** Train on development and legal tasks and check whether the fresh pool's −0.0470 lies inside the forecast 95 % interval.
- **Earlier work:** [research/paper.md:668](research/paper.md#L668) — There was an out-of-sample check, which the proposer missed: the predictor of idea 308 did not rank the 30 unseen legal tasks (rank correlation +0.018 on BGE, +0.201 on MiniLM). The new idea uses a Gaussian process, the present champion and whole pools left out.
- **Facts checked (partly right):** The pool gains (−0.047 fresh, −0.013 legal) are right (idea_notes.md:1334 and :1344). The statement that no out-of-sample check of idea 308 exists is wrong (paper.md:667-670).
- **Needs:** The stored scores suffice, but plain logistic regression's out-of-fold bits must be taken from the dumps on the project machine. Only about four separate domains are available.

<a id="experiment-42"></a>
#### 42. Choose new test tasks where the champion is forecast to lose

1 expert · value 2 · chance 5 % · weeks

- **Why:** The champion's advantage holds for the mean, not for every task: it lost on MedicalAbstracts (+0.020), MTOPIntent German (+0.048) and IFlyTek (+0.041) against simpler models. A Gaussian process trained on all scored tasks can pick new tasks where it loses far more often than random picks do.
- **Design:** First, on stored scores only, leave out each source in turn and rank tasks by forecast loss against 619. If that works, list new candidate datasets with their features before any fit, and take 20 with the highest forecast loss and 20 at random, one per source. Fit champion.py once on each, and repeat every loss above 0.005 bits on a second disjoint draw of rows. Report the random group separately as the unbiased loss rate.
- **Success and stop:** At least 8 of 20 chosen tasks lose by over 0.005 bits on both draws, and more often than the random group (Fisher's exact test, 5 %). Killed at 4 or fewer.
- **First test:** With each source left out, check whether the top fifth by forecast holds at least twice the average rate of losses in the stored scores.
- **Earlier work:** [research/paper.md:668](research/paper.md#L668) — Forecasting gains from task features already failed to rank 30 unseen legal tasks. This idea uses such a forecast to choose test tasks, with a random control group, which was not done before.
- **Facts checked (partly right):** The three losses are recorded, but against different simpler models (619+e5 for MedicalAbstracts, 619 on BGE-M3 for the other two). In champion_fresh.json and champion_prior.json the champion loses to 619 by over 0.005 bits on only about 3 of 83 tasks, so there is very little to train on.
- **Needs:** Collecting 150 untouched sources is very costly, and it would use up datasets needed for confirmation pools. The forecast must first pass the test on stored scores.

<a id="experiment-43"></a>
#### 43. Does the mix of task types explain the larger gain on fresh tasks?

1 expert · value 1 · chance 15 % · a day

- **Why:** The champion's gain over 619 + e5 is −0.0470 on fresh tasks but only about −0.015 on development tasks without Diversity. If this is case mix, moving development tasks onto fresh ones by a least-cost plan should predict most of the larger gain. If not, the fresh pool covers ground the development pool never did.
- **Design:** First fit the champion's gain on development tasks from the number of classes and the LR out-of-fold loss alone, and predict the fresh and non-legal means. Only if that leaves a gap, add a source-weighted transport plan between pools built from class count, class entropy, text length, LR loss and embedding clouds, with weights fixed beforehand. Compare with the plain development mean and with plans on shuffled task identities, and report how many fresh tasks lie outside the range of the development pool.
- **Success and stop:** Success if the transported prediction closes at least half of the gap on both the fresh and the non-legal pool and beats the two-feature regression. Dropped if it does no better than shuffled plans.
- **First test:** The two-feature regression from the JSON scores; if it already closes half of the gap or shows no relation at all, skip the transport.
- **Earlier work:** [research/synthesis_2026-12-15.md:162](research/synthesis_2026-12-15.md#L162) — A two-feature rule fitted on the development tasks was tested on the 30 legal tasks and failed (rank correlation +0.018 on BGE, +0.201 on MiniLM). The proposer cites only the in-sample fit; transport between pools and the champion's gain as target are new.
- **Facts checked (partly right):** The development gain of -0.0149 without Diversity and the fresh gain of -0.0470 are right (research/idea_notes.md:1308, 1334). But the legal gain is about -0.013, almost equal to the development mean, so there is hardly a gap to close on that pool.
- **Needs:** The pass mark must use the fresh and non-legal pools only, because the legal pool offers no gap. That leaves two target pools, both already scored.

### Explanation and use by people

<a id="experiment-44"></a>
#### 44. Do the five displayed neighbours really drive the prediction?

9 experts · value 5 · chance 65 % · a day

- **Why:** In at least a quarter of predictions, one or more of the five nearest precedents that agree with the predicted class has a true effect that is negligible or negative. Causes: level weights are signed, four reading banks may disagree, and each training row also acts through the linear part.
- **Design:** Refit j_me5l_m3_tap at its highest-evidence setting on about 12 tasks and keep the weights. For each test row, delete one stored row at a time from all four banks with weights fixed and record the change in log-odds of the predicted class against the runner-up. Compare three lists of five: by cosine, by softmax share, and by signed deletion effect; controls are random rows of the same class. Check on 3 to 5 tasks, by refitting without the row, that signs and ranks also hold when the linear part may move. Report the split of the log-odds between linear part, memory and intercept.
- **Success and stop:** Reject the unsigned card if at least 25% of cards list a same-class neighbour with zero or negative effect, or if its five rows cover less than half of the memory's movement. Accept it if wrong signs stay under 2% and coverage exceeds 70%.
- **First test:** Banking77, one legal two-class task and one sentiment task, fixed weights, no refits: count the top-five neighbours whose deletion moves the log-odds against their label.
- **Earlier work:** [research/analyses.md:156](research/analyses.md#L156) — That analysis only printed the nearest stored text for the worst Diversity errors, under the old single-encoder model. No trial removed a neighbour to see whether it drove one prediction.
- **Facts checked (confirmed in the files):** The five-example card with 'softmax weight share' is planned at FurtherImprovementThoughts.md:275 and praised at line 207. The level weights are signed and shared over four banks (proto/champion.py:73-86), and zeroing the negative ones cost 0.0324 bits (research/analyses.md:63), so the worry is reasonable.
- **Needs:** proto/champion.py stores only probabilities, so the fused model must be refitted and its weights saved. Full refits per deleted row should be limited to a few two-class tasks at fixed penalties.

<a id="experiment-45"></a>
#### 45. Measure the gap between leave-one-out training readings and full-memory test readings

4 experts · value 4 · chance 75 % · hours

- **Why:** If rows are exchangeable, a leave-one-out reading of a class-k training row and the reading of a class-k test row after deleting one random class-k row from memory have the same distribution at every temperature. The remaining gap between matched and full memory is then purely an effect of class size, predictable from the class counts alone. Any failure of the matched relation means the split has shifted or contains duplicates.
- **Design:** Hold out a stratified 20 % of the training rows, 20 times, so no test pool is spent. Compare true-class and best-wrong-class readings for three sets: memory rows with leave-one-out, held-out rows with one random same-class row deleted, and held-out rows with full memory. Do this per bank, temperature and class-size bin, with a permutation noise floor. Then score held-out rows with matched and with full memory under one fitted j_me5l_m3_tap, to turn the gap into bits. Include MTOPIntent, IFlyTek, ClincIntent, Banking77 and a few two-class tasks, and report the character bank separately.
- **Success and stop:** The matched relation holds for the dense banks if at most 5 % of tasks are rejected at the 1 % level. The gap is called harmless, and no correction is run, if going from full to matched memory changes bits by less than 0.002 in every class-size bin.
- **First test:** MTOPIntent English and ClincIntent, BGE readings only, 5 hold-outs: if the shift at the peak temperature is inside the permutation noise, report it as harmless.
- **Earlier work:** [research/idea_notes.md:1306](research/idea_notes.md#L1306) — That trial corrected only the backoff prior of training readings (champion -0.0010 and -0.0006 bits on development). The gap between training and full-memory readings was blamed for several failures (idea_notes.md:44, 108, 241) but never measured.
- **Facts checked (confirmed in the files):** proto/ideas.py:154-166 zeroes the row's own kernel weight for training rows and uses the whole memory for test rows, so a class with n rows is read from n-1. proto/audit_loo.py:85-92 changes labels only. For the character bank the matched relation cannot hold exactly, because its vocabulary is fitted with the training row included (proto/family_dump.py:88).

<a id="experiment-46"></a>
#### 46. Does deleting a training row really remove it from the model?

2 experts · value 4 · chance 65 % · a day

- **Why:** The advertised instant unlearning leaves most of a record's influence in the linear weights: forgotten rows moved from 0.2390 to 0.2943 bits, while retraining gives 0.5423, about 18 % of the way. I expect that a refit started from the old weights, with penalties held fixed, will match a full retrain closely enough to certify, and will finish within a minute.
- **Design:** Use j_me5l_m3_tap on 20 tasks, half legal, deleting 1, 5 or 20% of the rows in several random draws. Compare: removal from memory only; also a warm refit with penalties fixed but vocabulary, centring, distances and priors recomputed; the same with new five-fold evidence; and a full retrain. Measure the largest and mean probability change against the retrain, the time, and a membership attack comparing deleted rows with rows never used. List every stored object that holds numbers derived from the deleted text.
- **Success and stop:** Success: a warm refit has an attack area at most 0.02 above the full retrain, mean test bits within 0.001 of it, and under 10% of its time. If removal from memory alone fails the attack, the word 'instant' must leave README.md whatever else happens.
- **First test:** Three two-class legal tasks with 5% deleted in ten draws: memory removal, warm refit and full retrain.
- **Earlier work:** [research/synthesis_2026-12-15.md:135](research/synthesis_2026-12-15.md#L135) — Dropping 20% of rows from memory moved their bits from 0.2390 to 0.2943, against 0.5423 after a full retrain. It used the old BGE-only model, with no warm refit, no timing and no membership attack.
- **Facts checked (confirmed in the files):** The 18% figure follows from those numbers, and README.md:54 still advertises instant unlearning. FurtherImprovementThoughts.md:203 says a linear refit takes milliseconds; I found no measurement of that.
- **Needs:** fit() in proto/precond_fit.py always starts from zero and works in axes that depend on the rows, so a warm start must be written. A limit of 0.001 on every single test probability is very strict when penalty weights are nearly winner-take-all; add a mean-bits criterion.

<a id="experiment-47"></a>
#### 47. Planted labels: do neighbour readings gain when the truth is linear?

2 experts · value 4 · chance 65 % · a day

- **Why:** If labels are drawn from a logistic regression on the real embeddings, neighbour readings should gain almost nothing over logistic regression. Any gain that remains is better regularization or scale, not curved class regions. I expect less than a fifth of the real gain to survive under this null.
- **Design:** Take cached rows of about 12 tasks and replace the labels by draws from a known teacher: logistic regression fitted to all rows and rescaled to a realistic entropy, a neighbour rule as positive control, and TF-IDF only. Fit linear only, linear plus readings, and the full joint model through proto/precond_fit.py, with five draws each. Score against the teacher's known probabilities, so label noise drops out. Compare with the gain on the real labels, and price a useless block at 2, 10 and 70 classes.
- **Success and stop:** Curvature is the explanation if the gain under the linear teacher is at most 20% of the real gain; it is refuted if at least half survives. Separately, a useless neighbour bank should cost under 0.002 bits at 2 classes; over 0.005 at 70 classes would help explain the many-class losses.
- **First test:** Linear teacher with matched entropy on 8 tasks with at most 5 classes, three draws each: logistic regression against logistic regression plus one neighbour bank.
- **Earlier work:** [research/idea_notes.md:1264](research/idea_notes.md#L1264) — That test used labels with no signal at all, to expose the leaking prior. Other synthetic work used eight-dimensional toy data (research/paper.md:350-357); labels planted by a known rule on real embeddings were not tried.
- **Facts checked (confirmed in the files):** The project concludes from bagging alone that the gain is local nonlinear structure (research/idea_notes.md:556), which does not test the case of an exactly linear truth. With 40 classes and no signal the test loss stayed about 0.11 bits above the floor (research/idea_notes.md:1273), so the cost of a useless block may well grow with class count.
- **Needs:** Many-class cells need care: with 70 classes and 300 rows some classes fall below the five rows needed for the folds. Limit draws and cells to keep it to a day.

<a id="experiment-48"></a>
#### 48. Trace large losses and encoder gains to training rows and sibling groups

2 experts · value 4 · chance 40 % · days

- **Why:** Among test rows costing the fused family more than 5 bits, a minority depend on a few training rows (a wrong precedent or a near-duplicate with the other label), and the rest are honest hard cases no deletion repairs. I expect under 30 % to be repairable by removing five rows.
- **Design:** Part 1: find groups of sibling or near-duplicate texts by cosine and character n-gram overlap in the fresh pool, re-split so that each group stays on one side, and refit logistic regression, 619 + e5 and j_me5l_m3_tap, with a random split of equal sizes as control. Part 2: on about 10 tasks, take the 20 costliest test rows of the fused family, name five suspect training rows by gradient times inverse Hessian plus the exact change of the readings, and refit without them. Controls are five random rows of the same class and the five nearest neighbours. Record what each deletion costs the other test rows.
- **Success and stop:** Part 1: the gains stand if the group-wise split keeps at least 80 % of the mean fresh gain. Part 2: row curation deserves a test only if at least 30 % of large losses are repaired by 2 bits or more and the named rows beat both controls; close it if under 10 %.
- **First test:** OneStopEnglish alone: match sibling articles, split by article, and refit the linear arms to see whether the 0.177-bit gain survives.
- **Earlier work:** [research/analyses.md:421](research/analyses.md#L421) — That audit found near-duplicates carry a median 0.02 of the saving of the readings over logistic regression, with small encoders. Nobody traced losses or encoder gains to training rows; ideas 223 and 224 edited rows blindly and lost.
- **Facts checked (confirmed in the files):** OneStopEnglish went from 567 to 565 rows with 3 classes (proto/results/fresh_pool.json:6), which fits 189 articles at three levels, and it is the second largest fresh gain at -0.177 (research/idea_notes.md:1339-1340). fit_svd exists at proto/joint_screen_bench.py:29, and the one-step formula did fail at C = 1000 (research/idea_notes.md:617).
- **Needs:** Use real refits as the main measure where penalties are weak. Test labels are used, so results may explain but not select. All pools are already scored.

<a id="experiment-49"></a>
#### 49. Can a language model reader correct the champion's doubtful rows?

1 expert · value 4 · chance 25 % · days

- **Why:** On rows where the champion is unsure, a reader who sees the text and three neighbours can notice what the embeddings miss, for example the opposite rule outcome in a Diversity neighbour, and their judgement adds information beyond the model's probability. I expect it to fail on most tasks, but success would make the card part of the predictor.
- **Design:** Choose 12 tasks with at least 60 test rows below top probability 0.7, by a rule fixed on training folds. The local 35B model gives first-token probabilities with (A) text and class names, (C) also the champion's top three classes with probabilities and three labelled neighbours, and (D) the same with random neighbours of matched class. Calibrate its probabilities on 40 or more doubtful out-of-fold training rows and add them to the champion's log probability with one weight per arm shared by all tasks. Compare also with re-tempering the champion alone on doubtful rows, so that a mere calibration gain is not credited to the reader.
- **Success and stop:** Success: champion plus arm C beats both the champion and the re-tempered champion by at least 0.05 bits on doubtful rows, on at least 9 of 12 tasks, and beats arm D. Dead if the weight for C is within noise of zero.
- **First test:** Two tasks where the champion is still weak, for example a stance task and MAUD, 60 doubtful rows each, arms A, C and D; stop if no arm adds anything to the champion.
- **Earlier work:** [research/synthesis_2026-12-15.md:138](research/synthesis_2026-12-15.md#L138) — As a replacement for the classifier the local model with eight neighbours lost overall. Adding its probability to the model's was suggested in the note on idea 335 but not tested; here it is combined with the champion on doubtful rows only.
- **Facts checked (partly right):** The language model with neighbours beat the old reference on all five development Diversity tasks (for example 0.186 against 0.783 on Diversity5, proto/results/xp/336). But the champion now scores 0.02 to 0.10 bits there (champion_dev.json) with about 153 rows, so 60 doubtful Diversity rows cannot exist. The missing out-of-fold class probabilities are correctly noted: champion.py:154 stores only summed evidence.
- **Needs:** Replace Diversity by tasks where the champion is still weak, such as InsurancePolicyInterpretation, MAUD, stance and irony. Out-of-fold probabilities need refits, xp_llm.py is limited to 26 classes, and a final claim needs a new unseen pool.

<a id="experiment-50"></a>
#### 50. What does a simplified probability display cost in bits?

4 experts · value 3 · chance 50 % · hours

- **Why:** Showing three classes plus one 'all others' bar, with about seven probability steps spaced evenly in log-odds, loses under 0.01 bits on average, while the same number of evenly spaced probability steps loses several times more because 0.9 and 0.99 merge. The loss should concentrate in low-confidence rows and rare classes on tasks with 70 or more classes.
- **Design:** Treat each display as a lossy code of the stored forecast: show the top 1 to 5 classes plus 'something else', with 3 to 10 grades of confidence spaced in log-odds or in probability. Learn grade boundaries and their honest probabilities on development split 0 and apply them unchanged to the fresh, non-legal, legal and multilingual pools. Rebuild the forecast with the hidden mass spread by training class shares. Compare a fixed list with one that adds classes until 90 or 95% of the mass is covered, and report by number of classes, top probability and class size. Controls: whole percentages and the full forecast.
- **Success and stop:** Success: one fixed display with at most five grades and three names loses no more than 0.02 bits in the mean on the fresh pool. Killed if it loses more than 0.047 bits there, the champion's whole gain over 619 + e5.
- **First test:** The 29 fresh tasks with three names and five or ten grades, log-odds against linear spacing, one script on stored files.
- **Earlier work:** [research/analyses.md:248](research/analyses.md#L248) — This measured how many classes a 90% prediction set needs for the old single-encoder model. It did not price in bits what a rounded or shortened forecast loses, nor cover the champion.
- **Facts checked (confirmed in the files):** proto/champion.py:154 stores the full test probabilities of every family, so displays can be scored without fitting, on the main machine only. ClincIntent has 129 classes and ContractProvision 70 at 1.22 bits (proto/results/champion_fresh.json:95-124).

<a id="experiment-51"></a>
#### 51. Do shown predictions and neighbours mislead human reviewers?

3 experts · value 3 · chance 45 % · weeks

- **Why:** Showing the model's label before the reviewer decides will speed decisions but raise acceptance of wrong labels. Showing five labelled neighbours will anchor just as strongly, because neighbours of a confidently wrong row mostly carry the same wrong label.
- **Design:** Randomised crossover with at least three to six volunteers and rows balanced by whether the champion is right and confident. Displays: text only; text with label, probability and five neighbours; and answer first, then see the model and revise. Rotate displays by Latin square, record choice, confidence, time and serving position on a local page. Two people who do not take part check the disputed labels beforehand. Main measure: agreement with the model on rows where it is wrong.
- **Success and stop:** Harm is shown if agreement with wrong answers rises by at least 10 percentage points over text only, with a 95% interval above zero over people and rows. Answer-first is recommended if it removes half of that at no more than 25% extra time.
- **First test:** Two volunteers with 120 rows each, text only against label shown; stop if text-only error on these rows exceeds 40%.
- **Earlier work:** I searched for reviewer, volunteer, annotator, user study, display and precedent in all notes and found no experiment with people. The use of five past cases as an audit view is only asserted at FurtherImprovementThoughts.md:207.
- **Facts checked (partly right):** The claim to be tested is there, untested. But one proposed task cannot supply the rows: the champion is 98.6% right on 1000 BBCNews test rows, about 14 errors, against about 75 for EnvironmentalClaims and 63 for ClincIntent (proto/results/champion_fresh.json:46, 184 and 115).
- **Needs:** It needs several volunteers, which the project does not have on record. Use HateSpeechOffensive, EnvironmentalClaims and a finance sentiment task instead of BBCNews, and recheck the reference labels on rows the model gets wrong.

<a id="experiment-52"></a>
#### 52. Can a newcomer choose the right model from the README alone?

2 experts · value 3 · chance 50 % · a day

- **Why:** With today's documents most competent newcomers will choose a different model from the one the evidence supports, or quote a superseded score. One page that names models by function should cut both time and wrong choices sharply.
- **Design:** Someone other than the page's author fixes six questions and an answer key: model for English with small encoders, for English with a 14 GB card, for Finnish, what 619 contains, the current non-legal score, and what 0.05 bits means. Arms: the present README and Handover; the same plus a glossary; and one page naming models by function with one current score table. The local 35B model answers in ten fresh sessions per arm with a fixed reading limit. Then two or three people answer from the present documents and from the best arm. Count wrong model choices and superseded scores separately from 'not stated'.
- **Success and stop:** Success: the one-page arm has at least 30 percentage points more fully correct sessions than the present documents and beats the glossary-only arm. Kill: the present documents already give at least 80 % correct.
- **First test:** Five sessions of the local model on the present README and Handover, asking only for the English, Finnish and '619 score today' answers; stop if nearly all are right.
- **Earlier work:** No timed or scored reading test was found. STORY.md section 6 only argues about explainability, and Handover.md line 97 lists the fit/predict package as a next step.
- **Facts checked (confirmed in the files):** README.md:28-33 prints 0.6225/0.6031 and then says they were replaced; Handover.md:22-25 prints 0.5750 and line 28 gives 0.5700. Handover.md:97 confirms champion.py scores only benchmark tasks, and no glossary exists in any Markdown file.
- **Needs:** Recruiting 12 outsiders is outside the project's usual means. Use the local 35B model first and 2 or 3 people as a check. The task 'run it on my texts' cannot be done until a fit/predict program exists.

<a id="experiment-53"></a>
#### 53. What removing one training row changes, split into separate routes

1 expert · value 3 · chance 45 % · days

- **Why:** The standard influence formula (row gradient times inverse Hessian, readings held fixed) will explain only part of the effect of removing a row, because the row also acts as a stored neighbour of test rows, as a neighbour inside other training rows' readings, in the class prior, and in the text statistics and ladder scale. I expect the first two memory routes to be the largest missing terms, most of all in small classes.
- **Design:** Take j_me5l_m3_tap alone at one fixed penalty setting on 10 development tasks with 2 to 70 classes. For 40 rows per task, half random and half with large predicted effect, recompute everything without the row and refit to a gradient of 1e-6. Predict the change of the test logits by adding routes one at a time: weight gradient through the inverse Hessian, the row leaving the test readings, changed training readings, prior, and text statistics with ladder scale and centring. Report the variance explained by each route and separately by strength of penalty.
- **Success and stop:** Success: all routes together explain at least 95 % of the variance of the true logit changes on 8 of 10 tasks. If more than 20 % stays unexplained at tight convergence, make no deletion or attribution claim without a refit.
- **First test:** One two-class task with about 300 rows and 20 removals; if the plain formula with readings held fixed already explains over 95 %, the split is not needed.
- **Earlier work:** [research/synthesis_2026-12-15.md:135](research/synthesis_2026-12-15.md#L135) — Idea 218 dropped 20 % of rows from the memory without refitting: bits on the forgotten rows rose from 0.2390 to 0.2943 only, against 0.5423 after retraining. It showed that memory removal is not deletion, but did not split the remainder into routes and used the old small model.
- **Facts checked (confirmed in the files):** The planned formula held the readings fixed (FurtherImprovementThoughts.md:79). In proto/champion.py the ladder is relative to the training distances (line 69), the tap is centred on training rows (line 77) and TF-IDF is refitted, so the listed extra routes are real. README.md:54 still advertises 'instant unlearning'.
- **Needs:** About 400 warm refits of the fused family are affordable. Weakly penalised, nearly separable tasks need several Newton steps rather than one.

<a id="experiment-54"></a>
#### 54. How often do retrained or equally good models change their answers?

1 expert · value 3 · chance 25 % · a day

- **Why:** The single family and the seven-family champion tie on mean bits, yet they may give different answers on several percent of rows. Because evidence weighting is nearly winner-take-all, the champion should flip more answers after a small change in training data. That gives a reason to choose between them which mean bits cannot.
- **Design:** Part A, from stored predictions: share of rows whose top class differs between j_me5l_m3_tap alone and the champion, and between the two priors, on every pool and split by confidence. Part B: retrain the fused family, the champion and plain logistic regression on five random 95 % subsets for 20 tasks, at least half of them small tasks where the champion's top weight is below 0.99. Count changed answers, the largest probability change and switches of the winning family, and compare with equal weights over the seven families.
- **Success and stop:** Success: the changed-answer rates differ by at least one fifth of the larger rate, with the same sign on at least 75 % of the tasks where the models are not identical. Otherwise package the single family for its simplicity.
- **First test:** Part A on the 24 non-legal tasks; if under 0.5 % of rows change between the two models, limit any refits to small tasks with split evidence.
- **Earlier work:** [research/analyses.md:425](research/analyses.md#L425) — Refits on eight 80 % subsamples measured the spread of predictions for logistic regression and the old reference, showing slightly more variance for the latter. Changed answers were not counted, and neither the fused family nor the champion was tested.
- **Facts checked (partly right):** The tie in mean bits is right, but the expected disagreement on several percent of rows is doubtful. In proto/results/champion_prior.json (leave-one-out prior) the two models have equal bits to five decimals on 16 of 24 non-legal tasks and differ by over 0.0005 only on AmazonCounterfactual and MeSHDescriptors; champion_fresh.json looks similar.
- **Needs:** The pass mark of the same sign on 15 of 20 tasks cannot work where the two models are identical. Choose tasks where evidence is split, mainly small legal ones. The per-row dumps are only on the main machine.

<a id="experiment-55"></a>
#### 55. Rebuild the fused family from its written description alone

3 experts · value 2 · chance 75 % · days

- **Why:** Two implementers who receive only prose, the frozen embeddings, the texts and the split will at first differ from the recorded scores by more than 0.002 bits on many tasks. Each difference will point to a rule that is missing from the text. After repair, agreement within 0.0005 bits should be possible, because each fit is convex.
- **Design:** Give one implementer without access to proto/ a three-page description of j_me5l_m3_tap plus embeddings, texts, labels and row indices. Compare link by link with the original: distances, temperatures, readings, TF-IDF columns, folds, out-of-fold likelihoods, penalty weights and test probabilities. Start with five synthetic rows, then use 10 development tasks from 2 to over 50 classes. At each difference, note the missing sentence, supply the original value and go on; at the end score each differing choice alone in bits. A second implementer then tests the repaired text on 6 other tasks. Do this together with the planned package, whose documentation it would become.
- **Success and stop:** Success: a second implementer working from the repaired text is within 0.0005 bits in the mean and 0.002 on every task. Failure: after repair a task still differs by more than 0.005 bits for a reason nobody can name.
- **First test:** One implementer, five synthetic rows and three small two-class tasks on one CPU core: agreement within 0.0005 bits at once would end the exercise.
- **Earlier work:** [research/idea_notes.md:757](research/idea_notes.md#L757) — Two of the project's own engines were compared and a silent difference in the bias penalty was found. No independent rebuild from the text alone is recorded.
- **Facts checked (confirmed in the files):** Several choices are in the code but not in the panel's briefing or Handover.md: temperatures centred on 0.17 times the median nearest distance with a floor of 1e-4 (proto/ideas_x.py:77-82), fold seed 13 and dropping of low-weight settings (proto/champion.py:140-150). A blind first version will therefore almost surely differ.
- **Needs:** Recorded per-row predictions and embeddings are only on the original machine. The writer must be kept away from proto/, for example a model session given only the text and arrays.

<a id="experiment-56"></a>
#### 56. Do a few hub rows cause errors in the fused model?

3 experts · value 2 · chance 12 % · hours

- **Why:** In tasks with 70 to 129 classes a few stored rows sit among the ten nearest neighbours of a large share of test rows and carry votes for wrong classes, while average neighbour quality looks healthy. I note my prior at 30 %: the encoders were trained to spread texts out, and correcting hubs has not paid on average.
- **Design:** For each of the four neighbour banks, count how often each training row is among the ten nearest of the others; report skewness and the overlap of the top 2% between banks against chance. Then, with fitted weights frozen, remove the top hubs from their own bank only and rescore. Compare with random rows of the same label and with rows matched on label and neighbour distance but with ordinary counts. Use all tasks with 20 or more classes plus 20 two-class tasks.
- **Success and stop:** Hubs matter if removing them changes mean bits by more than 0.002 beyond the matched control, with a clustered interval excluding zero. Otherwise close the direction, including further density normalisation.
- **First test:** Counts only, on MTOPIntent, IFlyTek, ClincIntent and Banking77; stop if the top 1% of rows reach under 10% of test rows in every bank.
- **Earlier work:** [research/idea_notes.md:328](research/idea_notes.md#L328) — A hubness correction of distances lost +0.0054 bits and density normalisation was neutral at +0.0012 with wins on some families, both on single encoders. Neither counted the hubs or deleted only them against matched rows.
- **Facts checked (confirmed in the files):** The outcomes are as quoted (research/idea_notes.md:325-328 and 668-671), and the statement that hubs are mild was a prior guess, not a count. The champion does lose on MTOPIntent and IFlyTek (research/idea_notes.md:1390), but nothing links that to hubs.
- **Needs:** Counting uses cached embeddings; the deletion step needs a refit that keeps the weights, since only probabilities are stored. With 7 to 14 rows per class, rows matched on class and distance will be scarce.

<a id="experiment-57"></a>
#### 57. How many distinct predictors stand behind the project's model names?

2 experts · value 2 · chance 45 % · hours

- **Why:** The names in circulation (619, 619c, jc, rc, tot, j_e5, j_me5l, j_me5l_tap, j_m3_sp, champion and others) come from far fewer independent ingredients, and their predictions have an even lower rank. I expect at most five components to carry 95 % of the variation between families.
- **Design:** From stored predictions under the leave-one-out prior, compute for each pair of the seven champion families, and for the other fused families where the prior matches, the mean Jensen-Shannon divergence, the correlation of row losses and the gain of a 50/50 average over the better one. Cluster on development split 0 and check the grouping on the non-legal and fresh pools. Set the tolerance by refits of one family with other fold seeds. Deliver one table with old name, ingredients read from code, group and one current score, and correct the 0.492 and 0.453 entries. Drop the ridge prediction from ingredients: there are too few families for it.
- **Success and stop:** Success: at most six groups cover all families and at least 80 % of pairs are grouped alike on development and non-legal tasks. Kill: more than 40 % of pairs change group between pools.
- **First test:** The 7 by 7 divergence matrix of the champion families on the 24 non-legal tasks, from stored files.
- **Earlier work:** [research/idea_notes.md:776](research/idea_notes.md#L776) — Leave-one-family-out tests measured usefulness inside portfolios 617 and 618, mostly finding one joint family enough. No map of which families give the same predictions was found.
- **Facts checked (confirmed in the files):** LR on development split 0 is 0.492 in Handover.md:22 but 0.4839 in the panel's briefing and research/idea_notes.md:800; 617 shows a similar gap (0.453 against 0.4458), so the Handover row looks like an older or mistaken source. Bits per task for all seven champion families are in proto/results/champion_*.json; the row-wise predictions are only on the main machine.
- **Needs:** The .npz dumps are not in git, so it must run on the main machine. Do not mix the constant and leave-one-out priors.

<a id="experiment-58"></a>
#### 58. Which confusing project terms cause wrong decisions by readers?

2 experts · value 2 · chance 35 % · a day

- **Why:** A few names cause most wrong model choices by competent strangers, and those errors stay when reader ability is modelled. I expect at most five of about fifteen terms to carry over half of the errors, with '7210/LR', '619' (pre-fix or refitted value), '619+e5 outside English' and 'champion' (seven families or the fused family alone) among them.
- **Design:** Write 24 questions with checkable answers, each tagged beforehand with the terms it needs. The local 35B model answers them from (a) README, Handover and CHALLENGES, (c) the same plus a one-page model card and glossary, and (d) that page with one entry removed at a time, in three question orders. Score right, wrong and 'not stated' separately. Add a control glossary of equal length made of the least confused terms. Run it as a follow-up to experiment [52](#experiment-52), with the same questions.
- **Success and stop:** Success: the page raises correct answers from at most 16 to at least 22 of 24, and four or fewer entries account for at least 70 % of the errors. Kill: the present documents already give 21 or more.
- **First test:** One pass of the 24 questions on the present documents only; stop at 21 or more correct.
- **Earlier work:** No test of readers or of project terms was found under glossary, newcomer, reader or comprehension. It overlaps strongly with experiment [52](#experiment-52) and adds only the attribution of errors to single terms.
- **Facts checked (confirmed in the files):** Two scores for one champion stand in Handover.md:24 and :28. 'Virgin' for the 43 multilingual tasks (Handover.md:56) conflicts with research/idea_notes.md:1354-1355, which says they are not unseen. The members of 619 are spelled out in research/idea_notes.md:778 and proto/portfolios.py:37, not in the README.
- **Needs:** 24 or more human readers and a hidden-state model are out of proportion, and ten questions cannot identify fifteen term effects. Use the local model with entries removed one at a time, plus one or two people.

<a id="experiment-59"></a>
#### 59. Can readers see one bit of difference in displayed confidence?

1 expert · value 2 · chance 50 % · days

- **Why:** With plain linear probability bars, readers cannot tell 0.97 from 0.985 or 0.995 from 0.9975 reliably, although each pair differs by one bit of surprise when wrong. A bar on a logarithmic scale of the error chance ('1 in 33', '1 in 67') makes the same pairs easy; a printed percentage may be enough by itself.
- **Design:** First pool the stored fresh and non-legal predictions and measure whether error rates really halve between confidence 0.97, 0.985, 0.995 and 0.9975. If they do, show 12 readers pairs of cards one after the other whose error chance differs by 0, 0.5, 1 or 2 bits. Compare a bar with whole percent, a percentage with one decimal and no bar, and a logarithmic bar with 'one in N'. Ask which is more likely to be wrong, and add a short accept-or-check decision so that a readable scale is not mistaken for a useful one.
- **Success and stop:** A display passes if one-bit pairs are answered correctly at least 75 % of the time at every level at which the model itself is calibrated. The special scale is dropped if a plain percentage with one decimal passes too.
- **First test:** No people: pooled observed error rates of the champion in the confidence bands around 0.97, 0.985, 0.995 and 0.9975; if they do not halve, the fine scale is pointless.
- **Earlier work:** No study of how people read confidence was found under display, visual, reliability or person. The records hold only reliability tables for researchers (research/analyses.md, section 285).
- **Facts checked (partly right):** The arithmetic is right: 0.97 to 0.985 and 0.995 to 0.9975 each halve the error chance, and no display exists (explain is only planned, FurtherImprovementThoughts.md:275). But much of the result is known beforehand: a 60 mm bar differs by 0.15 mm between 0.995 and 0.9975, and whole percents round both to about 100.
- **Needs:** It needs about 12 outside readers. A preliminary check must show that the model's 0.995 and 0.9975 are truly different error rates, or the finer scale shows precision that is not there.

<a id="experiment-60"></a>
#### 60. Time a person labelling hard and easy rows, blocked or interleaved

1 expert · value 2 · chance 40 % · a day

- **Why:** Rows on which the model is unsure take at least 1.5 times as long and are mislabelled more often than sure rows of equal length, and the excess is larger when hard rows come in unbroken runs than when they alternate with easy ones.
- **Design:** One person, three tasks (sentiment, topic, legal), 80 rows each: 40 hard and 40 easy by out-of-fold entropy, matched on word count. Serve blocks of 10 that are all hard, all easy or alternating, in balanced random order, with the model's label hidden. Fit log time and agreement on words, entropy, block type and position. Use the time ratio to re-score the active-learning simulation (idea 238) per minute instead of per label.
- **Success and stop:** Success if the hard-to-easy time ratio at equal length is known within a factor of 1.3 (95 % interval). The case for limiting hard runs is dropped if alternating blocks are neither 10 % faster nor 5 percentage points more accurate on hard rows.
- **First test:** One person labels 60 short texts in one sitting; if the hard-to-easy time ratio is below 1.1, treat time as constant and stop.
- **Earlier work:** [research/synthesis_2026-12-15.md:137](research/synthesis_2026-12-15.md#L137) — Only a simulation of choosing uncertain rows exists, and it lost to random choice while counting every label as equal cost. No human labelling time or error was ever measured; idea 255 (annotator distributions) was dropped for lack of data.
- **Facts checked (not checkable from the files):** No timing or annotator data exists in the project (research/idea_notes.md:167). The 'break-even map' whose numbers this should replace is not in the records either.
- **Needs:** Needs human volunteers, which the machine cannot supply. With one person it is a pilot about that person only, and the per-row predictions and texts exist only on the main machine.

<a id="experiment-61"></a>
#### 61. Do the eight most influential training rows teach a reader the task?

1 expert · value 2 · chance 15 % · days

- **Why:** If a few training rows really carry the learned rule, a reader shown only the 8 most influential rows should label new texts better than one shown 8 random or 8 central rows. I expect success on clause and topic tasks, and failure where influence picks odd boundary cases.
- **Design:** On 15 development tasks with 2 to 4 classes, give the local 35B model eight fixed training rows with neutral letters as labels: the most influential rows balanced by class, three random balanced draws, or the rows nearest each class centre. Add an arm with rows chosen for the model's own correct leave-one-out answers, a cheap rival that needs no influence code. Score 60 test rows per task in calibrated bits and accuracy, with the temperature fitted on other training rows. Use people only if the model shows an effect.
- **Success and stop:** Success: with neutral labels, influential rows beat the mean of the random draws by at least 0.05 bits on at least 11 of 15 tasks, and beat the class-centre rows. Dead if they are no better than either.
- **First test:** Five tasks, 40 test rows, neutral labels: class-centre rows against three random draws, which needs no influence code; if the choice of rows hardly matters, stop.
- **Earlier work:** [research/synthesis_2026-12-15.md:138](research/synthesis_2026-12-15.md#L138) — Idea 336 gave the same model eight retrieved neighbours per query and it lost clearly to the classifier. Here the eight examples are fixed per task and the question is teaching a reader, not competing.
- **Facts checked (partly right):** proto/xp_llm.py does have the prompting, first-token probabilities and a temperature fitted on 50 validation rows (lines 29-41 and 84-88). No influence scores exist anywhere, so the teaching set depends on code still to be written, as in experiment [48](#experiment-48) or experiment [53](#experiment-53).
- **Needs:** Influence scores must be built and checked first. The local model is slow and shared; prompts with long legal texts need clipping.

<a id="experiment-62"></a>
#### 62. Does a clear display matter more than a better model for decisions?

1 expert · value 2 · chance 10 % · weeks

- **Why:** Real readers working through a queue make cheaper accept-or-check decisions with plain logistic regression shown as 'wrong about 1 time in N' than with the champion shown as confidence bars. The reason would be that 0.97 and 0.997 look alike as bars but call for different actions.
- **Design:** First simulate: with stored fresh-pool predictions, compute the decision cost of an ideal reader for the champion and for logistic regression at several cost ratios, then again after rounding the confidence to what each display lets a reader see (a 60 mm bar with 1 mm error, whole percent, five grades of 'one in N'). Only if the display loss is as large as the model gain, run a within-reader pilot with champion and logistic regression crossed with bar, percentages and 'one in N'. Include rows at their natural frequency.
- **Success and stop:** Go on to people only if the simulated loss from the bar exceeds the champion's gain in decision cost at a realistic cost ratio. With people, the claim holds if logistic regression with 'one in N' costs less than the champion with bars, 95 % interval below zero; it dies if plain percentages do as well as 'one in N'.
- **First test:** The simulation alone, no people: compare rounding loss with model gain on the 29 fresh tasks.
- **Earlier work:** [research/analyses.md:244](research/analyses.md#L244) — That analysis used an ideal decision maker on two-class tasks with older small-encoder models and found almost equal cost. No study with real readers or displays was found.
- **Facts checked (partly right):** The fresh scores 0.6639 and 0.8141 are right (the panel's briefing), and DESIGN.md:453 has the quoted heading. But that section speaks of programs, ablations and certificates, not of confidence displays, and no bar display exists in the project to be improved.
- **Needs:** It needs up to 24 volunteers and an earlier simulation that is not part of this proposal. The desktop is enough for everything else. Start with the simulated ideal reader.

<a id="experiment-63"></a>
#### 63. Is a small explanation card read as well as a full one?

1 expert · value 1 · chance 40 % · weeks

- **Why:** Readers shown a reduced card (three classes, three neighbours, one support bar per class) order two predictions by confidence as accurately as readers shown everything, and faster. The exception, if any, will be rows below 0.5 confidence on tasks with many classes.
- **Design:** Wait until the fit/predict package has an explain function. Then take rows from topics that laypeople can read, half of them with low confidence or a rare class, and show each reader three fixed cards: top three classes with three neighbours, the full card, and top class with a percentage only. Ask for the chance that the prediction is right and whether to accept or check it. Compare accuracy of judgement and time within readers, with order balanced.
- **Success and stop:** Success: the reduced card is at most 5 percentage points worse than the full card, by the 95 % interval, overall and at most 8 in the difficult half. If the percentage alone does as well, neither card is justified by this task.
- **First test:** Two readers, 40 trials each, percentage only against the full card; stop if the percentage alone does as well.
- **Earlier work:** No reader study or card comparison was run. The explanation card with five precedents is only a proposal (FurtherImprovementThoughts.md:275).
- **Facts checked (partly right):** The card with probabilities and top five precedents is described in FurtherImprovementThoughts.md:275 but was never built, so both the 'full' and the 'reduced' card must first be invented. The record files hold bits per task; per-row probabilities exist only in dumps on the main machine, and neighbour lists would have to be computed.
- **Needs:** It needs 16 outside readers for a product that does not yet exist. The adaptive Gaussian process with four readers is needless; compare two or three fixed cards.

<a id="experiment-64"></a>
#### 64. Do easy rows mixed into a review queue keep reviewers accurate?

1 expert · value 1 · chance 5 % · weeks

- **Why:** A queue of uncertain cases only tires reviewers and lets their errors drift upwards within a session. Adding about 25 percent clear cases, some with known answers, should lower the late-session error on hard rows enough to repay the added reading.
- **Design:** Reduce it to one reviewer and one session of 256 uncertain rows with suggested labels, wrong suggestions spread evenly and screen sizes of 16 and 21. Compare seconds and errors between the first and last thirds after removing word count and confidence. Build the mixed-queue arm only if there is drift, and then with at least six reviewers; the Fourier analysis adds little to a plain trend test.
- **Success and stop:** Success only if late-session error on hard rows is at least 5 percentage points lower in the mixed queue, with a 95 % interval below zero and at most 25 % more total time. Dead if there is no drift in time or errors in the uncertain-only sessions.
- **First test:** One reviewer does one uncertain-only session of 256 rows; without drift between the first and last thirds, stop.
- **Earlier work:** No trial of reviewer behaviour was found. FurtherImprovementThoughts.md:259-260 only proposes sending borderline cases to people, and says nothing about how the queue affects them.
- **Facts checked (not checkable from the files):** Reviewer fatigue and automatic agreement cannot be checked in any project file. The records hold model scores only, and there is no reviewing tool or log.
- **Needs:** Needs several reviewers for two long sessions each and a serving tool. With one or two people, a 5-point difference in error on roughly 64 to 85 hard rows (the last third of a session) lies well inside sampling noise.

### Active learning, noise and drift

<a id="experiment-65"></a>
#### 65. Fixed labelling budget: second opinions or new rows?

3 experts · value 4 · chance 30 % · days

- **Why:** With 10 to 20 % wrong labels, spending a fifth of a fixed label budget on re-checking the rows the model finds most surprising should beat labelling new rows. With clean labels it should lose. The crossover noise level is the useful result for anyone running a review.
- **Design:** Simulate first: 20 development tasks with at least 500 training rows, a budget of 80 % of the rows, and errors at 0, 5, 10 and 20 %, random or sent to the most confused class. Arms: all budget on new rows; a fifth on second labels for the rows with the highest leave-one-out surprise; a fifth on second labels for random rows. The second label is as fallible as the first, and disagreements are stored as half labels. Fit logistic regression and j_me5l_m3_tap, 3 seeds, clean test labels. Then check the crossover on one or two public datasets with rater identities, single opinions against three per text.
- **Success and stop:** Success: targeted second labels beat new rows by at least 0.01 bits at 10 % errors on at least 14 of 20 tasks and also beat random second labels. Kill if new rows win at every error rate up to 20 %; the advice is then always to label more rows.
- **First test:** Five tasks, 10 % random errors, one BGE model: stop if fewer than 30 % of the rows sent for a second opinion are truly wrong.
- **Earlier work:** [research/idea_notes.md:496](research/idea_notes.md#L496) — Idea 223 dropped stored rows that disagree with their neighbours and lost; idea 224, learned row weights, lost too. Both ran on clean data without a labelling budget, whereas this asks whether a paid second opinion beats a new row.
- **Facts checked (confirmed in the files):** The losses of 223 and 224 are recorded (research/idea_notes.md:360-363 and 495-498), and the label audit 620 is only planned (research/experiment_roadmap.md:56). That precond_fit.py lacks row weights is right: its loss is an unweighted mean (proto/precond_fit.py:98).
- **Needs:** Fractional row weights must be added to precond_fit.py and the kernel sums, and copies of a text must be left out together. Real rater data with identities need downloading; the simulation needs nothing new.

<a id="experiment-66"></a>
#### 66. Planted label errors: damage by error shape, finding them, undoing them

2 experts · value 4 · chance 55 % · days

- **Why:** Errors a tired person makes fall on ambiguous rows and go to the neighbouring class. At the same rate they should cost fewer bits than uniform flips, yet be much harder to find by leave-one-out surprise, so audits tested on uniform flips look better than they are.
- **Design:** On 12 development tasks with 2 to 28 classes, corrupt training labels only, at 0, 10 and 20 %, in three ways: uniform, class-dependent, and concentrated on ambiguous rows as judged by a separate model. Penalties are chosen on the corrupted rows, as in real use. Compare logistic regression, the 619-style BGE family, j_me5l_m3_tap and the same family with the q = 0.85 reading, 3 to 5 seeds. Measure how many planted errors are among the 5 % of rows with the highest leave-one-out surprise. Add the expectation-maximisation noise model only if the loss at 20 % is large.
- **Success and stop:** Success: at 10 % errors, audit precision in the top 5 % is at least 20 points lower for ambiguity-driven than for uniform errors, or the damage differs by at least 0.010 bits beyond two standard errors. Kill if precision differs by under 5 points and damage by under 0.005 bits. The noise model must win back a third of the loss and cost at most 0.002 bits on clean data.
- **First test:** Four tasks with 0 and 20 % uniform and ambiguity-driven errors, logistic regression and the BGE family: stop work on repair if the family loses no more than logistic regression and under 0.03 bits.
- **Earlier work:** [research/experiment_roadmap.md:56](research/experiment_roadmap.md#L56) — This was only a plan; no result with planted label errors on the text tasks was found. The idea adds the shape of the errors, a fallible auditor and a fitted noise model to the plan.
- **Facts checked (partly right):** Idea 612 was run on clean data only, at −0.0019 on BGE (research/idea_notes.md:692), and analysis 45 estimates about 1 % suspicious rows (research/analyses.md:27-29). That cold neighbour readings suffer more than logistic regression from wrong labels is asserted in FurtherImprovementThoughts.md:217 but was never measured.
- **Needs:** The full grid is too large for one machine with one process, so begin with about 12 tasks and few arms. Soft labels in the loss need a small change to precond_fit.py; the q = 0.85 reading must be ported to the fused family.

<a id="experiment-67"></a>
#### 67. Train and score on real annotator votes, and compare with uniform label flips

2 experts · value 4 · chance 50 % · days

- **Why:** Where several people labelled each text, vote shares used as training targets should lower bits, because ambiguous texts stop acting as confident neighbours. Votes also show how much of the remaining loss is human disagreement that no model can remove.
- **Design:** Build tasks from several public vote datasets, counting tasks from one release as one source, with new splits. Training arms on the same rows: majority label; vote shares in loss and neighbour mass; majority smoothed to the same mean entropy per class with softness shuffled among rows (the control); one vote drawn per row; uniform flips at the same rate. Fit logistic regression first and j_me5l_m3_tap alone second, 5 draws. Score expected bits under the test votes and also bits on the majority label, and report vote entropy as an estimate of the floor.
- **Success and stop:** Success: vote shares beat the majority label by at least 0.005 bits on the vote score, beat the shuffled-softness control, win in at least 80 % of sources, and cost at most 0.002 bits on the majority label. Kill if the control does as well.
- **First test:** On three vote datasets fit plain logistic regression on multilingual-e5-large with majority labels, vote shares and shuffled softness, and stop unless vote shares beat the shuffled control on at least two.
- **Earlier work:** [research/idea_notes.md:167](research/idea_notes.md#L167) — Idea 255 was never run for lack of vote data. Idea 107 mixed logistic regression probabilities into the stored labels and was neutral (idea_notes.md:460-463), but used no human votes. This idea brings in real votes.
- **Facts checked (partly right):** HateSpeechOffensive is in the fresh pool with 2000 rows and 3 classes (proto/prep_fresh.py:26, proto/results/fresh_pool.json:4), but only text and label were stored; that the original release holds vote counts could not be checked here. No label noise result was found, as the proposers say.
- **Needs:** New datasets must be downloaded, checked for licence and columns, and encoded. Neighbour readings already accept fractional labels, but the fitting loss takes whole class numbers (proto/sslr.py:175-182), so precond_fit.py needs a soft-target loss.

<a id="experiment-68"></a>
#### 68. Why did active learning lose: outlier tasks, borrowed penalties or skewed classes?

2 experts · value 4 · chance 35 % · a day

- **Why:** The recorded verdict that random sampling beats margin sampling rests almost wholly on the five Diversity tasks, and on model settings chosen with the full validation set but fitted on few rows. With settings chosen from the acquired rows and the class prior corrected, margin sampling will at least match random sampling.
- **Design:** Split active() in proto/xp_sim.py into select, label and refit. Cross the selection rule (random, margin, half and half, one row per cluster) with the fit (borrowed penalty, penalty by 5-fold validation inside the acquired rows, and the latter plus a class prior correction estimated from the random part; the true pool prior is an upper bound). Use 24 or more tasks balanced between two and many classes, 5 seeds and budgets of 40, 100, 200 and 300 labels where the pool allows. Report every mean with and without Diversity, and confirm only the best cell with j_me5l_m3_tap.
- **Success and stop:** Success: a non-oracle strategy beats random with the same fit by at least 0.01 bits without Diversity at 200 labels (or the largest budget the pool allows), sign test p < 0.05, in at least 4 of 5 seeds. Kill the method if none beats random by 0.002 bits at any budget; correct the record either way.
- **First test:** Rerun random and margin with the borrowed and the internally validated penalty on 20 tasks outside Diversity with 5 seeds, and compare the seed spread with the gap.
- **Earlier work:** [research/synthesis_2026-12-15.md:137](research/synthesis_2026-12-15.md#L137) — The old trial gave one mean over 99 tasks from one seed and no breakdown. The idea repeats it with several seeds, penalties chosen from the acquired rows, and a class prior correction, so that the cause of the loss can be named.
- **Facts checked (confirmed in the files):** In proto/results/xp/238 Diversity3 alone is 4.727 against 2.061, and the five Diversity tasks sum to 3.16 of the total margin gap of about 3.31 bits, which leaves about +0.002 per task on the other 94. The penalty does come from the full validation set (proto/xp_sim.py:28-35), and two-class tasks got about 39 labels.

<a id="experiment-69"></a>
#### 69. Does textbook class prior correction work on the champion's stored probabilities?

1 expert · value 4 · chance 70 % · hours

- **Why:** If the output is a true posterior and only class frequencies change, multiplying by the ratio of new to old class priors is exactly right. I expect this to recover at least 80 percent of the attainable gain for the champion, and less for tasks with many classes or overconfident fits.
- **Design:** No refitting. Reweight test rows to known shifted class frequencies: ratios of 3 and 10 in both directions for two classes, and two strengths of random priors for more classes, 20 draws each. Compare no correction, correction with the known prior, the prior estimated from unlabelled rows with pseudo-counts, and a fitted bias per class scored on the other half of the rows as a near upper bound. Run logistic regression, 619 + e5, the champion and the fused family alone. Drop cells with under 50 effective rows, and form the ratio from summed gains, not per cell.
- **Success and stop:** The theory holds if the known-prior correction reaches at least 80 % of the summed gain of the fitted bias for the champion, and the estimated prior at least 60 %. It fails if the known-prior correction gets under half, or is worse than no correction in more than 20 % of cells.
- **First test:** Two-class tasks of the non-legal and fresh pools at a tenfold shift, comparing no correction, known-prior correction and fitted bias.
- **Earlier work:** [research/idea_notes.md:346](research/idea_notes.md#L346) — Idea 117 estimated the test class frequencies on ordinary splits, where there was almost no shift, with an older model. This idea imposes a known shift and tests the correction on today's champion.
- **Facts checked (confirmed in the files):** proto/champion.py:151-157 stores test probabilities and labels for every family, and analyses.md:337-339 reweighted test rows without any correction, as stated. The first plain expectation-maximisation run gave 1.53 bits by driving class shares to zero (research/idea_notes.md:63-67), which the proposal does not mention.
- **Needs:** The stored probability files are not in git and are absent from this copy; Handover.md says they are on the main machine. Use the version of the estimate that keeps the training prior as pseudo-counts.

<a id="experiment-70"></a>
#### 70. Enrich the rare critical class when labelling, then correct its prevalence

1 expert · value 4 · chance 55 % · days

- **Why:** With 500 labels and a critical class at 2 % prevalence, a random sample holds about 10 critical cases. Taking more critical cases on purpose and dividing out the known sampling rate should lower bits on critical rows without spoiling overall bits. The mean over rows hides this failure today.
- **Design:** Take 15 large public sources, name one minority class in each before scoring, and thin it to 2 % in a test set of 5000 rows. With 500 labels compare a random sample, 10 % critical (primary), 25 % critical, and 25 % without correction. The correction multiplies class probabilities by true over sampled prevalence and renormalises, in the validation folds and on test. Fit logistic regression, 619 + e5 and j_me5l_m3_tap with three draws each. Report bits on critical rows, on the rest and overall, plus sensitivity at 5 % alarms.
- **Success and stop:** Success for the 10 % arm: at least 0.15 bits lower on critical rows than random sampling, overall bits at most 0.002 worse, and better in at least 12 of 15 sources. Kill if the corrected arms lose more than 0.005 bits overall.
- **First test:** Four large sources, logistic regression on BGE, random against 25 % critical with and without correction, five draws; stop if critical-row bits do not improve with overall bits held.
- **Earlier work:** [research/analyses.md:236](research/analyses.md#L236) — This analysis shows that readings help most on rare classes, but it controls neither prevalence nor sampling. No trial that enriched a rare class and then corrected for it was found; the active learning trial 238 had no such correction.
- **Facts checked (partly right):** Trial 238 indeed applied no correction for the changed sampling (proto/xp_sim.py:213-216). Enough large sources exist (proto/results/fresh_pool.json lists several with over 10,000 rows). That the mean over rows hides failure on a 2 % class is plausible but was not measured.
- **Needs:** About 15 sources need up to 5500 rows each encoded with three encoders, and duplicates against earlier pools removed. Rows already scored should not be reused in the test sets. Bringing in known critical cases assumes that they are already on record.

<a id="experiment-71"></a>
#### 71. Score re-encoded queries against the cached fit, with planted encoder faults

3 experts · value 3 · chance 75 % · a day

- **Why:** Re-encoding cached texts in a clean installation gives near-zero transport cost and an unchanged champion score, even one text at a time. The identity plan alone is too weak a test: a mere rotation between two different encoders already finds the right document 99 % of the time, so the size of the cost has to do the detecting.
- **Design:** Fit j_me5l_m3_tap once from the cache on 12 tasks (short, long, legal templates, many classes, non-Latin) and score re-encoded test rows. Honest versions: one text at a time, full precision, CPU. Faults: int8, wrong pooling, missing 'query: ' prefix, shorter truncation, layer 15 or 17. For each, report the change in bits, the row-wise cosine distance and the shift in nearest-neighbour distance, and set one alarm threshold. Repeat int8 with both sides re-encoded, to separate mismatch from lost quality. Keep the result as the acceptance test of the package.
- **Success and stop:** Success: every honest version changes the mean by under 0.0005 bits, and one threshold separates all honest versions from all faults that cost at least 0.002 bits. Killed as an assumption if an honest version costs 0.002 bits or more.
- **First test:** Add noise at cosine 0.9999, 0.999 and 0.99 to the cached query embeddings of four tasks and rescore the fixed fit, then compare with the real cosine of one-at-a-time encoding on one task.
- **Earlier work:** [research/synthesis_2026-12-15.md:121](research/synthesis_2026-12-15.md#L121) — Half precision and int8 were tested for MiniLM with the stored and query rows from the same build. Queries from a different build than the stored rows, and the large encoders, were never tested.
- **Facts checked (confirmed in the files):** The large encoders are cached in half precision, with training and test rows sorted together into padded batches (proto/big_enc_bench.py:31, 47 and 87). The only row check asks that a row beat its neighbour in 90 percent of cases (proto/family_dump.py:286 to 290).
- **Needs:** champion.py saves probabilities but no fitted model, so the fit must be kept in memory while several versions of the test rows are scored. Plain cosine between matching rows suffices; optimal transport adds little.

<a id="experiment-72"></a>
#### 72. How often does a claimed saving in labels appear by chance?

1 expert · value 3 · chance 65 % · days

- **Why:** With one seed per task, as in the project's active-learning trial, two arms that both pick rows at random will often differ by what looks like a 20 % saving in labels. Several seeds per task are needed before any extra source of information can be priced in labels.
- **Design:** Refit logistic regression on BGE and j_me5l_m3_tap alone on nested random subsets of 64, 128, 256, 512 and all rows, 5 seeds, on 24 tasks from different families. Derive bits per doubling of labels and seed variance for each task. Then simulate 10,000 comparisons for 1, 3, 5 and 10 seeds and 10, 30 and 100 tasks at true savings of 0, 10, 20 and 40 %, reading the saving as the sideways shift between curves. Publish the false-claim rate and the power, and fix the protocol for later label-saving trials from them.
- **Success and stop:** Success: some affordable protocol has at most 5 % false claims of a 20 % saving and at least 80 % power to find a true one. If none exists with 10 seeds and 100 tasks, stop quoting labels saved and report bits at fixed size only.
- **First test:** Fit logistic regression on BGE for 10 independent random draws at 100, 200 and 400 rows on 24 tasks and count false 20 % savings between pairs of draws.
- **Earlier work:** [research/synthesis_2026-12-15.md:139](research/synthesis_2026-12-15.md#L139) — The earlier learning curves compared readings with logistic regression at a few sizes with one subset each. They did not turn bits into labels or ask how often a saving appears by chance.
- **Facts checked (partly right):** Trial 238 did use one seed and one budget (proto/xp_sim.py:189-193). But variance from resampled training rows was measured once, over eight 80 % subsamples (research/analyses.md:423-452), so 'none measured seed variance' is too strong. The old files hold only one random arm, so they cannot give the chance difference between two random arms.
- **Needs:** The planned first test cannot work from stored files alone; two or more random draws must be fitted. The subsample function cuts only one encoder's stored rows, while champion.py checks that labels match across encoders (lines 56-57), so the subset must be applied to all.

<a id="experiment-73"></a>
#### 73. Do redundant encoders protect against altered test text?

1 expert · value 3 · chance 45 % · days

- **Why:** Parts that cost under 0.002 bits to remove on clean text act as insurance when writing practice changes: with clean training rows and altered test rows, removing BGE-base, TF-IDF or the character readings costs clearly more than on clean test rows.
- **Design:** On 30 development tasks, stratified by family, length and number of classes, fit the full j_me5l_m3_tap and versions without BGE, TF-IDF, character readings or BGE-M3 on clean rows once, then freeze them. Score clean test rows and versions with typing errors, lower case without punctuation, an added template header, abbreviations, and only the first 64 words; the rules are fixed before scoring. The measure is removal cost on altered text minus removal cost on clean text, with intervals clustered by family. Add a deduplicated tweet task split by date.
- **Success and stop:** A part is protective if the extra cost of removing it is at least 0.010 bits in two or more conditions with the interval above zero. It can be deleted if the extra cost is below 0.003 in all conditions and the clean cost is under 0.002.
- **First test:** Full model against no BGE on 10 tasks, with typing errors and with the template header; strengthen the changes once if the full model loses under 0.02 bits.
- **Earlier work:** [research/synthesis_2026-12-15.md:133](research/synthesis_2026-12-15.md#L133) — The stream experiment tested ageing of the memory with one small encoder; it says nothing on which encoder protects under altered text. The planned stress suite 620 to 623 has no recorded result.
- **Facts checked (partly right):** No recorded removal test of single parts of j_me5l_m3_tap was found; proto/fusion_tap_family.py:22 lists only versions with and without the tap or BGE-M3. The dated stream has 31,743 rows because proto/xp_other.py:110-113 pools all splits of the tweet dataset, which probably repeats rows (not checked), so it is unsafe as the natural check.
- **Needs:** Run the removal test on clean text first, since the pass mark depends on it. champion.py returns only probabilities, so keep the fitted model to score several altered test sets. Remove duplicate tweets before splitting by date.

<a id="experiment-74"></a>
#### 74. Do novel rows and disputed rows need different actions?

1 expert · value 3 · chance 35 % · days

- **Why:** At equal top confidence, rows with no close precedent improve much more when labelled data double than rows whose close precedents disagree. If so, a reader needs two different signals: 'collect more examples' and 'ask an expert'. If not, one confidence number is enough.
- **Design:** On the development tasks fit the model on three random stratified halves and on all training rows, scoring the same test rows. From the half-data memory compute novelty (nearest distance as a percentile of leave-one-out training distances) and disagreement (entropy of the reading at the peak temperature). Match novel and disputed rows on predicted class and top probability within each task, and compare the fall in bits from half to full data. Control: novelty shuffled within the bins. Report the number of matched pairs, with and without Diversity, and check whether the gain comes from rows whose nearest precedent actually got closer.
- **Success and stop:** Success: novel rows gain at least 0.05 bits more than matched disputed rows, with the interval clustered by family above zero, on at least two of three halves. Kill if the difference is under 0.02 bits or the shuffled control gives the same; then show one confidence number.
- **First test:** Use the BGE joint family only on 20 development tasks and one random half; stop if matched novel and disputed rows differ by under 0.01 bits.
- **Earlier work:** [research/synthesis_2026-12-15.md:134](research/synthesis_2026-12-15.md#L134) — Idea 217 measured only the average gain from doubling the data, with an older BGE model. Which rows gain, and whether novel and disputed rows differ, was not tested.
- **Facts checked (confirmed in the files):** The two-signal proposal stands untested in FurtherImprovementThoughts.md:260, and the 217 averages are quoted correctly. The failure of gates on such signals as model inputs is also recorded (all nine lost, FurtherImprovementThoughts.md:23).

<a id="experiment-75"></a>
#### 75. Reviewers who accept wrong suggestions: self-confirming label errors in training

1 expert · value 3 · chance 35 % · days

- **Why:** When reviewers accept the model's wrong suggestions and those labels enter memory, the model grows surer of its own mistakes. This should hurt more than random label noise at the same rate and be harder to spot by leave-one-out surprise; a small blind random audit should reveal it.
- **Design:** Start from 200 labelled rows and add five rounds of 120 arriving rows, with the least certain 30 % sent to a simulated reviewer who accepts wrong suggestions with probability 0, 0.2, 0.4 or 0.6. Controls: the same number of wrong labels placed at random among reviewed rows, and random referral. The remedy is a small blind random audit with inverse-probability weights. Use logistic regression and one joint reading family on cached embeddings, then repeat the decisive contrast with j_me5l_m3_tap.
- **Success and stop:** Danger confirmed if, at acceptance 0.4, the loop is at least 0.01 bits worse than equal random noise or makes 25 % more confident errors, with intervals by task excluding zero. The audit passes if it estimates the unreviewed error rate within 2 percentage points; close the line if matched random noise costs as much.
- **First test:** Eight two-class tasks with logistic regression and one neighbour family: acceptance 0, acceptance 0.4 and matched random noise, three seeds each.
- **Earlier work:** [research/idea_notes.md:393](research/idea_notes.md#L393) — Idea 233, which the proposer missed, fed the model's own confident labels back into memory and was neutral (about 0.000). It used confident unreviewed rows and one round, not uncertain rows passed by a reviewer over several rounds. The planned noise tests (item 620) have no result.
- **Facts checked (confirmed in the files):** The noise tests appear only as plans (FurtherImprovementThoughts.md:219, research/experiment_roadmap.md:56). Idea 217 added only correct labels (proto/xp_sim.py:139-156).
- **Needs:** The design yields few wrong labels: about 180 reviewed rows and perhaps 25 errors at acceptance 0.4. Several seeds and tasks with real error rates are needed to see 0.01 bits.

<a id="experiment-76"></a>
#### 76. Active learning with a budget in minutes and a fallible annotator

3 experts · value 2 · chance 20 % · days

- **Why:** The ranking of query rules against random sampling depends on the assumed annotator. On tasks where margin sampling wins with free, perfect labels (CUADAuditRights: 0.145 against 0.405 bits), much of that win disappears once near-ties take longer and are answered wrongly more often.
- **Design:** Extend active() in proto/xp_sim.py on cached BGE with arms random, margin, margin per second, half margin and half random, and cost-aware random sampling with capped inverse-probability weights. Charge a fixed time plus words divided by reading speed, compare at equal minutes over five budgets and ten seeds, and add ambiguity-driven errors as a second factor at only two levels. Choose tasks by spread of text length before scoring. Control: equal cost and no errors, which must reproduce the trial 238 setting. Report bits on the longest quarter of texts and every mean with and without Diversity.
- **Success and stop:** Success: a cost-aware arm beats uniform random by at least 0.01 bits at equal minutes, on at least two thirds of the tasks, and is at most 0.02 bits worse on the longest quarter of texts. Kill if the mean gain is below 0.002 bits or comes only from avoiding long texts.
- **First test:** Print the median word count of the rows chosen by margin and by random on four long-text tasks with three seeds, and compare bits at 60 simulated minutes using logistic regression only.
- **Earlier work:** [research/synthesis_2026-12-15.md:137](research/synthesis_2026-12-15.md#L137) — Random selection won at equal label counts, with one seed, one budget, perfect labels and BGE only. The idea differs by charging minutes, letting the annotator err, and correcting for the selection; no earlier work on annotation time was found.
- **Facts checked (partly right):** The quoted task (CUADAuditRights 0.405 against 0.145) and the single seed and budget are right (proto/xp_sim.py:186-218). The two starting labels per class are not free: line 193 takes them out of the budget, although finding them by class is. Whether uncertainty sampling picks longer texts was never measured.
- **Needs:** The time and error curves are pure assumptions until real annotation data exist. Fitted weights per row need changes in proto/sslr.py, and the winners per task must first be shown to be stable over seeds.

<a id="experiment-77"></a>
#### 77. Do human time and error rise with model uncertainty on CIFAR-10H?

1 expert · value 2 · chance 55 % · a day

- **Why:** In real annotation logs, both response time and error rise with the uncertainty of a frozen-encoder classifier, and position in the session adds a smaller effect. If so, the constant-error annotator can be rejected with data rather than by argument.
- **Design:** Embed the CIFAR-10 test images with the pipeline in proto/prep_domains.py, train logistic regression plus readings on about 750 training images, and compute the entropy of each judged image. Predict log response time and error from entropy and trial position with offsets per annotator, against constant, entropy-only and position-only baselines. Hold out whole annotators and drop attention checks. Give the resulting curves to the simulated annotators, marked as coming from ten image classes.
- **Success and stop:** Success: on held-out annotators the model beats the constant by at least 0.01 bits per judgement for error and explains at least 5 % of within-annotator variance in log time. Kill if entropy helps neither.
- **First test:** Read the file header and 200 annotators, then compare mean time and error over 10 entropy bins and 5 position bins against their standard errors.
- **Earlier work:** [research/idea_notes.md:167](research/idea_notes.md#L167) — No earlier work on human response time or error was found. Idea 255 stopped for lack of annotator data, and CIFAR-10 was used only as an image task with single labels.
- **Facts checked (partly right):** CIFAR-10 is embedded with DINOv2-small from the training split only (proto/prep_domains.py:91-116), so the 10,000 test images must be embedded afresh. The columns of the CIFAR-10H raw file cannot be checked from the project's files.
- **Needs:** Needs one small download and a short embedding run. A simple mixed regression would do; the sparse Gaussian process adds work without need.

<a id="experiment-78"></a>
#### 78. Annotator-time break-even between margin and random label selection

1 expert · value 2 · chance 40 % · a day

- **Why:** Where margin selection does win per label, the win disappears once ambiguous rows take about 1.5 to 2 times as long as easy ones and carry more label errors. If so, random sampling is the right default for almost any plausible annotator.
- **Design:** Rerun random, margin and half-and-half selection with several seeds, storing row order and test bits after each round. Price the rows afterwards by reading length, ambiguity and session position, with ambiguity taken from a model fitted on all pool labels. Refit only for the arms with label errors. Report the surface of time ratio and error slope on which margin and random tie.
- **Success and stop:** Success: one rule ranks first in at least 80 % of the preset sweep cells, with a tie surface stable over seeds. Drop the cost objection if plausible settings leave the ranking unchanged; discard the map if small parameter changes keep flipping the winner.
- **First test:** Time only, without label errors: compute the tie ratio on tasks where margin wins on a second seed, and stop if it is above 4 on all of them.
- **Earlier work:** [research/synthesis_2026-12-15.md:137](research/synthesis_2026-12-15.md#L137) — The earlier trial compared selection rules at equal numbers of labels, all correct and equally costly. Nobody has priced the labels by time or by error rate.
- **Facts checked (partly right):** The quoted task numbers are right (proto/results/xp/238: YahooAnswers 2.1207 against 1.9985, WikipediaChemistryTopics 0.2890 against 0.2185). But only final scores are stored, not the selected rows (proto/xp_sim.py:216-218), and I found no repaired active learning loop.
- **Needs:** The selection must be rerun with saved sequences and learning curves at several budgets, since one end score cannot give bits per minute. Choosing the 8 tasks where margin won once is biased; use all tasks or choose them on another split.

<a id="experiment-79"></a>
#### 79. Detect and repair a planted change of label definition during annotation

1 expert · value 2 · chance 35 % · a day

- **Why:** When the annotation manual moves one sub-topic from class A to class B halfway through the training rows, shuffled five-fold evidence will look nearly healthy, because both generations are in every fold, while test bits under the new manual get much worse. A check that compares the two generations should find the moved sub-topic.
- **Design:** On the MASSIVE scenario tasks, move one intent to another scenario in the older half of the training rows, with 10 moves of 1 to 10 % of rows, and let the test set follow the new manual. Arms: all rows, newer half only, manual version as a feature, a cross-generation detector that drops flagged old rows, and an oracle. Controls are equal numbers of random flips and unchanged corpora. Fit j_me5l_m3_tap on cached embeddings and report out-of-fold and test bits side by side.
- **Success and stop:** Success: the moved class is in the detector's top 3 in at least 70 % of cases with 3 % or more rows moved, false alarms stay under 10 % on unchanged corpora, and the repair recovers at least half of the gap to the oracle. Kill if it does no better on moves than on random flips, or if dropping the older half does as well.
- **First test:** On MLMassiveScenario_en with 5 moved intents and plain logistic regression, compare all rows, newer half and oracle; stop if the unaware model loses under 0.02 test bits to the oracle.
- **Earlier work:** [research/synthesis_2026-12-15.md:133](research/synthesis_2026-12-15.md#L133) — That stream followed natural drift in dated tweet topics and tuned only the memory window. No trial planted a change of label definition or tried to detect one.
- **Facts checked (partly right):** MASSIVE intent and scenario tasks share the same sampled rows (proto/prep_multiling.py:100-113), but the English sample has 59 intents, not 57, and 18 scenarios. The blindness claim looks wrong by arithmetic: with half the moved rows under each manual, both out-of-fold and test loss rise by about one bit per moved row, so a threefold gap is unlikely.
- **Needs:** Drop the threefold blindness criterion and keep the detector and repair arms. MTOP domain labels are not in the multilingual cache and must be joined to the intent rows; MASSIVE alone suffices for a start.

<a id="experiment-80"></a>
#### 80. Replay stored trials to learn a cheap, safe order of testing

1 expert · value 2 · chance 35 % · hours

- **Why:** Most rejected ideas could have been rejected on a small, well-chosen set of tasks. A stopping rule found by dynamic programming would reproduce nearly all accept or reject decisions with less than half of the task fits.
- **Design:** Use all ideas with 100 BGE or 100 MiniLM tasks, keep related ideas together, and split them into a design half and a check half. Choose a family-spread task order and a stopping rule on the design half, with a fixed cost for losing a winner. Compare on the check half with full runs, the present screen and the same rule in random order. Keep the recent multi-encoder trials as a separate transfer check.
- **Success and stop:** Success on the check half: at least 50 % of fitting time saved, no idea with a gain of 0.005 bits or more lost, and at most 10 % of those between 0.002 and 0.005 lost. Kill if savings are below 25 % or random order does as well.
- **First test:** Correlate the mean of the 20 best family-spread tasks with the mean of the other 80 on ideas not used to pick them, and stop below a rank correlation of 0.6.
- **Earlier work:** [research/screening.md:65](research/screening.md#L65) — A fixed rule on MiniLM results was chosen and checked on the same 15 ideas. It had no task order, no stopping within a pool and no unseen ideas, all of which this proposal adds.
- **Facts checked (confirmed in the files):** Per-task files with bits and seconds exist for well over 100 idea numbers on BGE and about 100 on MiniLM (proto/results/ideas/). The warning in research/screening.md:93-94 supports the topic: an early lead after 52 tasks 'came from the order of the tasks'.
- **Needs:** BGE results exist mainly for ideas that passed the MiniLM screen, so the sample is selected. Per-task multi-encoder results are partly in files that are not in this copy.

<a id="experiment-81"></a>
#### 81. Two-class answers from annotators as split labels in loss and memory

1 expert · value 2 · chance 15 % · days

- **Why:** Forcing one class on a row that lies between two costs time and throws away what the annotator knew. Storing 'A or B' as a split label in both the loss and the neighbour readings should give better probabilities per minute than a forced choice, mainly on tasks with many overlapping classes.
- **Design:** On GoEmotions (commonest labels) and HateSpeechOffensive with its votes, compare one vote per row with a half-and-half label when two raters disagree. Put the split label in the loss, in the readings, or in both. Controls: a coin toss within the pair, a random second class, and one-vote labels with as many extra rows as the second votes cost. Score on a rater kept out of training, at 300 and 1000 rows, over 5 splits.
- **Success and stop:** Success: split labels beat forced labels by at least 0.010 bits at equal rows and by 0.002 against the extra-rows arm, in 4 of 5 splits on both datasets. Kill if the coin toss is within 0.002 bits of the split label or the extra rows win.
- **First test:** One dataset, 300 rows, logistic regression on BGE: forced label, pair, coin toss and extra rows, over 5 splits.
- **Earlier work:** [research/idea_notes.md:167](research/idea_notes.md#L167) — Soft labels from people were never run. The nearest trial, idea 107 (line 461), mixed the model's own probabilities into stored labels and was neutral (about -0.0005).
- **Facts checked (partly right):** sslr.readings does accept a label matrix (proto/sslr.py:72-99), and the loss does need changing (proto/sslr.py:175-182 takes class indices). HateSpeechOffensive is cached with one label only (proto/prep_fresh.py:26), so its vote counts must come from the original release.
- **Needs:** New downloads and embeddings are needed, plus soft targets in the solver. With few raters per text, keeping one rater out for scoring leaves few for simulating pairs, so rows with enough votes must be selected first.

<a id="experiment-82"></a>
#### 82. Soften the most harmful training labels after a language model check

1 expert · value 2 · chance 5 % · days

- **Why:** Blind cleaning of the memory lost, but a second opinion on the 3 % of training rows that most harm held-out training predictions, with labels softened rather than rows removed, could gain 0.003 to 0.01 bits on noisy tasks. It will probably fail, because influential rows are often genuine boundary cases.
- **Design:** Rank training rows by summed harm to held-out training rows within the 5 folds, and send the top 3 % to the 35B model with class names and 4 neighbours. Soften the label only on confident disagreement, then refit j_me5l_m3_tap. Controls with equal row counts: random rows judged by the model, harmful rows softened to the class prior, and rows ranked by leave-one-out surprise. Use 12 development tasks, 4 of them with 5 % planted errors as a separate detection test.
- **Success and stop:** Success: mean below -0.003 bits on unmodified labels, better on at least 9 of 12 tasks, and 0.002 better than softening to the prior, then confirmed on an unseen pool. Kill if the gain is smaller than 0.001 or the prior-softening control does as well.
- **First test:** On four tasks with 5 % planted wrong labels, check without the language model whether the harm ranking puts at least half of them in its top 10 % and beats leave-one-out surprise.
- **Earlier work:** [research/idea_notes.md:496](research/idea_notes.md#L496) — Dropping rows that disagree with their neighbours lost, and so did learned row weights (+0.0315, line 361). Both were run only on the small MiniLM encoder with the old method. Ranking rows by their harm to other rows, an outside judge, and softening instead of removal are new.
- **Facts checked (partly right):** The cited losses are correct, and the language model really is weaker than the reference (0.7272 against 0.5057, research/synthesis_2026-12-15.md:138). But estimated label noise is only about 1 % (research/analyses.md:29), so most of the 3 % most harmful rows would be genuine. I found no influence-tracing program in proto/.
- **Needs:** The influence ranking must be written. The converged solver takes integer labels only (proto/precond_fit.py:98 calls sslr.bits), so softened labels need a new loss. Original labels must be kept when scoring the held-out folds, otherwise the evidence rewards the relabelling itself. The language model load is small, about 30 rows per task.

### Calibration and evidence weighting

<a id="experiment-83"></a>
#### 83. Blend stored language-model answers with the champion and measure shared error

2 experts · value 5 · chance 27 % · hours

- **Status:** First test run: passed. −0.0131 ± 0.0028 bits on 99 development tasks (quick check 1). Left to do: unseen tasks.
- **Why:** The encoders share much of their error, so a further encoder adds little, while a language model that reads the task description is a more independent instrument. It lost badly alone, but a small fixed weight on its log probabilities should lower the champion's bits, mainly on small legal tasks and tasks with clear label names.
- **Design:** Align the stored few-shot and zero-shot answers with the champion's stored test predictions on the first 150 test rows of each development task, checking labels. Combine as champion probability times language-model probability to the power w, with one w fitted on the other task families. Controls blended the same way: lexlr, LR on BGE, and the language model's answers shuffled among rows with the same predicted class. Report named and numeric label sets separately, and the correlation of excess bits between models.
- **Success and stop:** Success: at least 0.005 bits better without Diversity, sign test p < 0.05, and 0.003 better than blending lexlr the same way. Killed if the gain is under 0.002; a pass only earns a test on new, preferably recent, tasks.
- **First test:** Fit the single weight for run 336 on the stored arrays of the 100 development tasks and see whether it exceeds zero with a gain above 0.002 bits.
- **Earlier work:** [research/idea_notes.md:431](research/idea_notes.md#L431) — Runs 335 and 336 scored the language model only as a rival: 1.0608 and 0.7272 calibrated bits against 0.5057 for the old reference. The notes say the combination was not tested.
- **Facts checked (confirmed in the files):** proto/xp_llm.py:103-104 writes class probabilities for up to 150 test and 50 validation rows with the fitted temperature. In this copy only the summary .json files are present, without the .npz files; the scores and win counts are as quoted (synthesis_2026-12-15.md:138).
- **Needs:** It depends on the .npz answer files and the champion dumps still existing on the original machine; neither is in this copy. If the answers are lost, calls must be repeated on the slow shared machine.

<a id="experiment-84"></a>
#### 84. Do classes missing from a fold corrupt the evidence for penalties and families?

4 experts · value 4 · chance 30 % · a day

- **Why:** When a class has one training row, the fold holding that row trains with an empty class. The bias b is free in precond_fit.py, so the optimum lies at b_k = minus infinity, and the held-out row's log likelihood is then set by where the solver stops. A few such rows can shift family evidence by many nats and pick the wrong family on tasks with 57 to 92 classes. This would also explain why only those fits stop short of the gradient tolerance.
- **Design:** Start with a toy problem with one single-row class, fitted by both solvers at tolerances 1e-4, 1e-6 and 1e-8. Then save per-row out-of-fold scores for LR, jc, j_e5, lexlr and j_me5l_m3_tap on all tasks that have classes of one or two training rows, plus 10 controls. Compare the present evidence, evidence without absent-class rows, and one fixed smoothed charge equal for all families. Look at penalty weights as well as family weights, since the penalty choice may be the larger harm.
- **Success and stop:** Mechanism confirmed if absent-class rows move by more than 1 nat each between tolerances while other rows stay within 0.001 nat. Adopt the fixed charge if it gains 0.01 bits on tasks with 50 or more classes and changes controls by less than 0.002; killed if these rows never shift the gap between the two best families by more than 2 nats.
- **First test:** Fit the toy set at three tolerances; if the held-out log probability of the absent class does not keep falling as the tolerance tightens, stop.
- **Earlier work:** [research/idea_notes.md:1391](research/idea_notes.md#L1391) — The notes record the slow convergence and the losses on MTOPIntent and IFlyTek without a cause. No trial examined classes that are absent from a fold.
- **Facts checked (partly right):** The class intercept is unpenalised (proto/precond_fit.py:98-99), the solvers stop at different tolerances (1e-6 there, 1e-9 in proto/sslr.py:221), and the multilingual loader sets no minimum class size (proto/prep_multiling.py:143-145). But on MTOPIntent and IFlyTek the seven-family champion already picked the family that is best on test in both encoder arms (proto/results/champion_multilingual.json:268-442); wrong picks appear only inside 619, so bad evidence does not explain the champion's losses there.
- **Needs:** Per-row out-of-fold scores must be saved by refitting, because the dumps hold only sums over rows.

<a id="experiment-85"></a>
#### 85. Share of texts handled without review at a promised error rate

2 experts · value 4 · chance 45 % · hours

- **Why:** A review-team buyer pays for the share of texts nobody has to read. Mean accuracy differs by only 1.24 points on the fresh pool (82.31 % for 619 + e5, 83.55 % for the champion). I expect the champion to let clearly more texts pass at a promised error of 2 % or 5 %, because its gain is in ranking sure cases above unsure ones.
- **Design:** From stored test probabilities of LR, 619, 619 + e5, j_me5l_m3_tap and the champion on the fresh, non-legal and legal pools, use a random half of each test set as acceptance sample. Choose the lowest confidence threshold whose one-sided 95 % bound on error stays below 5 %, testing thresholds in order from the strictest, and measure share passed and true error on the other half over 200 fixed divisions. Vary the acceptance sample size (50, 100, 200, all). For two-class tasks add the share discardable while keeping 95 % of the rare class.
- **Success and stop:** Success: at 5 % promised error the champion passes at least 5 percentage points more texts than 619 + e5 on the 29 fresh tasks, is better on most tasks that can be decided, and breaks the promise in about 5 % of divisions or fewer. Below 2 points, 619 + e5 becomes the product default.
- **First test:** Run the 5 % level on the 29 fresh tasks from stored probabilities and see whether the difference exceeds 2 points.
- **Earlier work:** [research/analyses.md:248](research/analyses.md#L248) — On the old single-encoder model, conformal sets were slightly smaller than for LR (1.311 against 1.336) and 5-to-1 decision costs nearly equal (0.2216 against 0.2224). The share of texts passed at a promised error was never measured, nor was the present champion.
- **Facts checked (partly right):** The accuracies 82.31 % and 83.55 % are right (idea_notes.md:1329-1330) and the test probabilities are stored. But one proposal is wrong that per-row out-of-fold probabilities can be rebuilt for two classes: the dump keeps only the sum over held-out rows (proto/champion.py:145), so a queue announced from training rows needs refits.
- **Needs:** Set the threshold on half of the test rows, not on out-of-fold rows. Many tasks with a few hundred rows cannot prove a 2 % promise, so use 5 % as the primary level and report tasks where nothing can be passed by either model.

<a id="experiment-86"></a>
#### 86. Ceiling on what any reweighting of the seven stored families could gain

2 experts · value 4 · chance 20 % · hours

- **Status:** Run: there is little to gain (quick check 3). This experiment is finished.
- **Why:** One family holds more than 0.99 of the weight on most tasks, which looks like a fault. I expect that even choosing the best family with hindsight, measured without selection bias, gains little on tasks with few classes and something real only above about 20 classes.
- **Design:** For each task on all six pools, find the best convex mixture of the seven stored families on one half of the test rows and score it on the other half, over 200 random halvings. Also compute the same-row optimum with its duality gap as a hard upper bound for fixed mixtures. Compare with the champion and with j_me5l_m3_tap alone, by number of classes and without Diversity. Repeat with 80/20 divisions to see how noisy the choice is.
- **Success and stop:** If the cross-fitted mixture beats the champion by less than 0.003 bits on the mean of the pools, stop all work on weighting these families. If some class-count group gains 0.010 bits or more, design new weighting for that group only.
- **First test:** Run the mixture on the 29 fresh tasks; if even the same-row optimum is within 0.002 bits of the champion, close the direction.
- **Earlier work:** [research/idea_notes.md:849](research/idea_notes.md#L849) — For the older portfolio 624, the best single family chosen with sight of the test labels gained only 0.007 to 0.008 bits. The present seven families, the best mixture and a correction for optimism were not examined.
- **Facts checked (confirmed in the files):** Each dump stores P_ and ll_ per family (proto/champion.py:154) and weights are a softmax of summed evidence (proto/portfolios.py:97-98). From proto/results/champion_fresh.json I get a hindsight gain for the best single family of only about 0.0013 bits on the 29 fresh tasks, mostly from MedicalAbstracts (0.025) and ClimateDetection (0.014).
- **Needs:** Needs the .npz dumps on the original machine; the per-family scores in the .json files already answer the single-family part.

<a id="experiment-87"></a>
#### 87. Do neighbour readings give rare classes too much probability on test rows?

1 expert · value 4 · chance 35 % · hours

- **Why:** With a free bias, each converged single fit must predict exactly n_k rows of class k in total on its training rows. On test rows this balance can break, because test readings include all class members. I predict that classes with 1 to 3 training rows receive more total test mass than their training frequency, that LR and lexlr, which have no readings, show no such drift, and that the drift accounts for part of the champion's losses on many classes.
- **Design:** Use only stored test probabilities and training labels. For each task with 20 or more classes and each family, group classes by training count and compare summed test probability with the training frequency and the observed test counts, with logistic regression and lexlr on the same rows as controls. Split the log loss by class group for the champion against 619 on BGE-M3 on MTOPIntent German and IFlyTek, the two known losses. Add the legal and development pools, which have no minimum class size.
- **Success and stop:** Supported if families with readings give the group with 1 to 3 training rows at least 20 % more mass than its training frequency while logistic regression and lexlr stay within 10 %. Killed if the reading families are also within 10 %.
- **First test:** Count how many classes with 1 to 3 training rows exist per pool, then compare their predicted mass for j_me5l_m3_tap and logistic regression on the multilingual pool.
- **Earlier work:** [research/analyses.md:236](research/analyses.md#L236) — The old single-encoder reference gained most on rare classes. Total predicted mass per class was never checked, nor were the present families or the many-class losses.
- **Facts checked (partly right):** The class bias is free in precond_fit.py (line 2) and in plain logistic regression (sslr.py:150-157), so the balance argument holds for converged fits. But the fresh pool drops classes under 10 rows (prep_nonlegal.py:91, whose filters prep_fresh.py shares), so classes with 1 to 3 training rows sit almost only in the multilingual pool. Some fits with 71 to 92 classes had not fully converged (idea_notes.md:1391). On IFlyTek the better model on BGE-M3 is `rc`, which itself has readings.
- **Needs:** The stored arrays exist only on the project machine, not in this copy.

<a id="experiment-88"></a>
#### 88. Do the evidence odds between families come true on test rows?

3 experts · value 3 · chance 70 % · hours

- **Status:** Run: the odds are far too confident, but the ceiling is low (quick check 3). This experiment is finished.
- **Why:** The weights use exp(total log-likelihood over N rows), so a true gap of 0.01 bits per row at N = 1000 already becomes about 7 nats, or 1000 to 1. I expect the realised test gap between two families to be a shrunken version of the evidence gap, and weights above 0.99 to pick the worse of the two leading families in clearly more than 1% of tasks.
- **Design:** For every pair of the seven families on all six pools, compute the claimed odds as portfolios.score does and the paired test difference with its standard error. Plot claimed against observed win rate, corrected for test noise, and regress the test gap on the evidence gap per row. Fit one exponent that makes the odds honest, leaving out whole task families, and check whether it depends on row count or class count. Resample whole tasks for all intervals.
- **Success and stop:** Overconfidence is established if, above claimed odds of 100 to 1, the noise-corrected failure rate exceeds 5 % with its interval above 1 %. If it is within 1 to 2 %, the near-certain weights are deserved and the topic is closed.
- **First test:** One table of claimed odds against observed wins for family pairs on development split 0 and the fresh pool.
- **Earlier work:** [research/idea_notes.md:1073](research/idea_notes.md#L1073) — Tempered and geometric pooling changed the weights and looked only at mean bits, gaining 0.0007 to 0.0011. Nobody checked whether odds of 100 to 1 between families come true on test rows.
- **Facts checked (confirmed in the files):** The weights are a softmax of log evidence summed over all rows (proto/portfolios.py:97-98), so 0.01 bits per row over 1000 rows gives about 7 nats. The champion is clearly worse than another family on some fresh tasks, such as MedicalAbstracts (1.1856 against 1.1604, proto/results/champion_fresh.json:329-339).
- **Needs:** Needs the .npz dumps on the original machine. Drop the simulation study to one small check, since the practical stake is small.

<a id="experiment-89"></a>
#### 89. Do evidence weights still work best with only 50 to 200 rows?

1 expert · value 3 · chance 20 % · days

- **Why:** At 700 rows evidence, stacking and tempering all tie, because one family is plainly best. With 50 to 200 rows the out-of-fold score is noisy, exponential weights still commit to one family, and stacking by expectation-maximisation with a prior, or even equal weights, should win by more than 0.005 bits. The project's advice on weighting may hold only at the size where it was measured.
- **Design:** Take nested stratified subsamples of 50, 100, 200, 400 and all rows, three draws each, on about 25 tasks with at most 10 classes, with the test half fixed. Fit the champion families once per subsample and save per-row out-of-fold log probabilities. Score five rules from the same rows: present evidence, stacking with a weak Dirichlet prior, bootstrapped evidence, equal weights, and j_me5l_m3_tap alone. The single family is the control that matters most.
- **Success and stop:** Success: at 100 rows stacking or bootstrapped evidence beats both the present evidence and the single family by at least 0.005 bits, sign test p < 0.05 over tasks. Killed if every rule is within 0.002 bits of the present one at 50 and 100 rows.
- **First test:** Twelve tasks at 100 rows, one draw, all five rules; stop if the best rule gains less than 0.002 bits over the present evidence.
- **Earlier work:** [research/idea_notes.md:715](research/idea_notes.md#L715) — Stacking plus bootstrapped evidence tied with plain evidence at full size on one encoder. Tempered and geometric pooling of the 619 + e5 families (lines 1064-1073) gained at most 0.0011 bits. Neither varied the training size, which is the new part.
- **Facts checked (confirmed in the files):** Runs at n = 100 and 300 compared only the old reference with logistic regression (research/synthesis_2026-12-15.md:139). The claim that evidence still commits at 50 rows is doubtful: log evidence differences shrink in proportion to the number of rows, so the weights soften by themselves.
- **Needs:** champion.py stores only out-of-fold log likelihoods summed over rows (line 145), so per-row values must be saved. It also needs a row-subsampling option and one fixed treatment of classes that a fold loses.

<a id="experiment-90"></a>
#### 90. Plain stacking and neighbour voting on the champion's encoders as a baseline

1 expert · value 3 · chance 12 % · a day

- **Why:** A textbook stack of one LR per encoder plus one tuned nearest-neighbour vote per encoder, combined on out-of-fold predictions, will come within 0.005 bits of the 64-column fused family. If so, the sixteen signed temperatures are not needed once several encoders are present.
- **Design:** Use the same inputs and folds as j_me5l_m3_tap. Fit one LR per block and one single-temperature neighbour vote per bank, saving out-of-fold log probabilities per row. Compare the equal-weight average with one temperature, non-negative shared stacking weights pulled towards equal, and the linear fused LR plus the average vote, against j_me5l_m3_tap and the linear fused LR alone. Choose one combiner on development split 0 and score it once on split 1, fresh, non-legal and legal pools.
- **Success and stop:** The fused design earns its complexity if it beats the chosen stack by at least 0.005 bits over the fresh, non-legal and legal pools with a source-clustered interval excluding zero. If the stack is within 0.002 bits, recommend the stack.
- **First test:** Score the linear fused LR plus the average neighbour vote with one mixing weight on the 24 non-legal tasks; stop if it trails by more than 0.02 bits.
- **Earlier work:** [research/idea_notes.md:530](research/idea_notes.md#L530) — With one encoder the LR and neighbour mixture trailed by 0.017 to 0.028 bits, while stacking on out-of-fold LR (idea 69) gained 0.0093 over the old reference. Neither was tried with the champion's encoders, which is the open question.
- **Facts checked (partly right):** The quoted trials are correct (idea_notes.md:355-358, 522-530). But the inputs are not all ready: per-row out-of-fold predictions are not stored (proto/champion.py:145), so every base model must be refitted on the folds.

<a id="experiment-91"></a>
#### 91. Is the champion miscalibrated, and can one shared map correct it?

4 experts · value 2 · chance 8 % · hours

- **Why:** Most apparent per-task miscalibration of the champion is binomial noise in thin bins. A hierarchical curve (task within family within all) will predict held-back rows better than separate bins, and will leave only a few families, probably Diversity and the tasks with very many classes, with a credible departure.
- **Design:** From stored predictions, first fit a partially pooled calibration curve (task within family within all) on half of each task's test rows and score the other half against no correction and separate curves, resolving the range above 0.9 in surprise units. Then train one small map with about eight inputs, including disagreement among the seven families, on the development tasks by leaving out task families. Freeze it and apply it once to the other four pools. Compare with one global temperature and with disagreement values shuffled within tasks.
- **Success and stop:** The shared map succeeds if it gains at least 0.003 bits on the mean of the four other pools, is better on three of them, and beats the shuffled control by 0.002. If the leave-one-family-out gain is under 0.002, close the calibration direction.
- **First test:** Fit one global temperature and the full map on development split 0 leaving out task families; stop if neither gains 0.002 bits.
- **Earlier work:** [research/idea_notes.md:503](research/idea_notes.md#L503) — One temperature per task chosen on validation lost 0.0232 bits on MiniLM, and a per-task temperature chosen with sight of the test labels would gain only 0.010 on portfolio 624. New here are parameters shared across tasks, correction per row, and intervals for the present champion.
- **Facts checked (confirmed in the files):** The reliability table has no counts or intervals, ends in one 0.9 bin and concerns the old reference (research/analyses.md:281-314). Stored per-family test probabilities do exist by design (proto/champion.py:154), so disagreement among families can be computed.
- **Needs:** Needs the .npz dumps on the original machine. A deployable claim would also need a new unseen pool.

<a id="experiment-92"></a>
#### 92. How fragile is the winning family: fold seed, single labels, few rows

2 experts · value 2 · chance 35 % · a day

- **Why:** The folds are cut after sorting rows by label (_stratified_folds in proto/ideas_wave2.py), always with seed 13. Relabelling one row therefore shifts the fold of every row sorted between its old and new place. I expect much of the apparent effect of one label on penalty and family weights to be this reshuffling, and the near winner-take-all family weights to change with the fold seed on some tasks.
- **Design:** Make the fold seed an argument of champion.py and store per-row out-of-fold scores with fold numbers. Refit jc, j_e5, LR and j_me5l_m3_tap with ten seeds on 12 tasks fixed beforehand across class counts. Report how often the winning family changes, the spread of test bits, and the smallest number of rows whose removal changes the winner. Run the relabelling part only on four small tasks, with folds recomputed, folds frozen, and weights frozen.
- **Success and stop:** Folds matter if the top family changes with the seed on at least 3 of 12 tasks or the median spread of test bits across seeds exceeds 0.002. Dismissed if that spread is below 0.001.
- **First test:** Run ten seeds on two small two-class tasks on one processor core and look at the spread of test bits.
- **Earlier work:** [research/idea_notes.md:231](research/idea_notes.md#L231) — Idea 141 gained 0.0055 bits by steadier cross-validated selection on the old model. The fold seed was never varied under the present evidence weights: idea 317 (repeat fits with other validation splits) has no result, and idea 6152 resampled the weights with one fold seed only and tied.
- **Facts checked (confirmed in the files):** Folds are cut after sorting rows by label with seed 13 (proto/ideas_wave2.py:31-34, proto/champion.py:140), so relabelling one row shifts the fold of the rows sorted between its old and new place. The dumps keep only sums over rows (champion.py:145), so all of this needs refits.

<a id="experiment-93"></a>
#### 93. Replace the seven families by block-scale settings of one fused model

1 expert · value 2 · chance 20 % · days

- **Why:** LR, lexlr, jc and j_e5 are the fused model with some input blocks scaled to zero, and for the first two the readings switched off as well. One model averaged over a short list of block scales should keep the protection these families give, use interior settings no family offers, and remove the separate family-weighting step. The families rc and tot are real exceptions, since they change the distances.
- **Design:** Fit the fused model at about eight fixed settings: as now, TF-IDF at half and double scale, tap at 0 and 1, large encoders off, all encoders off without readings, and BGE only without readings. Weight all settings and penalties in one step by five-fold evidence. Compare with j_me5l_m3_tap alone, the champion, the champion without rc and tot, and equal weights over the settings. Choose on development split 0, check on split 1, then run once on a new pool.
- **Success and stop:** Success: at least 0.002 bits better than the single fused family on a new pool with p < 0.05, or within 0.001 bits of the seven-family champion as a simplification. Killed if split 1 is worse than the champion by more than 0.002 bits.
- **First test:** Rescore the stored champion predictions without rc and tot (no fits), then fit only the TF-IDF and tap scales on 20 development tasks.
- **Earlier work:** [research/idea_notes.md:846](research/idea_notes.md#L846) — Averaging five TF-IDF scales helped a little with a single encoder, but the registered variant (624) was not confirmed on split 1 (−0.0010 ± 0.0015). Scales of the encoders and the tap were never varied inside the fused model.
- **Facts checked (partly right):** LR, lexlr and jc are indeed special cases of the fused inputs. j_e5 is not: it uses e5-small (champion.py:126, family_dump.py:192-236), which the fused model does not contain (champion.py:61).
- **Needs:** Drop the claim about j_e5, or add e5-small as a block. Eight scale settings multiply the cost of the most expensive fit about eightfold.

<a id="experiment-94"></a>
#### 94. Does the spread over refits predict errors beyond the probability itself?

1 expert · value 2 · chance 20 % · hours

- **Why:** Once the point probability is known, the spread of that probability over refits on subsamples adds almost nothing about whether the prediction is right, except for rows near rare classes. If so, the per-row interval is ink to remove; if not, it belongs on the card and could also correct the forecast.
- **Design:** From the stored BGE dumps take, per test row, the averaged top probability and the standard deviation of its log-odds over eight fits. Fit logistic models of correctness with and without the spread, leaving out one task family at a time. Controls are the spread shuffled within task and confidence band, and the distance to the nearest stored row. Report the split-half reliability of the spread, and repeat with the fused family on 12 tasks whichever way the first step goes.
- **Success and stop:** The spread is worth showing if it improves the log score by at least 0.005 bits per row overall, or 0.02 bits in a fixed stratum, with a clustered 95 % interval excluding zero and a clear lead over the shuffled control. Otherwise drop per-row intervals.
- **First test:** BGE dumps only: log-odds alone against log-odds plus spread against log-odds plus shuffled spread.
- **Earlier work:** [research/analyses.md:425](research/analyses.md#L425) — The same eight fits gave a bias and variance split per task family (variance term 0.0002 to 0.066 bits for the reference). Nobody asked whether the spread predicts errors row by row once the probability is known.
- **Facts checked (confirmed in the files):** proto/ideas_a.py:111-129 stores boot_P_ref and boot_P_lr from eight 80 % subsamples without replacement, and the runs exist for BGE and MiniLM. They describe the old single-encoder reference at one chosen setting, not the champion.
- **Needs:** The answer for today's model needs the second step, with eight refits of the fused family on about 12 tasks.

<a id="experiment-95"></a>
#### 95. One log-linear family-combining rule learnt across all tasks

1 expert · value 2 · chance 12 % · a day

- **Why:** A single task has too few rows to learn how to combine families, but some 200 tasks together may be enough. One small rule, the same for every task, could use the disagreement that near-certain weights discard. I expect it to fail, but success would remove the evidence step altogether.
- **Design:** Learn log-linear weights for the seven champion families on development and legal tasks, each task weighted equally, with a penalty pulling towards weight 1 on j_me5l_m3_tap. Begin with seven constants and add the task descriptors only if the constants help. Choose the penalty by leaving out whole dataset families. Compare with the single family, evidence weights, and descriptors shuffled between tasks, then apply once to the non-legal and fresh pools.
- **Success and stop:** Success: more than 0.002 bits better than both the single family and evidence weights on the non-legal and fresh pools together, winning at least 60 % of tasks. Dead if the leave-one-family-out score does not beat the single family by 0.002 bits.
- **First test:** Seven constants learnt on development split 0 without Diversity and scored by leaving out one dataset family at a time.
- **Earlier work:** [research/idea_notes.md:1071](research/idea_notes.md#L1071) — Geometric pooling with one tempering constant for all tasks gained about 0.001 bits, below the bar. This idea learns separate constants per family and lets them depend on the task and the row, across tasks. It also includes the fused family, which that trial lacked.
- **Facts checked (confirmed in the files):** champion.py line 154 stores the test probabilities and out-of-fold sums for all seven families, so all inputs can be computed. Oracle headroom in choosing the best family per task was only 0.007 to 0.008 bits for an older mix (idea_notes.md:849).
- **Needs:** The non-legal and fresh pools are already scored, so a pass there is only a filter and a claim needs a new pool. About 200 tasks fall into few independent dataset families, so 35 parameters are many.

<a id="experiment-96"></a>
#### 96. Exact posterior sampling as a ceiling for averaging within the fused family

1 expert · value 2 · chance 12 % · days

- **Why:** The model averages over penalty settings but uses a single best fit within each. Averaging over all plausible parameters should help most on small tasks; I expect about 0.003 bits on small two-class tasks, but the real product is a reference value telling whether any faster approximation is worth writing.
- **Design:** On 8 to 12 small two-class development tasks, sample the posterior of j_me5l_m3_tap by Hamiltonian Monte Carlo in the solver's scaled principal axes, with identified biases and four dispersed chains. Keep the recorded penalty settings and weights. Compare the present best fit, posterior-averaged probabilities, and the best fit with one temperature chosen out of fold. Check the sampler first on a Gaussian likelihood with a known answer.
- **Success and stop:** Success: posterior averaging beats the best fit by at least 0.003 bits in the mean, wins three quarters of the tasks and beats the temperature control. If the converged gain is below 0.001 bits, close posterior averaging within a family.
- **First test:** Three small two-class tasks at the penalty setting with the largest weight; stop if chains disagree or none gains 0.002 bits.
- **Earlier work:** [research/idea_notes.md:548](research/idea_notes.md#L548) — A diagonal Laplace approximation for plain logistic regression lost badly (+0.13 bits), blamed on the diagonal approximation. Bagging gained 0.0027 bits on plain logistic regression. Exact sampling of the fused model was never done.
- **Facts checked (partly right):** The objective is a mean over rows with penalty ‖W‖²/(2Cn) (precond_fit.py:1-2), so multiplying by n is right. But the class biases are unpenalized: adding one constant to all of them changes nothing, so the posterior as described cannot be normalized. The proposer also missed ideas 338 and 3380.
- **Needs:** Fix the bias of one class or make the biases sum to zero before sampling, and give the remaining bias directions a weak prior. Keep to two-class tasks first, as the dimension is about the number of rows times the number of classes.

### Many classes and label structure

<a id="experiment-97"></a>
#### 97. Give every class the same missing vote in leave-one-out readings

17 experts · value 5 · chance 35 % · a day

- **Why:** The readings box, not the class count, loses on MTOPIntent. A training row of a class with n_k rows sees only n_k−1 of them, while a test row sees all n_k. For a class with one row the training reading of the right class is almost empty at every temperature, so the linear part learns a large false boost. This would explain why, on MTOPIntent English with BGE (76 classes), plain logistic regression scores 0.560 bits but rc, which also uses the BGE embedding without TF-IDF and adds readings, scores 0.722. It would also fit ClincIntent (129 classes), where the champion wins (0.355 against 0.514 for logistic regression).
- **Design:** Main arm: in training readings scale the kernel mass of every class other than the row's own by (n-1)/n and take the prior from counts reduced by one in every class; apply the same scaling to all classes at test, so training and test agree in the mean and nothing random is drawn. Second arm: scale only the own class by n/(n-1) and drop one-row classes from the loss. Controls: present readings, present readings on the fine penalty grid, and no readings. Implement in ideas.readings_d and sslr.readings, fit j_me5l_m3_tap through proto/champion.py on all tasks with 20 or more classes plus 10 two-class tasks, and report bits by class size.
- **Success and stop:** Success: at least 0.01 bits better on average over tasks with 20 or more classes, winning two thirds of them, within 0.002 on two-class tasks, and no gain on random labels; then confirm on a fresh split. Kill if the gain is under 0.003 or the fine grid alone closes the MTOPIntent gap.
- **First test:** Random-label test at 2, 10 and 40 classes, then MTOPIntent English and German and IFlyTek; stop if the 40-class excess does not fall and no task gains 0.02 bits.
- **Earlier work:** [research/idea_notes.md:1292](research/idea_notes.md#L1292) — The leave-one-out prior removed the row's own label from the backoff only: -0.0050 on non-legal tasks, about -0.001 on development splits. The missing kernel vote of the row's own class was never corrected.
- **Facts checked (confirmed in the files):** proto/ideas.py:154-165 zeroes only the row's own kernel weight, so its class is one vote short in training while all others are complete; test rows see every vote. With random labels at 40 classes the excess is still 5.429 against 5.322 (idea_notes.md:1273). That this causes the MTOPIntent loss is untested, and IFlyTek, with rare classes too, gains from readings.
- **Needs:** Multiplying only the own class by n/(n-1) uses the row's label, so the random-label test must come first. One-row classes need a stated rule in every arm.

<a id="experiment-98"></a>
#### 98. Add a twin of the fused model without any neighbour readings

3 experts · value 4 · chance 50 % · a day

- **Why:** On tasks with about 70 or more classes the readings themselves can do harm: rare classes have almost no neighbours, and the reading weights must sum to 1, so they cannot be switched off. The same fused features without readings should win there. On MTOPIntent English, plain regression on BGE alone scores 0.560 against 0.668 for the fused family (proto/results/champion_multilingual.json:400-415).
- **Design:** Fit one new family on exactly the linear features of j_me5l_m3_tap with no readings, on the 21-value penalty grid, with the same folds and storage as proto/champion.py. Compare by post-processing: the fused model alone, the fused model plus twin with equal prior, the seven families, and the seven plus twin, on all stored pools. On MTOPIntent, IFlyTek, ClincIntent, Banking77 and ContractProvision also run readings on or off crossed with coarse or fine penalty grid, to separate grid from readings. Report bits by training rows per class.
- **Success and stop:** Success: the two-member mix is within 0.001 bits of the seven-family champion in every pool mean and at least 0.02 better than the fused model alone over tasks with more than 50 classes. Kill if the twin wins on neither MTOPIntent task, or if readings on the fine grid close the gap.
- **First test:** Fit the twin on MTOPIntent English and German, IFlyTek, ClincIntent and ContractProvision; stop if it beats the fused model on fewer than two.
- **Earlier work:** [research/synthesis_2026-12-15.md:92](research/synthesis_2026-12-15.md#L92) — Removing the readings on BGE alone cost 0.0148 bits on average over the development tasks. The fused features without readings were only screened with a ridge on other rows, never as a family weighed by evidence next to the fused model.
- **Facts checked (partly right):** champion_multilingual.json:404-414 confirms 0.560 against 0.668 on MTOPIntent English, and sslr.py:51-53 confirms 21 against 8 penalty values. But readings help on other tasks with 70 or more classes: ClincIntent 0.355 against 0.514 (champion_fresh.json:101-109), Banking77 0.501 against 0.556, and IFlyTek on BGE-M3 2.415 against 2.706; these compare against single-encoder regression.
- **Needs:** The mark '0.03 bits better on average over tasks with 70 or more classes' is unlikely, since only the two MTOPIntent tasks show harm; judge the evidence-weighted pair instead.

<a id="experiment-99"></a>
#### 99. Do class names help by meaning, and how many rows are they worth?

2 experts · value 4 · chance 70 % · a day

- **Why:** The recorded gain from adding class names at 8 rows per class (idea 2600, -0.0452 bits on 34 tasks) is mostly semantic, so names assigned to the wrong classes should lose it. The value of a name should fall below 0.002 bits before about 32 rows per class. If shuffled names help equally, the old gain was only extra smoothing from K added pseudo-rows.
- **Design:** On the 34 development tasks with word-like names, at 4, 8, 16, 32 and all rows per class, compare: no names; true names as stored rows; names permuted between classes; the mean name vector for every class. Share 5 row draws across arms and choose settings from the reduced labels only. Repeat the 8-row and all-row points with multilingual-e5-large, BGE-M3 and TF-IDF added. Then run bare names against nothing on the tasks with 70 or more classes (about 7 to 14 rows per class), and try model-written scope notes only if bare names help there. Extend label_bank in proto/ideas_x.py and report means over task families, since many of the tasks are Wikipedia chemistry.
- **Success and stop:** The effect is semantic if true names beat permuted names by at least 0.01 bits at 8 rows per class (sign test p < 0.05, same sign in 4 of 5 draws); it is dead if the permuted or mean-name arm recovers 80 % of the gain. Names enter the full-label model only if they gain at least 0.002 bits there.
- **First test:** 8 rows per class on BGE, 34 tasks, no names against true and permuted names, one row draw and three permutations.
- **Earlier work:** [research/synthesis_2026-12-15.md:147](research/synthesis_2026-12-15.md#L147) — Idea 2600 (class names as stored rows, 8 rows per class, plain BGE) gained 0.0452 bits on 34 tasks. It had no wrong-name control, one draw and one encoder; the full-label versions 241 and 242 never completed, so the control, the exchange rate in rows and the strong baseline are new.
- **Facts checked (confirmed in the files):** proto/ideas_x.py:253-283 and 397-403 match the description, and the folders for 241 and 242 hold only failed.txt. The old runs cut only the stored rows and kept the full validation quarter for choosing settings (ideas_x.py:361), so '8 rows per class' used more labels than it says.
- **Needs:** prep_fresh.py:75 and prep_nonlegal.py:53 store labels as str(label), so many class names in the newer pools may be bare numbers and must be fetched from the datasets. Validation rows must be cut together with the stored rows, or settings fixed in advance.

<a id="experiment-100"></a>
#### 100. Is it many classes or many tiny classes that make readings hurt?

2 experts · value 4 · chance 45 % · a day

- **Why:** The 'many classes' weakness is really a long-tail weakness. On ClincIntent (129 classes, classes under 10 sampled rows removed) the readings help a lot: logistic regression 0.5139, j_me5l_m3_tap 0.3548. On MTOPIntent English (76 classes, no such filter) they hurt: 0.5602 against 0.6680. If this is right, imposing MTOP's class sizes on Clinc or Banking77 should shrink or reverse the gain with the number of classes held fixed.
- **Design:** From Banking77, CLINC and MASSIVE intent draw 1000-row training sets with even class sizes or with MTOPIntent's ranked sizes, at 20 and about 55 to 75 classes, five draws each. Keep the test set fixed and reweight it to the training frequencies. Also filter MTOPIntent English and German to classes with at least 10 rows. Models: fused features with and without readings on one common penalty grid, plus plain logistic regression and jc. Report readings minus no readings by training class size (1, 2-4, 5-9, 10 or more), and check whether the out-of-fold evidence notices the harm.
- **Success and stop:** Skew is the cause if MTOPIntent-like sizes worsen the readings' effect by at least 0.03 bits in all sources and filtering removes at least half of MTOPIntent's loss. Rejected if the shift is under 0.01 bits in two sources, or if the common grid explains the loss.
- **First test:** MTOPIntent English with BGE only, unfiltered and filtered to classes with at least 10 rows, with and without readings on the same penalty grid, tabulated by class size.
- **Earlier work:** [research/idea_notes.md:265](research/idea_notes.md#L265) — Idea 412 varied rows per class evenly on BGE-M3 alone, and analysis 249 found the largest gains on classes with under 10 rows. Skew at a fixed number of classes was never varied.
- **Facts checked (confirmed in the files):** champion_fresh.json:95-109 and champion_multilingual.json:400-414 give the stated scores; prep_nonlegal.py:20,91 drops classes under 10 rows while prep_multiling.py does not. IFlyTek, also unfiltered with 92 classes, gains from readings on BGE-M3 (2.415 against 2.706), which speaks against skew as the whole cause.
- **Needs:** Banking77 and CLINC need larger row pools embedded once with frozen encoders. sslr.splits drops test rows whose class is missing from the training part, so fix the class set and splits by hand.

<a id="experiment-101"></a>
#### 101. How many labelled rows is a new class's description worth?

1 expert · value 4 · chance 45 % · days

- **Why:** When a class appears with only its name and definition, embedding that text gives useful probability to it from the first day. I expect the description to be worth several labelled rows of the new class, and to be worth nothing once all labels are in.
- **Design:** On about 8 tasks with at least 10 classes and recoverable names, take 5 classes per task and keep 0, 1, 2, 4, 8 or all rows of that class while the others stay complete. Arms: no text; name as a stored row; one-sentence definition as a stored row; definition of a different class. At zero rows all arms give the class the same fixed prior share, set on other tasks. Screen with logistic regression plus readings, then run the winning arm and its control once in j_me5l_m3_tap. Score the new class's rows and the other rows separately.
- **Success and stop:** Success: at 0 to 2 rows the definition beats both no text and the wrong definition by at least 0.3 bits on the new class's rows, costs under 0.01 bits elsewhere, and equals at least 4 labelled rows. Killed if it does not beat the wrong definition.
- **First test:** List the tasks with real names, then try DBpedia, YahooAnswers and WikipediaChemFields with 5 classes each at 0 and 2 rows.
- **Earlier work:** [research/synthesis_2026-12-15.md:147](research/synthesis_2026-12-15.md#L147) — Idea 2600 gave names to all classes at 8 rows each and gained 0.0452 bits. Taking one class down to zero rows, using definitions and having a wrong-text control are new; FurtherImprovementThoughts.md:257 only sketches this workflow, and idea 215 only detected unknown classes.
- **Facts checked (confirmed in the files):** proto/prep_fresh.py:75 and prep_nonlegal.py:53 store str(label), so integer-coded sources lose their names as stated. Ideas 241 and 242 are coded in ideas_x.py:238-283 and listed as not started in search_status.md:22.
- **Needs:** Names must be recovered by hand from dataset cards. The split code drops classes without stored rows (sslr.py:384), so a declared empty class needs new handling and a fixed pseudo-row weight, and the number of fits should be cut.

<a id="experiment-102"></a>
#### 102. Let evidence choose how strongly the neighbour readings count

2 experts · value 3 · chance 25 % · a day

- **Why:** The reading weights must sum to 1, so a fused family can never return to a purely linear model. On MTOPIntent English (76 classes) LR on BGE scores 0.560 bits, while the same embedding with readings (rc) scores 0.722 and the fused family 0.668. A strength of the readings chosen by out-of-fold evidence should repair such tasks.
- **Design:** In fusion() of proto/champion.py multiply the readings by a strength of 0, 0.25, 0.5 or 1, with the sum-to-one rule kept inside, and average the four by five-fold evidence. Use one penalty grid for all strengths and add strength 0 on the fine grid as a check. Run on all tasks with 20 or more classes plus 20 tasks with few classes. Compare against the simpler pair of strengths 0 and 1, which is experiment [98](#experiment-98), and run it with the corrected readings of experiment [97](#experiment-97) if those pass.
- **Success and stop:** Success: at least 0.010 bits better than j_me5l_m3_tap over tasks with 20 or more classes, two thirds won, at most 0.002 worse elsewhere, and at least 0.003 better than strengths 0 and 1 alone. Kill if the gain is under 0.003 or comes from MTOPIntent alone.
- **First test:** Strengths 0, 0.5 and 1 on MTOPIntent English and German, IFlyTek and Banking77; stop if strength 1 wins on MTOPIntent English.
- **Earlier work:** [research/idea_notes.md:208](research/idea_notes.md#L208) — Idea 61 shrank the readings towards logistic regression (-0.0027, p = 0.66), idea 54 let the weight sum float, and idea 130 gave each class one gain. All used one encoder and one small validation quarter, not five-fold evidence with the fused model.
- **Facts checked (partly right):** precond_fit.py:61-64 confirms that the weights always sum to 1, and MTOPIntent scores are as stated. But the evidence is nearly winner-take-all, so averaging four strengths will mostly pick one, and readings help on ClincIntent and Banking77.
- **Needs:** Scaling the reading columns also changes the effective penalty on their weights; keep the penalty on the unscaled weights. The four numbers per class size need a change to precond_fit.py and should wait for experiment [97](#experiment-97).

<a id="experiment-103"></a>
#### 103. Do top-five label shortlists hide the rare classes from annotators?

1 expert · value 3 · chance 42 % · hours

- **Why:** With 70 or more classes nobody can keep the full list in mind, so tools show the model's top few. I expect the classes missing from that shortlist to be mostly the rare ones, so shortlisted labelling would starve exactly the classes that need examples.
- **Design:** From stored test probabilities on the six tasks with at least 50 classes, compute how often the true class is in the top 3, 5 and 10 for logistic regression, 619 + e5 and the champion, by thirds of class frequency. Compare fixed-length lists with variable-length lists of equal mean length. Only if misses matter, simulate labelling with BGE logistic regression plus readings from 3 rows per class: full list, forced choice among five, and five plus 'none of these'. Report bits per label; treat the assumed reading times as a sensitivity range, not a result.
- **Success and stop:** Success: the top-5 miss rate for the rarest third is at least twice that of the commonest third on 4 of 6 tasks, and forced choice costs at least 0.05 bits on the rarest third. Killed if the rarest third's miss rate is below 1 % on most tasks.
- **First test:** Top-5 miss rates by class frequency from the champion's stored probabilities on the six tasks, with no fitting.
- **Earlier work:** [research/analyses.md:248](research/analyses.md#L248) — The nearest record measures the average size of prediction sets over all tasks, for an old single-encoder model. Nobody measured how often the true class is in the top few by class frequency, nor simulated labelling from a shortlist.
- **Facts checked (partly right):** The class counts are right (champion_fresh.json, champion_prior.json, champion_multilingual.json), but MTOPIntent and IFlyTek are in the multilingual pool and largely not English. That rare classes fall off shortlists is untested; champion accuracy is 0.93 on Clinc, so few misses are expected there, against 0.57 on IFlyTek.
- **Needs:** Stage 1 needs the stored .npz predictions, which exist only on the original machine and are not in git.

<a id="experiment-104"></a>
#### 104. Split classes by coin flips to price the number of classes exactly

1 expert · value 3 · chance 30 % · a day

- **Why:** If each class is split at random into m equal parts, the Bayes loss rises by exactly log2(m) bits and nothing else about the task changes. Any further rise is the pure cost of having more labels and fewer rows per label. I expect that cost to grow faster for the fused readings family than for LR, which would explain the losses on 70 to 129 classes.
- **Design:** Take 10 development tasks with 2 to 10 classes and split each class at random into 1, 2, 4 and 8 parts, in training and test, with 3 to 5 draws each. Fit logistic regression, jc and j_me5l_m3_tap with the folds of champion.py. Report bits minus log2(m) minus the unsplit score, and divide that excess into error about the original class and error about the coin. Control: the unsplit task with training rows cut to the same number per label.
- **Success and stop:** The hypothesis holds if the fused family's excess exceeds that of logistic regression by at least 0.05 bits at 8 parts, with the same sign on 8 of 10 tasks. It is dead if the difference is below 0.01 bits.
- **First test:** Three tasks, 1 and 8 parts, three draws, logistic regression and jc on BGE only.
- **Earlier work:** [research/idea_notes.md:1264](research/idea_notes.md#L1264) — A synthetic test with pure noise labels and a known floor showed 0.11 bits of excess at 40 classes for the readings model with the present prior (line 1273). It tested the prior, on synthetic data; splitting real classes by coins and comparing model families is new, and the proposer did not cite it.
- **Facts checked (partly right):** The log2(m) argument is sound. But the 'losses on 70 to 129 classes' are not general: the champion loses on MTOPIntent and IFlyTek (idea_notes.md:1390), yet beats 619 + e5 on Clinc with 129 classes, 0.355 against 0.417 (champion_fresh.json:95-106).

<a id="experiment-105"></a>
#### 105. Merge classes before or after training: does the answer agree?

1 expert · value 3 · chance 30 % · a day

- **Why:** A user expects the probability of 'A or B' to be the sum of the two, whether the classes were merged before or after fitting. I expect a gap: training on fine labels and summing wins for merged groups of unrelated classes, while with many rare classes training directly on the merged labels wins. That would show how much of the many-class loss comes from splitting the evidence.
- **Design:** On the ten tasks with 20 or more classes, form 2, 5 and 10 groups of classes, three at random and one from out-of-fold confusions on training rows. Arm 1 trains on fine labels and sums probabilities; arm 2 trains on the group labels; both with logistic regression and with j_me5l_m3_tap. Relate the gap to training rows per fine class. Add the two-stage model (group, then class within group) against the flat fit only for the confusion groups, and treat any gain there as a hypothesis for a new pool.
- **Success and stop:** Success: rows per class predicts the sign of the gap on at least 8 of 10 tasks, or the two-stage model gains 0.01 bits on tasks with 50 or more classes. Killed if all gaps are below 0.005 bits.
- **First test:** Logistic regression and the fused family on Banking77, Clinc and Newsgroups20 with 5 random groups, arms 1 and 2 only.
- **Earlier work:** [research/analyses.md:232](research/analyses.md#L232) — That analysis summed the probabilities of one confused pair after fitting; the gain over logistic regression shrank from 0.0538 to 0.0469 bits. It never trained on merged labels, so the before-or-after comparison is new.
- **Facts checked (confirmed in the files):** All ten tasks have at least 20 classes (champion_fresh.json, champion_prior.json). Idea 248 is more than a list entry: it is coded as group-level readings (proto/ideas_s7.py:301), but was never run.

<a id="experiment-106"></a>
#### 106. Cut one class at a time to find when neighbour readings start helping

1 expert · value 3 · chance 25 % · days

- **Why:** The error on a rare class is set by its own row count, not by the size of the task. I expect readings to hurt a class with 1 or 2 rows compared with logistic regression and to help from about 8, while the bits of the untouched classes stay nearly constant.
- **Design:** On 8 tasks with 5 to 30 classes, pick two target classes by a fixed rule (largest and median) with at least 30 test rows. Keep nested subsets of 1, 2, 4, 8, 16 and all their training rows, in three orders, with all other classes complete. Fit logistic regression and readings with a small fixed linear part on the same joint features, and j_me5l_m3_tap at 1, 4 and all rows. Record bits and recall on the target rows and false alarms on the others.
- **Success and stop:** Success: a crossover row count, readings against logistic regression, whose 95 % interval over tasks spans at most a factor of 4. Killed as a design rule if it varies by more than a factor of 8.
- **First test:** Two tasks, one target class each, at 1, 4 and all rows in one order; stop if the models differ by under 0.1 bits on the target rows throughout.
- **Earlier work:** [research/analyses.md:236](research/analyses.md#L236) — That analysis found the readings help rare classes most, while runs with 8 rows for every class found no gain or a loss. Neither changed one class's row count with the others held fixed, which is what this idea does.
- **Facts checked (confirmed in the files):** The three figures are as stated: -0.1893 (analyses.md:236), +0.0008 at 8 per class (synthesis_2026-12-15.md:139) and +0.036 multilingual (idea_notes.md:265). The -0.189 rests on only 22 classes with few test rows.
- **Needs:** The full design is over 700 settings per model; use fewer orders and run the fused model only at a few points. A class with zero rows is dropped by the split code (sslr.py:384) and needs separate handling.

<a id="experiment-107"></a>
#### 107. Count and remove the old split's hidden filter on rare classes

1 expert · value 3 · chance 20 % · hours

- **Why:** The old rule 'keep only classes seen in the stored 75 %' still deletes labelled rows and test rows, although the champion trains on stored and validation rows together. On tasks with many classes this discards usable classes and makes the reported bits too optimistic.
- **Design:** First count, for every task in all pools, the training rows, test rows and classes lost by the 'seen in the stored 75 %' rule, separating classes absent from all training rows from classes seen only in the validation part. Publish that table. Then refit logistic regression and j_me5l_m3_tap with classes taken from all labelled rows on IFlyTek, MTOPIntent, Clinc and ContractProvision, in a new output directory. Score kept rows and newly admitted rows separately, with one declared escape probability for classes nobody could know.
- **Success and stop:** Success: at least 0.02 bits better end to end on the affected tasks and no more than 0.005 worse on the rows kept before. If fewer than 5 tasks lose 1 % of rows, document the filter, publish the counts and leave the frozen results alone.
- **First test:** The count alone from the cached labels of all pools, in minutes and without a fit.
- **Earlier work:** No earlier audit or change of this filter was found; the per-class analysis (research/analyses.md:234) covers only rows that survived it.
- **Facts checked (partly right):** The filter is real (sslr.py:384-385, ideas_x.py:40-43), but it removes little: Clinc keeps 919 of 921 training rows and ContractProvision 910 of 911 (fresh_pool.json against champion_fresh.json). By my reading of the accuracy fractions, about 1 % of test rows go in those two and about 1.5 to 4.5 % in MTOPIntent and IFlyTek, so fewer than five tasks probably reach the 1 % threshold.

<a id="experiment-108"></a>
#### 108. Shrink many-class logistic regression towards a pooled-covariance discriminant

1 expert · value 3 · chance 12 % · a day

- **Why:** Efron (1975) and Ng and Jordan (2002) show that a generative classifier needs fewer rows than logistic regression when its assumptions are nearly right. With 70 to 129 classes and about ten rows each, a linear discriminant with one shrunk covariance shared by all classes should be the better centre of shrinkage than zero weights.
- **Design:** On the tasks with at least 20 classes, compute discriminant weights from shrunk class means and one shrunk pooled within-class covariance, afresh in each of the five folds. Pass them to the regression as a fixed offset with strength 0, 0.5 or 1 chosen by fold evidence. Arms: present model; discriminant alone with a fitted temperature; regression with the discriminant offset; the same offset from class means only. Report by rows per class.
- **Success and stop:** Success: at least 0.010 bits better than the present fused family on tasks with 50 or more classes, better on three quarters of them, and no more than 0.001 worse elsewhere. Killed if strength 0 is chosen on most of them or the class-mean offset does equally well.
- **First test:** Discriminant alone against logistic regression on multilingual-e5-large for Banking77, MassiveIntent, MTOPIntent and IFlyTek at 5 and 10 rows per class.
- **Earlier work:** [research/idea_notes.md:343](research/idea_notes.md#L343) — Idea 231 added class-mean readings and lost (+0.0167 bits); a plain class-mean classifier (idea 329, proto/ideas_b.py:230) was also run as a baseline. Neither used a pooled covariance, nor shrank the regression weights towards class-based weights, nor looked at many classes.
- **Facts checked (partly right):** No discriminant classifier with shared covariance was found, and within-class whitening was used only as a distance (idea_notes.md:591-596, 777). The proposer missed the class-mean trials 231 and 329, which cover much of control arm (c).
- **Needs:** The cached tasks with 50 or more classes have only about 7 to 19 training rows per class, so the 20 and 40 row points need new rows from the original datasets. precond_fit.fit has no fixed offset, so one must be added.

<a id="experiment-109"></a>
#### 109. Do leftover classes such as 'other' explain the champion's losses?

1 expert · value 2 · chance 20 % · hours

- **Why:** A class meaning 'none of the above' has no meaning of its own, so stronger encoders and nearest precedents help it least. I expect the champion's gain over 619+e5 per test row to be at most half as large on leftover classes as on named classes of the same size in the same task, and MedicalAbstracts, where the champion loses by 0.020 bits, to be an example.
- **Design:** Write down the leftover classes of all fresh and non-legal tasks from dataset cards alone. From stored predictions, compute the difference champion minus 619 + e5 per test row and class, and compare each leftover class with the named class of nearest size in the same task, with errors clustered by task. Treat it as an analysis; add the density feature only if the gap is clear, with the same feature on the matched named class as control.
- **Success and stop:** The analysis passes if the matched gap is at least 0.03 bits per row with the expected sign in 70 % of tasks having a leftover class. Killed if the gap is below 0.01 bits.
- **First test:** Split the MedicalAbstracts loss by class; if the general-conditions class does not carry most of it, the motivating example is gone.
- **Earlier work:** [research/idea_notes.md:436](research/idea_notes.md#L436) — Idea 130 gave every class its own gain on the readings and was neutral. No record groups classes by meaning, such as 'other' or 'none', or compares them with named classes of the same size.
- **Facts checked (partly right):** The champion does lose 0.020 bits on MedicalAbstracts (idea_notes.md:1342; champion_fresh.json:325-334). That its general-conditions class causes this was not checked; the per-class probabilities are not in this copy.
- **Needs:** The stored .npz predictions are only on the original machine. One user is unlikely to have two human markers, so fix the list of leftover classes in writing before any per-class score is seen.

### Kernel and geometry

<a id="experiment-110"></a>
#### 110. Replace the readings by one multinomial kernel logistic regression

3 experts · value 4 · chance 17 % · a day

- **Why:** The readings are functions of the labels, and only for that reason does the model need a leave-one-out rule, a backoff prior and signed weights that sum to 1. A multinomial logistic regression on the summed similarity matrix plus two or three exponential kernels has none of these parts. It will probably lose 0.005 to 0.015 bits, because the ratio of neighbour label sums adapts to local density; if it loses less than 0.002, half of the method's machinery can go.
- **Design:** Kernel = inner products of all linear blocks of j_me5l_m3_tap plus gamma times the average over the four distances of exp(-d/t) at t = 0.17 and 0.68 times each median nearest-neighbour distance, scaled to unit mean diagonal. Turn it into features by its eigenvectors, built inside each fold, fit multinomial log loss, and average over penalty and gamma in {0, 0.3, 1, 3} by the same five-fold evidence. Arms: gamma = 0 (linear only), the full gamma grid, the present family, and a hybrid of kernel features plus the reading banks. The gamma = 0 arm also measures what the readings are worth next to large encoders.
- **Success and stop:** Success: within +0.003 bits of j_me5l_m3_tap without Diversity on development split 0 and again on split 1, and at least 0.002 better than gamma = 0. Killed if more than 0.005 bits worse than the present family, or no better than gamma = 0; then report how much of the gap the kernel closes.
- **First test:** Fifteen to twenty development tasks, half with more than two classes and one third topics, three arms; stop if the kernel closes less than half of the gap between linear and present model.
- **Earlier work:** [research/idea_notes.md:536](research/idea_notes.md#L536) — A radial-kernel support vector machine with calibration afterwards, on one encoder, lost by 0.0108 bits (0.0141 after averaging). This idea uses the log loss directly, keeps a linear part in the kernel and all encoders. No kernel logistic regression result was found.
- **Facts checked (confirmed in the files):** The earlier loss was attributed partly to calibrating one-against-one machines (idea_notes.md:536). The Gaussian process classifier (idea 326, proto/ideas_b.py:174) and the random Fourier feature base (idea 125, proto/ideas_s6.py:245) are coded but listed as not started (research/search_status.md:22), and I found no result for either.
- **Needs:** precond_fit.fit cannot run without readings; use sslr.fit with F = None, as the plain linear family does. Test rows need the kernel projection already written in family_dump._lex_features.

<a id="experiment-111"></a>
#### 111. Price in bits of a memory limited to five shown precedents

1 expert · value 4 · chance 45 % · days

- **Why:** If each query's memory may use only five training rows, all with non-negative effect weights, the loss next to the full linear part is below 0.01 bits, because the linear part already supplies the broad background. The card would then be true of the memory by construction.
- **Design:** Versions of j_me5l_m3_tap with the same folds, penalties and leave-one-out prior: (A) as now; (B) non-negative level weights summing to 1; (C) as B, with all banks restricted to one list of five rows chosen by mean rank over the four banks; (D) as C plus the best row of another class; (E) linear part only. Add a mask to ideas.readings_d and the non-negative form to precond_fit. Also run C with 15 rows to show the slope. Development split 0, then the chosen arm once on split 1. Run together with experiment [178](#experiment-178), which shares arms A, B and E.
- **Success and stop:** Success: C or D within 0.010 bits of A on split 1 without Diversity and keeping at least half of the gain of A over E. Killed if both lose more than 0.020 bits or are no better than E.
- **First test:** Arms A, C and E on 12 preselected development tasks (six with two classes, six with more) at one penalty setting; stop if C is no better than E.
- **Earlier work:** [research/idea_trials.md:287](research/idea_trials.md#L287) — Idea 90 (nearest 64 rows only) is coded at proto/ideas_s5.py:178 but listed as not started, so there is only a prediction. Non-negative weights alone were tried on BGE (+0.0019), never with a short list shared by all banks.
- **Facts checked (partly right):** The linear part does absorb most of the background, but forbidding negative weights still cost +0.0085 bits outside Diversity on BGE (research/synthesis_2026-12-15.md:101). About five effective neighbours at the peak temperature is recorded (line 158), which supports a list of five.
- **Needs:** Needs a non-negative solver (shared with experiment [178](#experiment-178)) and a mask in readings_d. The five rows must be chosen without the row itself, inside each fold, as the design says.

<a id="experiment-112"></a>
#### 112. Ceiling map: how much can kernel settings still give the joint model

1 expert · value 4 · chance 15 % · a day

- **Why:** In the single fused family j_me5l_m3_tap, an oracle choice per task of ladder shift, backoff strength or neighbour count leaves under 0.002 bits once it is chosen and scored on different test rows. If so, kernel geometry is finished for this model; if one knob shows a larger honest gap, it names the only geometric line worth pursuing.
- **Design:** In j_me5l_m3_tap, change one knob at a time with embeddings, folds and penalties fixed: all ladders shifted by -2 to +2 octaves; backoff 0.0003 to 0.03; sums cut to the nearest 5, 15, 50 or all rows; all readings removed. For each knob give the naive oracle, the honest oracle (chosen on one random half of the test rows, scored on the other, 20 halvings) and the choice by out-of-fold evidence. Control: the same choice among an equal number of refits on resampled training rows. Pools: fresh:0 and nl_bge:0, as a measurement only.
- **Success and stop:** A knob stays open only if its honest oracle gains at least 0.004 bits without Diversity and beats the resampling control; below 0.002 it is closed. If removing all readings costs under 0.005 bits, drop every kernel proposal.
- **First test:** Common ladder shifts and the removal arm on 12 non-legal tasks at one penalty setting; stop the shift arm if even its naive oracle is under 0.002 bits.
- **Earlier work:** [research/synthesis_2026-12-15.md:105](research/synthesis_2026-12-15.md#L105) — On BGE alone the average was flat, but per-task best choices were not reported there. Other oracles (regret 0.0239; temperature 0.010; family 0.007 to 0.008) were chosen and scored on the same rows. New here: the four-bank model, separate knobs and an honest split of the test rows.
- **Facts checked (confirmed in the files):** The quoted oracles are at research/analyses.md:136 and idea_notes.md:849, and the two pools hold 29 + 24 = 53 tasks. The removal arm will probably exceed 0.005 bits: linear models on nearly the same features score 0.4166 (idea_notes.md:1223) against 0.3945 for the joint family (line 1178).
- **Needs:** The full design is roughly 30 model variants on 53 tasks, each with five folds; shifting single ladders and the attainable-choice arm should wait until a naive oracle shows something.

<a id="experiment-113"></a>
#### 113. How many smooth components of the sixteen temperature readings matter?

7 experts · value 3 · chance 60 % · a day

- **Why:** Viewed as a function of log temperature, the class log-probabilities are smooth, so 3 or 4 cosine frequencies per distance carry over 99 % of their energy. A model that sees only these fixed combinations should score within 0.002 bits of the 16-reading model. A user would then be taught 'level, tilt, bend' instead of sixteen numbers.
- **Design:** In j_me5l_m3_tap restrict each bank's 16 weights to the first r cosine components along log temperature, r = 1, 2, 3, 4 and 6, keeping the original penalty on the expanded weights and the sum at 1. Controls are the full 16 and random subspaces of the same size. Choose r on development split 0 and check once on split 1, with Diversity shown separately. Report the spectrum of weight times reading, and the number of directions set by data rather than penalty.
- **Success and stop:** Success if some r of at most 4 is within 0.002 bits of the full model on split 1 without Diversity and beats its random subspace. Killed if r = 4 costs more than 0.004 bits.
- **First test:** r = 3 against 16 on 12 development tasks at each task's best penalty; a loss above 0.01 bits stops the refits.
- **Earlier work:** [research/idea_notes.md:311](research/idea_notes.md#L311) — Three weight shapes learned from other tasks gave -0.0021 ± 0.0034 on single encoders, with a large loss on Diversity. A fixed smooth basis in the fused four-bank model is suggested in FurtherImprovementThoughts.md:350, and I found no trial of it.
- **Facts checked (partly right):** Near-collinearity is recorded (research/analyses.md:17, median condition number about 3e8), and restricting Q in proto/precond_fit.py:61 is a valid way to reduce the basis. The swap proposal's claim that every ladder is centred on 0.17 times its own neighbour distance is false for BGE, which uses the fixed ladder (proto/champion.py:76).
- **Needs:** For the weight swap, give the BGE bank the relative ladder first, or its levels do not correspond to those of the other banks.

<a id="experiment-114"></a>
#### 114. One neighbour bank on the summed distance instead of four banks

2 experts · value 3 · chance 35 % · a day

- **Why:** The linear part already sees the encoders only through the sum of their similarity matrices, because concatenating features adds inner products. If the neighbour readings use that same sum, 64 readings shrink to 16 and the model becomes one matrix plus one ladder. I expect a loss of at most 0.002 bits, since the encoders are correlated and the shared weights are strongly penalized.
- **Design:** Build D as the mean over BGE, multilingual-e5-large, BGE-M3 and character n-grams of each distance divided by its own median leave-one-out nearest-neighbour distance, then use rel_ladder and readings_d as for any other bank. Arms with an identical linear part: (A) four banks as now; (B) the scaled summed bank alone; (C) the scaled dense sum plus the character bank; (D) one multilingual-e5-large bank alone, to show whether summing matters; (E) the unscaled sum. Reuse fusion() of proto/champion.py on development split 0 and confirm once on split 1. The question of the summed bank as an extra bank belongs to experiment [120](#experiment-120) and can share the same run.
- **Success and stop:** Success: B or C is within 0.002 bits of A without Diversity on both splits and at least 0.002 better than D. Killed if both lose 0.004 or more on split 0; if D ties B, keep D.
- **First test:** Arms A, B and D on 20 tasks of split 0, including five Wikipedia chemistry and the five Diversity tasks, judged by five-fold evidence.
- **Earlier work:** [research/idea_notes.md:276](research/idea_notes.md#L276) — Idea 99 replaced one dense bank by a dense-plus-word-TF-IDF distance and tied on average, losing 0.021 on Wikipedia chemistry. A sum over several dense encoders, set against four separate banks, was not found in the records.
- **Facts checked (confirmed in the files):** The linear part is a plain concatenation (proto/champion.py:78), so it does see only the weighted sum of the inner products. But median nearest-neighbour distances differ up to 11-fold between encoders (research/synthesis_2026-12-15.md:117), so an unscaled sum would be dominated by the encoders and word features with large distances.

<a id="experiment-115"></a>
#### 115. Test the 0.17 temperature law on data of known dimension

1 expert · value 3 · chance 75 % · hours

- **Why:** The derivation gives best temperature / nearest-neighbour distance = 2 / intrinsic dimension, whatever the number of rows. It rests on 2 ln k being much smaller than the dimension, yet for dimension 12 and k = 1000 that is 13.8 against 12. The paper's own sentence-pair case gives 2/37 = 0.054 against 0.105 observed. I expect the formula to fail by about a factor of two outside dimension 6 to 15, so that 0.17 is an empirical constant.
- **Design:** Generate points on manifolds of dimension 2, 4, 8, 12, 24 and 48 inside 768 dimensions, with known class probabilities at two smoothness levels and 250 to 16000 rows. For each cell record the best single temperature by leave-one-out loss and the positive peak of the 16 fitted weights, both divided by the median nearest-neighbour distance. Compare three predictors fixed beforehand: 2/dimension, constant 0.17, and the exact order-statistic formula solved for five effective neighbours. Then score the same three on the recorded real peaks.
- **Success and stop:** A clear verdict counts as success: the law stands if 2/dimension is within 25 % in at least 80 % of cells and beats the constant on real tasks; it falls if its median error exceeds 50 % or label smoothness alone moves the ratio more than 1.5 times. Anything between is inconclusive.
- **First test:** Dimensions 4, 12 and 48 with 1000 rows, two smoothness levels and five seeds; if smoothness alone moves the best ratio by more than 1.5 times, the derivation is not the explanation.
- **Earlier work:** [research/analyses.md:13](research/analyses.md#L13) — On real tasks the ratio correlated only weakly with estimated dimension and not at all with row count. Neither quantity was controlled, and no synthetic test with known dimension was found; idea 16, which scales the ladder by dimension, is coded but I found no result.
- **Facts checked (confirmed in the files):** The formula, its condition 2 ln k much smaller than the dimension, and the sentence-pair case (dimension 37, observed 0.105 against a predicted 0.054) are in research/paper.md:315-346. Fine-tuned MiniLM also misfits: dimension 14.3 predicts 0.14, observed 0.362 (synthesis_2026-12-15.md:158).
- **Needs:** The paper defines the peak as the mean temperature of the positive fitted weights, not the best single temperature, so both must be reported. Scaling points to unit length can change the effective dimension; check it with TwoNN.

<a id="experiment-116"></a>
#### 116. Do training rows and new rows get the same neighbour readings?

1 expert · value 3 · chance 50 % · hours

- **Why:** Readings of a training row are meant to look like readings of a new row. For plain embedding distances they do. For the character n-gram bank, the 'tot' whitening and the Ricci columns they do not, because the row helped to build the vocabulary, the covariance or the graph. I expect a clear shift in nearest-neighbour distance and cold readings for these three banks and none for the dense banks.
- **Design:** For 50 rows in each of 20 development tasks, compute the readings twice against the same other rows: by the leave-one-out path, and by removing the row, rebuilding vocabulary, covariance or graph, and sending it through the test path with the temperature ladder held fixed. Banks: character n-grams first, then whitening and Ricci, with the dense BGE bank as control. Report paired changes in nearest distance and in each of the 16 readings, and compare with the gap between training and real test rows. If the character bank is asymmetric, follow up with a corrected vocabulary rule (count documents without the row) and score it in bits.
- **Success and stop:** Success: the dense control agrees within 1e-9, and some bank's median nearest distance moves by more than 5 % or a cold reading by more than 0.1 nats. If no bank does, close the question and do not build the repair.
- **First test:** One task, 50 rows, character bank and dense control only, on one CPU core, no model fitted.
- **Earlier work:** [research/idea_notes.md:1275](research/idea_notes.md#L1275) — Only the row's own label was audited (the prior, and proto/audit_loo.py). Whether a row's own text shapes the vocabulary, or its embedding the covariance and graph, was not measured in any record I found.
- **Facts checked (confirmed in the files):** TF-IDF is fitted on all training texts with a minimum of two documents (proto/family_dump.py:83-93), so an n-gram shared by a row and one other row counts for a training row but not for a new one. Whitening and the neighbour graph are likewise built with the row inside (proto/ideas_wave2.py:54-63, proto/ideas_wave2b.py:104-139).
- **Needs:** Only the character bank matters for j_me5l_m3_tap; whitening and Ricci columns belong to families that seldom get weight. The TF-IDF linear features have the same asymmetry and should be measured too.

<a id="experiment-117"></a>
#### 117. Does the temperature ladder recover a planted distance scale?

2 experts · value 2 · chance 60 % · hours

- **Why:** In log temperature the exponential kernel's response to one planted squared distance is a fixed bump that only shifts, so its Fourier transform fixes how coarse the ladder may be. By my hand calculation the size of that transform, |Gamma(1 + i w)|, at the sampling limit is about 0.000005 for half-octave steps, 0.004 for one octave and 0.11 for two octaves. So every second level should add nothing, while every fourth should lose something.
- **Design:** Build synthetic memories whose labels agree within balls of a known radius while the median nearest-neighbour distance stays fixed. Sweep the radius and shift the ladder by -2, 0 and +2 octaves, fitting with precond_fit.fit; random labels are the null and single-temperature bits the reference. Then move the ladder on 20 real tasks to see whether the reported 0.17 peak follows the data or the ladder. Leave the 8-against-16-level comparison to the level-reduction study.
- **Success and stop:** A slope of recovered against planted log scale of at least 0.8 means the weights measure the data; at most 0.4 means they must not be read as a scale. The test is void if single-temperature bits show no peak at the planted scale.
- **First test:** Three planted radii, three ladder positions, readings only: nine small fits on one processor core.
- **Earlier work:** [research/mteb_report.md:54](research/mteb_report.md#L54) — Fewer levels were compared on one encoder with the older penalty; sixteen were slightly better. Recovery of a known planted scale, and level spacing in the fused model, were never tested.
- **Facts checked (partly right):** The transform sizes 0.000005, 0.004 and 0.11 and the flat-weight centre of 0.14 check out by hand. But 'today's ladder is centred on that very number' is wrong for the BGE bank, which uses the fixed ladder 0.005 to 0.905 (proto/champion.py:76, proto/ideas_wave2c.py:56); only the other three banks use proto/ideas_x.py:82.

<a id="experiment-118"></a>
#### 118. Re-test flexible level-weight ideas without the label-revealing prior

2 experts · value 2 · chance 8 % · a day

- **Why:** Ideas that give the level weights more freedom could exploit the old label-revealing backoff prior more than the shared-weight reference could, so their recorded losses are partly an artefact. With the shared leave-one-out prior, at least one per-class variant should improve on tasks with more than two classes.
- **Design:** Refit ideas 28, 128, 60 and 29 plus the reference (idea 0) with proto/ideas.py on BGE, under the constant and the leave-one-out prior, on the 22 development tasks with more than two classes, split 0. Use separate output and cache folders per prior and the same current solver. The primary quantity is (idea minus reference, new prior) minus (idea minus reference, old prior), with ideas 1 and 102 as controls without extra weight freedom. Add the noise-label test as a direct check that the free-sum models do not leak under the new prior too. Port to j_me5l_m3_tap only what beats the new reference on split 1.
- **Success and stop:** Success: mean interaction below -0.003 bits with at least 15 of 22 tasks in that direction, controls within 0.002, and one idea beating the new reference by 0.002 on split 1. Kill and certify the old verdicts if the interaction is within 0.002.
- **First test:** Run the noise-label test (n = 400; 2, 10 and 40 classes) for ideas 28, 29 and 128 under both priors; stop if they leak no more than the reference under the old prior.
- **Earlier work:** [research/idea_notes.md:1296](research/idea_notes.md#L1296) — Ideas 28, 54, 60, 128, 129, 130 and the gates were run with the old prior on single encoders (between -0.001 and +0.03 bits). Idea 2350 and the champion refit tested the new prior only in models with shared weights, where it changed almost nothing. The new part is the interaction between weight freedom and prior.
- **Facts checked (partly right):** The leak, the missing refits and the cache trap in ideas.ref_cands (proto/ideas.py:202-212, used by idea 54 at 376) are confirmed. However, class-specific weights already did best on the many-class topic tasks under the old prior (research/idea_notes.md:302, 435, 482), which is where a leak should have hurt them most.
- **Needs:** The fitting code was changed on 2026-12-16 (research/search_status.md:44), so the constant arm will not exactly reproduce trials run earlier; refit both arms. The new prior is safe only when the level weights sum to 1 (idea_notes.md:1262). Free per-class or gate weights can still read the label from the prior that omits it, so train-minus-test loss must be reported under both priors.

<a id="experiment-119"></a>
#### 119. One temperature rule for all encoders, or no own-encoder bank

1 expert · value 2 · chance 65 % · hours

- **Why:** The documentation says '16 temperatures per distance', but the code has two readings of it. The task's own encoder uses a fixed ladder from 0.005 to 0.905, while every other bank is centred on 0.17 times that task's nearest-neighbour distance. On tasks where the two differ by more than one octave, the relative rule should help the own-encoder bank.
- **Design:** First compute, without fits, the offset in octaves between 0.08 and 0.17 times the median nearest-neighbour distance for each task. Then fit j_me5l_m3_tap with three versions of the own-encoder bank: fixed ladder (as now), relative ladder, and no such bank. Use the development tasks with an offset above one octave plus as many matched ones on split 0, and check on split 1. If the arms tie, take the simplest: delete the bank, or use one rule everywhere.
- **Success and stop:** Success for the simplification: relative rule or no bank within 0.001 bits of the present model on both splits. A gain is claimed only at 0.002 bits or more on the large-offset tasks on both splits; if removal costs over 0.002, keep the bank.
- **First test:** Compute the offsets; if fewer than 10 of 100 development tasks exceed one octave, run only the arm without the bank on 20 tasks.
- **Earlier work:** [research/idea_notes.md:203](research/idea_notes.md#L203) — The relative ladder gave -0.0008 bits over both small encoders, nearly all from ContractNLI and OPP115. It was tried in the single-encoder model only; removing the own-encoder bank from the fused model was not found in the records.
- **Facts checked (confirmed in the files):** The own encoder uses the fixed ladder (proto/ideas_wave2c.py:54-57), the other banks use rel_ladder (proto/champion.py:69). For BGE the two nearly coincide on the median task: 0.17 times 0.451 (research/analyses.md:7) is 0.077 against a centre of 0.08.

<a id="experiment-120"></a>
#### 120. Extra bank on the joint distance of several encoders

1 expert · value 2 · chance 10 % · hours

- **Why:** Every encoder's readings are added, so a label that depends on the COMBINATION of what two encoders see is invisible: each bank reads 50/50 and the linear part cannot help either. One extra bank on the summed distances (a product of kernels) solves the planted case. On real tasks I expect a small gain at best.
- **Design:** Toy: encoder A shows cluster a, encoder B shows cluster b, the label is their exclusive-or, 600 rows; compare today's model with and without a bank on the sum of scaled distances. Real: add to j_me5l_m3_tap one 16-level bank on the sum of BGE, multilingual-e5-large and BGE-M3 distances, each divided by its median nearest-neighbour distance. Controls: a duplicate BGE bank with the same number of columns, and a joint bank with one encoder's stored rows permuted within class. Development split 0, confirm on split 1; share the run with experiment [114](#experiment-114).
- **Success and stop:** Real tasks: at least 0.002 bits better than the present model and than both controls without Diversity, sign test p < 0.05, repeated on split 1. Dead if the gain is under 0.001 bits.
- **First test:** The toy, then five-fold evidence on 20 development tasks chosen by name order.
- **Earlier work:** [research/idea_notes.md:278](research/idea_notes.md#L278) — Idea 99 replaced the dense bank by a dense-times-word kernel and tied. The recommended follow-up, a product kernel as an extra bank, was not found in the records, and neither was a product over several dense encoders.
- **Facts checked (confirmed in the files):** The model adds one log reading per bank to a linear score (proto/precond_fit.py:47-49, proto/champion.py:78-79), so a label that is an exclusive-or of two encoders' clusters is indeed out of reach. That real labels need this is unsupported: new kernels on the same embedding were 'near saturation' (idea_notes.md:752).

<a id="experiment-121"></a>
#### 121. One bank on a combined distance from several encoders, with few learned weights

1 expert · value 2 · chance 6 % · days

- **Why:** A class with three rows cannot teach its own weights, but 1000 rows give about 500,000 pairs labelled same class or different class. A handful of numbers that say how BGE, multilingual-e5-large, BGE-M3, layer 16, word and character similarity combine to signal 'same class' can be shared by all classes. A bank on this combined distance requires agreement between views, which adding up separate log readings cannot express. I expect it to fail on average and to win, if anywhere, on long-tailed many-class tasks.
- **Design:** On many-class tasks from development and multilingual split 1, add one fifth bank to j_me5l_m3_tap built on the sum of six median-scaled distances with equal weights. Only if that gains, compare weights averaged over other task families and weights learned on cross-fitted pairs. Confirm once on many-class tasks never scored.
- **Success and stop:** Success if the learned bank gains at least 0.008 bits on many-class tasks, is better on 70 % of them, and beats equal weights by 0.003. Killed if the gain is under 0.002, or if learning adds nothing and equal weights gain less than 0.005.
- **First test:** Add only the equal-weight combined bank on five many-class tasks; stop if the mean gain is under 0.002 bits.
- **Earlier work:** [research/idea_notes.md:278](research/idea_notes.md#L278) — The product of dense and word kernels in place of the dense bank gave exactly zero, and the extra-bank version was not run. Learned metrics did badly: idea 81 lost 0.13 bits, and the metric bank of idea 718 gained 0.0014 without Diversity, the same as its unmatched control (idea_notes.md:1094). This one has six numbers, several encoders and many-class tasks only.
- **Facts checked (partly right):** The quoted trials are correct. But the claim that adding log readings cannot express agreement is only partly a gap: the fused family already adds log readings from four banks (proto/champion.py:79), and idea 718 already tried a learned combined metric on two encoders as an extra bank and tied its control.
- **Needs:** The pair model needs its own cross-fitting inside each fold, otherwise leave-one-out readings look too sharp. The final claim needs new many-class tasks to be fetched and embedded, for example MTOP intent in other languages.

### Fitting and regularization

<a id="experiment-122"></a>
#### 122. Collapse the averaged penalty settings into one coefficient set

1 expert · value 4 · chance 80 % · hours

- **Why:** Within a family all 24 penalty settings use the same features and readings, and their logits are linear in W, b and c. Averaging coefficients with the evidence weights is therefore exactly geometric averaging of their predictions. I expect it to match the present arithmetic average within 0.001 bits and to leave one small model that can be read and scored directly.
- **Design:** Refit only the final stage of j_me5l_m3_tap on both development splits, using the stored out-of-fold evidence. From the same fits score the present probability average, one model with evidence-weighted coefficients, and the single best setting. Report by effective number of active settings, with stored size and time per row; if it passes, use it in the package.
- **Success and stop:** Success if the collapsed model is less than 0.001 bits worse in the mean on both splits and no task loses more than 0.01. Killed if the mean loss reaches 0.002.
- **First test:** The 10 tasks with the most evenly spread evidence weights; a mean loss above 0.003 bits there ends it.
- **Earlier work:** [research/idea_notes.md:1073](research/idea_notes.md#L1073) — Geometric pooling was tried between model families and gained too little. Pooling the penalty settings inside one family, where it collapses to one coefficient set, was not tried.
- **Facts checked (confirmed in the files):** proto/precond_fit.py:47-49 has logits linear in W, b and c with shared axes, so averaging coefficients equals normalised geometric averaging, and the weights still sum to 1. champion.py:151 now averages probabilities; coefficients are not stored, so final fits must be repeated.

<a id="experiment-123"></a>
#### 123. Replace cross-validation by a few fixed penalty settings

1 expert · value 4 · chance 35 % · hours

- **Why:** With one family left, the five folds serve only to weight 24 penalty settings. If those weights concentrate on similar settings across tasks, a fixed equal average over about four settings, the same for every task, should come within 0.002 bits and remove five sixths of the fitting stages.
- **Design:** Step 1 reads the stored likelihoods and computes, with the task's own family left out, the regret of the best single setting, the best four with equal weight, all 24 with equal weight, and a rule in log rows and log classes. Step 2 refits once per task with the winners on development split 1 and compares with the cross-validated model. Report the mean, the worst tasks and the fitting time saved.
- **Success and stop:** Success if a fixed rule is within 0.002 bits of the cross-validated model on split 1 and on the scored held-out pools, with no task losing more than 0.05. Killed if the best four settings already show an out-of-fold regret above 0.005 bits per row.
- **First test:** The regret table from stored arrays alone, no fitting.
- **Earlier work:** [research/idea_notes.md:576](research/idea_notes.md#L576) — A coarser grid with per-task validation choice lost 0.0020 bits on single encoders. This idea drops per-task choice altogether and averages a few fixed settings in the fused model, which was not tried.
- **Facts checked (confirmed in the files):** proto/champion.py:145-154 stores 24 out-of-fold log-likelihoods per task as ll_j_me5l_m3_tap, and idea 605's 0.0197 deficit is at idea_notes.md:645. Whether the weights concentrate on similar settings across tasks is not known; the dumps are not in this copy.
- **Needs:** The .npz dumps exist only on the main machine (Handover.md:120), so step 1 must run there.

<a id="experiment-124"></a>
#### 124. One relative temperature profile with one gain per reading bank

3 experts · value 3 · chance 45 % · a day

- **Why:** The fused family has 64 level weights, and its BGE bank alone uses a fixed ladder while the other three use a relative one. Since the useful temperature is a similar multiple of the nearest-neighbour distance in all encoders, one relative profile of 16 weights plus one gain per bank should score the same.
- **Design:** In j_me5l_m3_tap alone, same folds and penalties, compare: (A) as recorded; (B) the BGE bank also on the relative ladder, 64 free weights; (C) 16 shared weights times 4 gains, fitted by alternating the precond_fit.py solver from two starts; (D) the same with a separate profile for characters; (E) a flat profile with gains only, as control. Decide on development split 0, then check split 1 and the 37 non-English tasks. The aim is equivalence and a simpler package, not lower bits.
- **Success and stop:** C or D is adopted if no worse than A by more than 0.001 bits on split 0 and 0.002 on the other pools, and at least 0.002 better than the flat control. Dropped if both are worse than A by more than 0.002 on split 0.
- **First test:** Refit A on 20 development tasks and measure how much of the 4 × 16 weight table one common profile explains; below 70 %, run only arm B.
- **Earlier work:** [research/idea_notes.md:203](research/idea_notes.md#L203) — The relative ladder was neutral in the old one-bank model, and idea 129 tried low-rank weights over classes, not banks. One shared profile with a gain per bank was not tried in the fused family.
- **Facts checked (partly right):** The mixture is real: BGE uses the fixed ladder and the other banks a relative one (proto/ideas_wave2c.py:54-57, proto/champion.py:66-80), with 64 weights summing to 1. But expert 40 misreads idea 269: its 'one shared c' is shared over classes, with 32 separate level weights (proto/ideas_x.py:192-205), so it says nothing against tied banks.

<a id="experiment-125"></a>
#### 125. Average the five cross-validation models with the full fit

1 expert · value 3 · chance 30 % · a day

- **Why:** Cross-validation already fits five models on 80 per cent of the rows and throws them away. Averaging their logits with the full fit should remove part of the variance of the readings model and gain about 0.002 to 0.004 bits, mostly on small and many-class tasks.
- **Design:** In the fold loop of proto/champion.py let j_me5l_m3_tap also predict the test rows, with memory, centring and TF-IDF from that fold only. Compare the full fit with half full-fit logits plus half mean fold logits, the registered arm, and with an entropy-matched softening of the full fit. Screen on development split 0, check on split 1, and confirm on a new pool only if it passes.
- **Success and stop:** Go on if the registered arm beats the full fit by at least 0.002 bits on both development splits without Diversity and beats the entropy-matched control by 0.001. Dead if the gain is below 0.001 or the control does as well.
- **First test:** Twelve development tasks, four smallest, four with the most classes and four with two classes; stop if the mean is not better than the full fit.
- **Earlier work:** [research/idea_notes.md:554](research/idea_notes.md#L554) — Bagging was tried only on plain logistic regression, with a small gain, and idea 720b only pushed away from the fold mean, which did not help. Averaging the fold fits of the fused reading model with the full fit was not tried.
- **Facts checked (confirmed in the files):** proto/champion.py:140-151 fits all settings on five folds, uses them only for held-out likelihood and then refits. The quoted ContractNLI variance terms, 0.0429 against 0.0298, are correct (research/analyses.md:431-432).
- **Needs:** fresh:0 and nl_bge:0 are already scored, so they can only screen; a claim needs a new pool. Fold coefficients must be kept, or test rows predicted inside each fold.

<a id="experiment-126"></a>
#### 126. Separate penalty strength for each feature block, pooled across tasks

1 expert · value 3 · chance 25 % · days

- **Why:** All five linear blocks share one penalty C at hand-set weights 1, 1, 1, 0.5 and 1. Treating each block's prior variance as a unit drawn from a population, and averaging over draws by out-of-fold evidence, should gain about 0.003 bits, mostly where one information source dominates.
- **Design:** Start with one-at-a-time halving and doubling of each block's scale on about 30 development tasks at each task's best C. If this shows room, estimate one common scale vector and its spread on split 0 with the task's family left out, then average 12 drawn vectors by out-of-fold evidence. Compare on split 1 with today's vector, with the common vector alone, and with 12 vectors from an equal-mean population.
- **Success and stop:** Success if split 1 improves by at least 0.002 bits without Diversity, sign test p < 0.05, and the learned population beats the equal-mean one. Killed if nothing beats today's vector by 0.001.
- **First test:** Ten one-at-a-time vectors on 30 tasks; stop if the best vector per task, chosen by out-of-fold likelihood, gains under 0.002 test bits.
- **Earlier work:** [research/idea_notes.md:845](research/idea_notes.md#L845) — Averaging over TF-IDF weights helped on the selection data but was not confirmed as part of portfolio 624. This idea extends it to all five blocks of the fused model with a learned population of scales.
- **Facts checked (confirmed in the files):** proto/champion.py:76-78 joins BGE, multilingual-e5-large, BGE-M3 and TF-IDF at weight 1 and the layer-16 block at 0.5, under one C. Scaling a block does equal changing its penalty.
- **Needs:** 24 scale vectors times penalties times folds on 100 tasks is long for one computer; screen one scale at a time first.

<a id="experiment-127"></a>
#### 127. Score each label by refitting with the test row added under it

2 experts · value 2 · chance 6 % · days

- **Why:** Leave-one-out treats training and test rows differently. Full symmetry comes from adding the test row to the training set with each label k in turn, refitting, and normalising the probability that each refit gives to its own added label (conditional normalised maximum likelihood). This should damp overconfident predictions on high-leverage rows. I expect it to fail on the mean but to help on small tasks and rare classes.
- **Design:** Use one family at one fixed penalty on two-class tasks with under 300 training rows. For each test row and label, add the row to fit and memory, refit from the present optimum, take the fitted probability of that label, and normalize over labels. Compare with the ordinary prediction, with one temperature per task fitted on out-of-fold predictions, and with updating the linear part only. Check the code first on a three-point case solved by hand.
- **Success and stop:** Success if at least 0.004 bits better than the ordinary prediction and 0.002 better than the temperature control on at least 30 small tasks, sign test p < 0.05. Dead if it does not beat the temperature control in the first test.
- **First test:** Exact refits on five small two-class tasks with 100 test rows each; stop if the mean loses to the temperature control on four of the five.
- **Earlier work:** [research/idea_notes.md:546](research/idea_notes.md#L546) — Idea 338 damped logistic regression with a diagonal approximation to the weight uncertainty and lost by 0.13 bits. Refitting with the test row under every candidate label is a different rule and was not found; conformal sets (research/analyses.md:246) were used only for coverage.
- **Facts checked (partly right):** The asymmetry between training and test readings is real (proto/ideas.py:154-166). But little overconfidence is left to remove: a perfect temperature per task would gain only 0.010 bits (idea_notes.md:849), and fitted temperature scaling lost (line 503).
- **Needs:** Exact refits are affordable only for few classes and small tasks. A one-step update with the full curvature must be written and checked before any wider use, and the rule is out of reach for tasks with many classes.

<a id="experiment-128"></a>
#### 128. Paper-derived limit tests for the reading core, and empty declared labels

1 expert · value 2 · chance 90 % · hours

- **Why:** The champion's reading and fitting core should reproduce answers derivable on paper at every extreme. I expect the readings to pass, and declared-but-empty labels to be the weak place, because the prior adds half a count per declared class: 100 empty labels take 50 pseudo-counts, against about 300 real rows.
- **Design:** Separate the core of `fusion` in proto/champion.py from the cached encoder files, which packaging needs anyway. Add the six-row tests: very hot, very cold, ties, strong penalty, renamed classes and duplicated rows. For empty labels, check 0 and 100 extra classes on a few real tasks, watching solver behaviour, because an absent class has no finite optimal intercept, as well as renormalised bits.
- **Success and stop:** Every limit agrees with the paper value within 1e-6, and 10 empty labels change renormalised bits by less than 0.002 on every task. Change the prior only if this fails and a fixed total count repairs it at no more than 0.001 bits.
- **First test:** One two-class task with 100 empty labels on the BGE bank; a change below 0.0005 bits ends part 2.
- **Earlier work:** [research/synthesis_2026-12-15.md:105](research/synthesis_2026-12-15.md#L105) — This shows that backoff strength hardly matters. Empty labels were never varied, but their effect on real classes acts through that same backoff term.
- **Facts checked (partly right):** Half a count per declared class is right (proto/sslr.py:68, proto/ideas.py:158). But for the real classes, extra empty labels only shrink the backoff by the factor (n + K/2)/(n + K'/2), about 0.86 for 100 empty labels on 300 rows, so the feared effect should be almost nil. A test of an unseen class in the reading model also exists, for multilabel data (proto/test_core_regressions.py:129).

<a id="experiment-129"></a>
#### 129. Duality gap for each fit, and the pull of the sum-to-one constraint

1 expert · value 2 · chance 85 % · a day

- **Why:** With penalties fixed, the converged reading model is convex, so each fit can carry a duality gap. I expect the unconverged fits with 71 to 92 classes to have gaps too small to matter, which would place their losses in the model rather than the solver; and the multiplier of 'level weights sum to 1' to point towards tempering (a sum below 1) mainly on tasks with small classes.
- **Design:** First simply run the unconverged many-class fits of j_me5l_m3_tap (MTOPIntent, IFlyTek) on with ten times the steps and compare test bits. Then add the dual value beside precond_fit.objective, repairing the free intercepts so that residuals sum to zero per class, as a routine check for the package. Report the multiplier of the sum constraint only as a by-product, on two splits.
- **Success and stop:** The solver is cleared if finishing the fits changes every task by less than 0.002 bits and the gap is below 1e-4 nats per row in 95% of fits. It is implicated if any task moves by more than 0.01 bits.
- **First test:** MTOPIntent German and IFlyTek at the penalties with weight, run on until the scaled gradient is below 1e-6; unchanged bits close the solver question.
- **Earlier work:** [research/idea_notes.md:847](research/idea_notes.md#L847) — Converging the older joint family changed 619 by only -0.0001 bits on the development tasks. No duality gap was ever computed, and the unconverged tasks with 71 to 92 classes were never run on to the end.
- **Facts checked (partly right):** The objective in proto/precond_fit.py:1-10 is convex at fixed penalties, and idea_notes.md:1391-1392 reports gradients up to 2.1e-3 for 71 to 92 classes. The MAUD example is wrong for this model: there only the Ricci family `rc` stopped short, with no weight in the champion (idea_notes.md:1310-1311).

<a id="experiment-130"></a>
#### 130. Sensitivity of the fused model to its hand-set constants

1 expert · value 2 · chance 60 % · days

- **Why:** Most hand-set constants in the fused family can move by a factor of four without a change above 0.002 bits, but one or two cannot, and nothing in the code says which. Many were chosen for one encoder, one validation split or a retired model.
- **Design:** Use j_me5l_m3_tap alone on 24 stratified development tasks. Skip class smoothing, since it enters only through the small backoff term, and keep one backoff check. Vary the smoothness weight, ladder centre, fixed against relative BGE ladder, character/word TF-IDF mix and layer-16 weight, one at a time. Record test bits and out-of-fold evidence against the unchanged model, and repeat only arms that move by more than 0.003 bits on 24 other tasks.
- **Success and stop:** A constant is load-bearing if one direction costs at least 0.005 bits on both task sets, and a leftover if both directions stay within 0.002 on both. The study fails if fewer than half of the constants can be classified.
- **First test:** Ladder centre halved and doubled, and TF-IDF mix 0.25/0.75, on 8 tasks; if nothing moves by more than 0.001 bits, write 'flat' in the comments and stop.
- **Earlier work:** [research/synthesis_2026-12-15.md:105](research/synthesis_2026-12-15.md#L105) — Run 3120 did measure backoff and ladder-shift sensitivity on 100 tasks, with one encoder: all nine cells lie between 0.5041 and 0.5080. The idea differs by using the fused model and by adding smoothing, smoothness, TF-IDF mix and layer-16 weight.
- **Facts checked (partly right):** The constants exist as described: A = 0.003 and smoothness 4.0 in proto/ideas_wave2c.py:33-36, 0.17 in proto/ideas_x.py:82, and the fixed ladder for BGE only (ideas_wave2c.py:56). But 'sensitivity curves not run' is outdated: analyses.md:413 says so, while synthesis_2026-12-15.md:103-111 holds the finished table.

<a id="experiment-131"></a>
#### 131. Map the penalty and temperature optimum, including fold-seed noise

1 expert · value 2 · chance 50 % · days

- **Why:** Out-of-fold bits are a smooth, nearly flat ridge around the chosen settings, and winner choices between neighbouring settings are mostly fold noise. If so, a handful of settings can replace the 24-point grid, and the fixed tap weight 0.5 and the temperature centre 0.17 are neither lucky nor special.
- **Design:** Keep the part that is new: refit the existing 24 penalties under 8 fold seeds on a stratified set of development tasks, and compare seed-to-seed spread with differences between neighbouring settings. Then choose at most six settings by out-of-fold likelihood with the family left out, and test them once against the full grid on split 1. Add the Gaussian process over ladder shift and layer weight only if the first part shows structure.
- **Success and stop:** Success if at most six settings stay within 0.002 bits of the full grid on split 1 at a third of the fitting time. Killed if they cost more than 0.002.
- **First test:** Six two-class tasks, 24 penalties, 8 fold seeds: if seed noise is below a tenth of the differences between neighbours, the flat-ridge claim is dead.
- **Earlier work:** [research/idea_notes.md:468](research/idea_notes.md#L468) — Random search and the sensitivity table 3120 already showed a flat optimum on single encoders. Fold-seed noise and the fused model's surface were not measured.
- **Facts checked (confirmed in the files):** Folds always use seed 13 (proto/champion.py:140), and layer weights were compared only at 0, 1/4, 1/2 and 1 in linear models (idea_notes.md:1147). The BGE bank uses a fixed ladder, not one centred on 0.17 times the neighbour distance (champion.py:76), so shifting 'the ladder' has to be defined for it.
- **Needs:** About 40 points times 3 seeds times 5 folds on 24 tasks is a heavy use of one computer; cut to the penalties first. The fresh pool is already scored.

<a id="experiment-132"></a>
#### 132. Soften the averaging over penalty settings inside the single fused family

1 expert · value 2 · chance 7 % · a day

- **Why:** The winner-take-all rule acts twice: between families, and among the 24 penalty settings within each family. If the fused family is used alone, the inner choice is the only averaging left, and an exponent well below 1 should keep several near-equal settings alive and help the tasks with fewest rows.
- **Design:** For j_me5l_m3_tap alone, refit all 24 settings on the full training rows once and store the test probabilities and per-row out-of-fold scores of each. Then score exponents 1, 0.5, 0.2, 0.1 and 0.05, the single best setting, and one rule without tuning based on the standard error of the summed score. Choose on development split 0 and confirm once on split 1. The non-legal and fresh pools are secondary, since they have been scored.
- **Success and stop:** Success if the exponent chosen on split 0 beats exponent 1 by more than 0.002 bits without Diversity on split 1 and on the fresh pool. Dead if the best gain on split 0 is below 0.001.
- **First test:** No fits: from the stored log-likelihoods, count the effective number of settings per task at each exponent; if exponent 1 already averages over more than four on most tasks, stop.
- **Earlier work:** [research/synthesis_2026-12-15.md:165](research/synthesis_2026-12-15.md#L165) — The proposer missed this: tempering the weights over the 117 penalty settings of the old single-encoder model was worse than full-strength averaging (-0.0109). It was not tried inside the fused family, with 5-fold evidence on all labelled rows.
- **Facts checked (partly right):** The code is as described: a softmax of summed log-likelihood over 24 settings and a cut at 1e-4 (proto/ideas_wave2.py:37-51), and proto/meta_pool.py:21-23 tempers between families only. The claim that no inner exponent was tested is wrong.

### Languages

<a id="experiment-133"></a>
#### 133. English translations in the champion's English encoder slot, with native-text control

4 experts · value 5 · chance 60 % · hours

- **Why:** Outside English the champion's own encoder is English BGE reading text it cannot understand. Giving that slot the English translation should help, most in Swahili. But the MASSIVE and SIB200 texts were themselves translated from English, so translating back partly recovers the source. The gain should be smaller on texts written in the language.
- **Design:** Run champion.py unchanged with pool ml_trans on the eight tasks with cached translations and compare with the recorded ml_bgeen fits; TF-IDF and character n-grams keep the original text. Add an arm where multilingual-e5-large reads the translation, to separate translation from the English encoder. If it passes, translate native tasks (TenKGnad, ScandiSent Finnish, TNews, Waimai, and Swahili news from MasakhaNEWS) with proto/xp_translate.py. Report parallel and native tasks separately, because MASSIVE and SIB200 were themselves translated from English.
- **Success and stop:** Success: at least 0.03 bits better on average with 7 of 8 better, then at least 0.01 on the native tasks with most of them better. Killed if the mean gain on the eight is under 0.01; if native tasks do not gain, record the earlier results as inflated by the benchmark.
- **First test:** Two fits from cached embeddings, MLMassiveIntent_sw and MLSIB200_sw with pool ml_trans, against 1.4075 and 1.2091.
- **Earlier work:** [research/idea_notes.md:471](research/idea_notes.md#L471) — Translation as a second reading bank gained 0.220 bits beside BGE-M3 in the old model. It was never put into the champion with multilingual-e5-large and layer 16, nor tested on texts written in the language.
- **Facts checked (confirmed in the files):** The recorded Swahili champion scores are 1.4075 and 1.2091 (proto/results/champion_multilingual.json:716 and 1596), while the older translation model had 1.353 and 1.080 (research/idea_notes.md:472). On Finnish and Chinese the champion is already better than that older model, so the gain should centre on Swahili.
- **Needs:** The embeddings of the translations are recorded as cached, but only on the main machine. Native Swahili tasks need new texts, translations and embeddings.

<a id="experiment-134"></a>
#### 134. Fresh pool written in African languages, champion unchanged

3 experts · value 5 · chance 70 % · days

- **Why:** 'No gain in Swahili' rests on three tasks, two of which (MASSIVE intent and scenario) come from the same translated command corpus. On native news and tweets the champion should beat 619 on BGE-M3 in languages covered by the XLM-RoBERTa pretraining of both large encoders, such as Swahili, Hausa, Amharic and Somali. It should gain little or nothing in languages outside it, such as Igbo, Yoruba, Shona or Kinyarwanda.
- **Design:** Freeze a task list from the non-English parts of MasakhaNEWS (news topics) and AfriSenti (tweet sentiment), prepared as in proto/prep_fresh.py with at most 2000 rows and the duplicate filter, plus an overlap check across languages. Fit once each with champion.py: LR and 619 on BGE-M3, the champion, and j_me5l_m3_tap alone. Fix beforehand which languages the encoders' base model covers, and cluster errors by dataset and language. As a secondary arm only, add one encoder further trained on African languages, with LaBSE as the control for 'one more encoder'.
- **Success and stop:** Confirmed if champion minus 619 on BGE-M3 is below -0.002 bits with two-sided sign test p < 0.05 and a negative mean in both sources. The Swahili exception is refuted if both native Swahili tasks gain over 0.01 bits. If the primary test fails, stop claiming the model works in every language.
- **First test:** Check downloads, row counts and overlap, then Swahili news and Swahili tweets with 619 on BGE-M3 against j_me5l_m3_tap by five-fold evidence on training rows only.
- **Earlier work:** [research/idea_notes.md:1389](research/idea_notes.md#L1389) — The champion gained 0.0324 bits on 37 tasks in 7 languages but nothing on three Swahili tasks. No African language other than Swahili and no text written by Swahili speakers was found in the records.
- **Facts checked (confirmed in the files):** The three tasks are MASSIVE intent, MASSIVE scenario and SIB200 (proto/results/champion_multilingual.json:708, 1060, 1588), all parallel text (proto/prep_multiling.py:4-8). MasakhaNEWS was loaded in English only (proto/prep_nonlegal.py:23 and 42).
- **Needs:** Datasets, licences, row counts and the encoders' language lists were named from memory and must be checked before freezing the list. MasakhaNEWS in English is already scored, so leave it out and check overlap across languages.

<a id="experiment-135"></a>
#### 135. Do translated copies or new foreign rows give the pooling gain?

1 expert · value 4 · chance 65 % · days

- **Why:** Pooling eight languages with per-language centring was the largest multilingual effect recorded, but the added rows were translations of sentences already stored. If the gain comes from new content, the same number of rows about different sentences should help clearly more. If it comes from denoising the encoder, translations should do as well.
- **Design:** On MASSIVE intent, MASSIVE scenario and SIB200, with Swahili, Arabic, Finnish and German as targets, use half the training rows. Arms: A target rows only; B plus English versions of the same rows; C plus English versions of the other half; D plus target-language rows of the other half. Use the encoders of j_me5l_m3_tap, subtract each language's training mean, let English rows enter both readings and linear part, and keep translation pairs in one fold. Use at least three random halves, and add an arm with all English rows on top of the full target set, which is the practical case.
- **Success and stop:** Clear answer if C minus B exceeds 0.01 bits and two clustered standard errors; useful if C recovers at least half of the gain from A to D. Kill if neither B nor C beats A by 0.01 bits.
- **First test:** Linear model plus one centred BGE-M3 bank on Swahili MASSIVE scenario and SIB200, four arms, two random halves; stop if all lie within 0.01 bits of A.
- **Earlier work:** [research/multilingual.md:43](research/multilingual.md#L43) — Pooling translations with centring gained 0.082 bits on BGE-M3 alone with an in-language linear part. Different sentences were never compared with translations, and nothing was run next to the large fused model.
- **Facts checked (confirmed in the files):** proto/ideas_ml.py:62-84 pools only the same row indices in all languages and masks a row's translations in training readings, so the added rows were always translations. The linear part saw only the own language.
- **Needs:** The fused family needs a new loader that mixes languages and groups folds by sentence; reusing the row index as the group is enough.

<a id="experiment-136"></a>
#### 136. Add the BGE-M3 layer-16 tap to the fused model outside English

1 expert · value 3 · chance 40 % · days

- **Why:** Adding 0.5 x layer 16 of BGE-M3 to the single fused family helps outside English, where linear models gained from it, even though it missed the bar in English. A staged design can decide this without building the whole pool at the start.
- **Design:** Extend fusion() in proto/champion.py by a block of 0.5 times BGE-M3 layer 16, centred and scaled inside each fold, with nothing tuned. Fit it on the 43 multilingual tasks where the baseline j_me5l_m3_tap is stored. Only if this passes, freeze a list of about 24 new natively written tasks from separate sources, then extend in the planned stages. Cluster the statistics by source.
- **Success and stop:** Go on only if the 37 non-English tasks gain at least 0.003 bits with at least 25 wins. Final success: at least 0.003 bits better on the new pool with the pre-set stopping limit crossed; stop for futility under 15% chance of success.
- **First test:** Rerun BGE-M3 once on the 43 cached tasks and fit the extended family; drop it if the non-English gain is under 0.003 bits.
- **Earlier work:** [research/idea_notes.md:1229](research/idea_notes.md#L1229) — In English the tap missed its bar in a linear model with all encoders. Outside English it was only tested in linear models, never in the full model with readings (Handover.md:98).
- **Facts checked (partly right):** The quoted gains are right, but the -0.0265 to -0.0319 step mixes the tap with sparse features. Sparse features alone gave +0.0018 (idea_notes.md:1245), so the tap itself is worth about -0.007 in the linear model. It also loses its effect on IFlyTek.
- **Needs:** The layer is not cached for the multilingual tasks: ml_generalization_test.py keeps it in memory only, so BGE-M3 must be rerun on the GPU. Seventy-two new native datasets is weeks of preparation; do not start before the first test passes.

<a id="experiment-137"></a>
#### 137. Split multilingual loss by sentence, category and language on parallel rows

1 expert · value 3 · chance 40 % · hours

- **Why:** In the parallel tasks (MASSIVE, SIB200) labels are copied from the English row, so a category that does not translate cleanly becomes built-in label error. Most of the loss will be shared by the same sentence in all languages (category ambiguity), and Swahili's lack of gain will sit in a few categories, not be spread evenly.
- **Design:** Line up per-row bits of the champion and of 619 on BGE-M3 over the 24 parallel tasks. Split the variance into sentence, language, category, category by language, and remainder, estimating the remainder from refits on resampled training rows because the two stored models share BGE-M3. Rank category-language pairs by excess loss over English. Judge blind the 30 worst Swahili and 30 worst Finnish sentences plus 30 random ones: does the translation still fit the label?
- **Success and stop:** Success: at least half of the explained variance belongs to the shared sentence, and at most 5 categories per dataset hold half of Swahili's excess loss. If category by language is under 5%, conclude that the encoder's general command of Swahili is the problem.
- **First test:** Rank correlation of per-row bits on MASSIVE scenario between English, German and Swahili; stop if it is below 0.2.
- **Earlier work:** [research/idea_notes.md:1389](research/idea_notes.md#L1389) — Only mean bits per language are recorded; ideas 413 and 419 improved Swahili by translation. Nobody split the loss by sentence or category.
- **Facts checked (confirmed in the files):** proto/prep_multiling.py:108-121 copies English labels and row order to all languages, and champion.py:154 stores test probabilities per row. Swahili's zero gain rests on three tasks only: intent gains 0.011 while scenario and SIB200 lose 0.002 and 0.007.
- **Needs:** The stored .npz files are only on the original machine. A Swahili reader may be missing; the local language model on the other machine can back-translate 90 sentences. Check first why SIB200 has 14 classes.

<a id="experiment-138"></a>
#### 138. Shorter character n-grams or subword tokens for Chinese and Japanese text features

1 expert · value 3 · chance 35 % · a day

- **Why:** The shared text features use character 3-5-grams inside whitespace-bounded words, plus whole 'words' split on non-word characters. Chinese and Japanese words are often one or two characters, so the main lexical unit is never a feature. Shorter grams, or the encoder's own subword tokens, should repair the text channel there without harming spaced languages.
- **Design:** Refit lexlr and j_me5l_m3_tap with proto/champion.py on the Chinese and Japanese tasks plus English, German, Finnish and Swahili controls. Arms: present 3-5-grams; character 1-3-grams; 1-2-grams of XLM-RoBERTa subword tokens as one rule for all languages. Change the linear text block and the character readings together, then separately for the winner. Choose the arm on the parallel tasks and score it on the native ones (TNews, IFlyTek, Waimai, JDReview, OnlineShopping, Amazon).
- **Success and stop:** Success: j_me5l_m3_tap at least 0.005 bits better on average over the native and multi-language Chinese and Japanese tasks, and at most 0.002 worse on spaced languages. Kill if the fused gain is under 0.002, whatever lexlr does.
- **First test:** Fit lexlr and j_me5l_m3_tap with the present setting and 1-3-grams on Chinese and Japanese SIB200 and MASSIVE scenario; stop if the fused model gains less than 0.003 bits on average.
- **Earlier work:** [research/idea_notes.md:264](research/idea_notes.md#L264) — Idea 411 put the English 3-5-gram setting unchanged on every script, next to BGE-M3 alone. The n-gram length was never varied anywhere; every script in proto uses (3, 5).
- **Facts checked (confirmed in the files):** proto/family_dump.py:96-97 has character 3-5-grams inside word boundaries and words matched by \w+, so one- and two-character units are lost. In ml_generalization_test.json, BGE-M3 sparse weights added to the fused linear model help all but one of the Chinese topic and intent tasks (SIB200 0.992 to 0.977, IFlyTek 3.234 to 3.212, MASSIVE scenario 0.666 to 0.657) but hurt Japanese scenario (0.689 to 0.706).
- **Needs:** The constants are global, so pass them per arm and write to separate result folders. The pools are already scored, so a new Chinese or Japanese set is needed for any claim.

<a id="experiment-139"></a>
#### 139. Spread of confidence across eight translations of the same row

1 expert · value 2 · chance 65 % · hours

- **Why:** The same MASSIVE and SIB200 row exists in eight languages with the same label and the same split. Differences in the champion's confidence across translations therefore measure how much of it depends on wording rather than meaning. I expect the typical spread to be larger than many between-row differences a user would act on, and pooling the seven non-English predictions to save clearly more than ordinary model averaging.
- **Design:** From stored predictions on the 24 parallel tasks, compute per row the standard deviation over languages of the log-odds of one fixed class. Compare it with the spread over refits on resampled training rows in one language, and with the spread between models on different encoders. Report the gain from averaging 2, 3, 5 and 7 languages against averaging as many same-language refits, with and without Swahili and Arabic. Read the 30 worst rows for translation errors.
- **Success and stop:** Success: the spread across languages is at least 1.5 times the refit spread on all three datasets, and the seven-language average beats an equal-sized same-language average by 0.05 bits. Dead if the ratio is under 1.1.
- **First test:** MASSIVE scenario from stored files: spread over seven languages against the spread between 619 on BGE-M3 and the fused family.
- **Earlier work:** [research/idea_notes.md:261](research/idea_notes.md#L261) — Ideas 405 to 417 pooled the training rows of all languages to lower bits. Nobody compared predictions of the same test row across languages.
- **Facts checked (partly right):** proto/prep_multiling.py:108-121 confirms equal rows, labels and splits, and champion.py:154 stores test probabilities. But the two arms are a weak yardstick: both share the fused family's large encoders, and the evidence puts nearly all weight on that family, so the spread between arms is small by construction and the 1.5 ratio is easy to reach.
- **Needs:** The stored .npz predictions exist only on the original machine, not in git. Replace the two-arm yardstick with models that really differ, for example the 619 mixture on BGE-M3 against the fused family, or refits on resampled training rows.

<a id="experiment-140"></a>
#### 140. Resample the subword segmentation to see whether fragmentation costs bits

1 expert · value 2 · chance 12 % · days

- **Why:** Both multilingual encoders share the XLM-RoBERTa vocabulary, which should cut Swahili verbs at places unrelated to their prefixes and suffixes. If segmentation causes loss, forcing German into equally fine pieces should cost bits, and averaging several alternative segmentations should win some back, most in Swahili and Finnish.
- **Design:** Embed SIB200 and MASSIVE scenario in English, German, Finnish and Swahili with multilingual-e5-large and BGE-M3 under the usual segmentation, sampled segmentation at two strengths, random cuts with the same piece count, and the mean of the usual and four sampled embeddings. Add a control that averages the usual embedding with four word-dropout copies, to separate segmentation from ordinary averaging. Score with the ridge regression of proto/ml_generalization_test.py. Only a passing average goes into j_me5l_m3_tap.
- **Success and stop:** Segmentation is a cause if German loses at least 0.03 bits at Swahili's pieces per word and clearly less under equal random cuts. Useful if the average gains 0.01 bits on Swahili and Finnish inside the fused model; kill if German loses under 0.01 and the average gains nothing.
- **First test:** German and Swahili SIB200 with multilingual-e5-large, usual against sampled against averaged segmentation, ridge regression only.
- **Earlier work:** [research/idea_notes.md:266](research/idea_notes.md#L266) — Idea 415 only correlated pieces per character with the gain from readings over 43 tasks. Segmentation was never changed with the text held fixed.
- **Facts checked (not checkable from the files):** The repository names the shared XLM-RoBERTa tokenizer (multilingual.md:85) and shows Swahili as the weakest language (multilingual.md:24). That Swahili verbs are cut in bad places is not measured anywhere, and no script samples segmentations.
- **Needs:** Sampling needs the SentencePiece model called directly. No rule-based Swahili analyser is in the project; drop the morpheme arm at first and keep the random-cut control. Four extra passes per text are cheap on the graphics card.

<a id="experiment-141"></a>
#### 141. Match class names to unlabelled clusters by optimal transport, in eight languages

1 expert · value 1 · chance 20 % · a day

- **Why:** An optimal transport plan between class-name vectors and clusters of unlabelled text will show which classes attach cleanly, which split and which have no home. Classes that attach badly should cost more bits even at equal training counts. In Swahili, where the champion gains nothing, the plan should drift most from the English one.
- **Design:** On centred multilingual-e5-large and BGE-M3 vectors of MASSIVE scenario and SIB200, cluster training texts without labels and compute an entropic transport plan from class-name vectors. Correlate each class's clean share with the champion's bits per class, after removing training count and distance to the nearest class mean. Controls: 20 name permutations, nearest name without transport, translated names. Also score the plan as a zero-label classifier, which is the only part with a practical use.
- **Success and stop:** Useful if the partial rank correlation is at most -0.2, outside the 95% range of permuted names, with one sign in 6 of 8 languages; transport is justified only if it beats nearest-name accuracy by 3 points. Kill if permuted names do as well.
- **First test:** English and Swahili MASSIVE scenario: zero-label accuracy of transport against nearest name, plus 20 permutations.
- **Earlier work:** [research/synthesis_2026-12-15.md:147](research/synthesis_2026-12-15.md#L147) — Idea 2600 used label names as extra stored examples with 8 rows per class and gained on 34 tasks. No transport plan, no clusters of unlabelled text and no other language were tried.
- **Facts checked (partly right):** Parallel rows, language-mean centring (idea_notes.md:262) and the Swahili result (idea_notes.md:1389) are confirmed. But SIB200 has 14 classes here (champion_multilingual.json:1413), while the published dataset has 7 topics, so its names may contain duplicates; check them first.
- **Needs:** Inspect the label names of SIB200 and drop or merge duplicates. Class masses 'within a factor of two of uniform' do not fit MASSIVE intent, whose 57 classes are very uneven; use scenario first or allow wider masses.

### Rules and language models

<a id="experiment-142"></a>
#### 142. Language model writes small programs or questions as extra features

5 experts · value 4 · chance 25 % · days

- **Why:** Some labels depend on relations inside one text: two states are equal, two amounts add up to more than a limit. Neither similarity nor a word list can express that. A short program proposed by the local 35B model, and kept only if it saves out-of-fold bits, could learn such rules from 150 rows.
- **Design:** Per fold, show the local model up to 40 labelled training rows and ask for up to eight short functions from text to number (extract, compare, count, add); append their standardised outputs to the linear part of j_me5l_m3_tap at a fixed scale. Arms: none, programs, keyword patterns from proto/xp_rules.py, and programs written from shuffled labels. Tasks: the six Diversity tasks without verdict sentences as positive control, about 14 real rule-like legal tasks fixed beforehand, and 10 ordinary tasks to check for harm. Judge the general claim on the 14 real tasks only.
- **Success and stop:** Success: at least 0.10 bits better than none and than patterns on stripped Diversity, and at least 0.005 on the 14 real legal tasks. Killed if the gain on stripped Diversity is under 0.02 or shuffled labels do as well.
- **First test:** Two stripped Diversity tasks with one prompt each: stop if no returned program agrees with the training labels on more than 80 percent of rows after two attempts.
- **Earlier work:** [research/idea_trials.md:213](research/idea_trials.md#L213) — Only a prediction: the keyword-pattern version (ideas 190 and 191) has code but no result directory. Programs that compare or add values, and yes/no questions answered by the model, were never run.
- **Facts checked (partly right):** The Diversity texts do state the verdict ('The parties are diverse', research/analyses.md:157), so removing it is needed to test a rule. With the verdict present the champion already scores 0.02 to 0.10 bits on the five development Diversity tasks (proto/results/champion_dev.json:1212 to 1348), so there is no gain left there.
- **Needs:** Needs a sandbox for generated code and a re-encoding of the stripped texts. Programs must be written per fold, or the rows shown to the model kept out of the evidence. Leave out the question-answering arm at first, because it needs a reply per row.

<a id="experiment-143"></a>
#### 143. Written class definitions as a shrinkage target or as a relay

4 experts · value 4 · chance 20 % · days

- **Why:** With 70 to 129 classes and about ten rows each, class weights are poorly determined, and a contrastive definition ('use this label when..., not when...') carries what the examples cannot. Definitions should help beyond bare label names, mainly for classes with fewer than ten rows.
- **Design:** On MTOPIntent German, IFlyTek, ClincIntent, Banking77, MassiveIntent and ContractProvision, let the local language model write a contrastive definition per class from the training rows of each fold. Embed the definitions with both large encoders and add the text-definition similarity to the logits of j_me5l_m3_tap with one scale per task, zero included, chosen by five-fold evidence. Controls: bare names, definitions shuffled between classes, class means as target. Report classes with fewer than ten rows separately, then confirm on new many-class tasks. Drop the relay reader, since zero-shot reading already lost by 0.555 bits.
- **Success and stop:** Success: at least 0.015 bits better than the present model on average and at least 0.007 better than both bare names and class means. Killed if shuffled definitions reach half of the gain or bare names do as well.
- **First test:** On Banking77 and MTOPIntent German, linear model on multilingual-e5-large, compare real names, shuffled names and zero as the target; stop if real names do not beat shuffled ones by 0.005 bits.
- **Earlier work:** [research/synthesis_2026-12-15.md:147](research/synthesis_2026-12-15.md#L147) — Bare label names stored as examples gained 0.0452 bits at 8 rows per class on 34 development tasks, with a small encoder only. Written definitions were never tried, and the full-data name trials 241 and 242 are listed as not started (research/search_status.md:22).
- **Facts checked (partly right):** Many-class weakness is real: MTOPIntent German +0.048 and IFlyTek +0.041 (research/idea_notes.md:1390). But the champion beats 619 on ClincIntent, Banking77 and MassiveIntent (champion_fresh.json, champion_prior.json), and prep_fresh.py:75 stores str(label), so datasets with integer labels (probably ClincIntent and ContractProvision) lack real names in the cache.
- **Needs:** Recover real label names from the source datasets first. The solver shrinks towards zero, so add the definition similarity as an offset with one fitted scale instead of changing the penalty. Per-row out-of-fold predictions of the champion are not stored (champion.py keeps only sums), so the confused classes need a refit.

<a id="experiment-144"></a>
#### 144. Language model or weak model as second opinion on selected rows

3 experts · value 4 · chance 30 % · hours

- **Why:** The champion's probability cannot flag errors it is sure about, but a weaker model that errs for other reasons might. Sending confident rows on which the two disagree to a person may catch more errors than lowering the confidence threshold by the same number of rows.
- **Design:** Join the stored 150 rows per task of ideas 335 and 336 with the stored champion probabilities on the same development rows. Measure (a) the bits gained by multiplying in the language model's calibrated probabilities with one weight fitted on the other tasks, overall and only on rows where the top two classes are close; (b) whether disagreement by the language model, TF-IDF or plain BGE finds more errors among rows above 0.9 confidence than confidence itself. Also compute how much perfect or 80 percent correct tie-breaking could save. Only if one passes, send new requests for a fresh pool, limited to the champion's shortlist with labelled precedents and a shuffled-label control.
- **Success and stop:** Success: at least 0.004 bits over all rows with leave-one-task-out weights, or at least 30 percent more confident errors caught at two extra reviews per hundred, then repeated on new tasks. Killed if the stored rows show under 0.002 bits and under 10 percent more errors caught.
- **First test:** Combine the stored idea 336 probabilities with the stored champion probabilities on the 150 shared rows per task; if the best weight gains under 0.002 bits, stop without any new request.
- **Earlier work:** [research/synthesis_2026-12-15.md:138](research/synthesis_2026-12-15.md#L138) — The language model with retrieved examples scored 0.7272 calibrated bits against 0.5057, so it lost as a stand-alone classifier. Its use as an added signal, on undecided rows or to find confident errors, was not tested.
- **Facts checked (partly right):** One proposal says idea 336 has no result; it does, for 100 tasks. With examples the model clearly beat the old single-encoder reference on all five development Diversity tasks (for example 0.19 against 0.78 bits, proto/results/xp/336/bge__Diversity5LegalBenchClassification.json), but the present champion scores 0.02 to 0.10 there.
- **Needs:** The per-row outputs are not in git (.gitignore:14), so check that they survive on the main machine. The champion stores no per-row out-of-fold probabilities (champion.py:145), so fit the weight across tasks, leaving one task out, or refit.

<a id="experiment-145"></a>
#### 145. Plant known rules in real texts and grade each model stage

1 expert · value 4 · chance 60 % · a day

- **Why:** The frozen pipeline finds a planted word at once, but not a relation between two slots, such as 'the two states are the same', at any training size up to 1000. If so, the losses on Diversity-type tasks come from what the vectors hold or from the additive form, not from too few labels.
- **Design:** Insert short sentences into 1,200 neutral texts from one cached topic task, with balanced labels set by: one word, a negated word, two names equal or not, an amount against a threshold, order of two events, and exclusive-or of two facts. Train on 100, 300 and 1,000 rows. Score TF-IDF, each encoder, layer 16, readings alone, j_me5l_m3_tap, and an oracle given the true slot values. Shuffled labels are the null. Vary the position and use unseen names in half of the test rows, which also answers the question of idea experiment [147](#experiment-147).
- **Success and stop:** Valid if the single word falls below 0.1 bits, the oracle solves every rule and shuffled labels stay near 1 bit. The hypothesis holds if equality stays above 0.8 bits for the full model at 1,000 rows, and is refuted below 0.5.
- **First test:** One word and name equality only, 300 and 1,000 rows, BGE and multilingual-e5-large with a linear model.
- **Earlier work:** [research/idea_notes.md:986](research/idea_notes.md#L986) — Negation was tested only as a model feature on real tasks and rejected. Planting a known rule in real texts and measuring what each stage can find was not done.
- **Facts checked (partly right):** It explains losses on Diversity-type tasks, but those texts state the verdict (research/analyses.md:157) and the champion scores only 0.02 to 0.10 bits there on split 0 (proto/results/champion_dev.json:1212 to 1348). The question remains good for rules that are not spelled out.
- **Needs:** Small encoding work. Equal and unequal names differ in repeated words, so TF-IDF weights can leak the rule; check the word-feature arm and report it.

<a id="experiment-146"></a>
#### 146. Model-written example texts for classes with almost no rows

1 expert · value 4 · chance 40 % · days

- **Why:** A clinician recognises a first case from the textbook description. Five short texts per rare class, written by the local language model from the label name, may give such a class support from the first day and cut the bits of its rows clearly, though the invented style may put them in the wrong region of the embedding space.
- **Design:** On ClincIntent, Banking77, MassiveIntent, NewsCategory and ContractProvision, cut 20 classes per task to 0, 1 or 3 rows, with three draws. Let the local model write five texts per class from its name, the label list and style samples of other classes. Add them to the memory and the fit of j_me5l_m3_tap with a total weight of 0.5 or 1 real row. Controls: nothing, the name alone, the name embedding with the same weight, and texts written for a wrong label. Report target-class rows, other rows and overall bits.
- **Success and stop:** Success: rows of the target classes improve by at least 0.3 bits against nothing and by 0.1 against the name alone, with other rows no worse than 0.002. Killed if the name alone does as well.
- **First test:** ClincIntent with 20 classes cut to one row and 100 written texts on multilingual-e5-large: stop if the written texts are not nearer to real held-back rows of their own class than to other classes.
- **Earlier work:** [research/synthesis_2026-12-15.md:147](research/synthesis_2026-12-15.md#L147) — Stored label names gained 0.0452 bits at 8 rows per class. Model-written example texts were never tried, nor names at one to three rows per class or with the large encoders.
- **Facts checked (partly right):** The pools drop classes with fewer than 10 sampled rows (proto/prep_nonlegal.py:20), so few classes have three or fewer training rows and most must be cut artificially. The cached names are str(label) (prep_fresh.py:75), probably numbers for ClincIntent and ContractProvision.
- **Needs:** Recover real label names first. Cut classes to one or three rows with several random draws, or the measurement will be too noisy. The leave-one-out code must treat a class's written texts as one group; proto/ideas_x2.py:86 to 123 shows a group version.

<a id="experiment-147"></a>
#### 147. Generated jurisdiction cases: is the rule learned or its vocabulary

1 expert · value 3 · chance 65 % · a day

- **Why:** With the verdict sentences absent, the true rule is 'the two states differ and the amounts exceed 75,000 dollars'. I expect the champion to learn the amount part but not the equality of two states, and to lose most of its advantage when test cases use states and names never seen in training.
- **Design:** Generate Diversity-style cases with balanced labels under four rules: stated verdict, amount above 75,000 dollars, states equal, and both conditions together. Test on the seen vocabulary and on unseen names, states and claim types, with 150, 600 and 2,400 training rows and three seeds. Arms: linear model on BGE, on TF-IDF, 619+e5, j_me5l_m3_tap, and an oracle with the two parsed values. Also score the real Diversity tasks with their verdict sentences removed, and run permuted training labels through the whole pipeline.
- **Success and stop:** The rule counts as learned if j_me5l_m3_tap is below 0.15 bits on unseen vocabulary at 600 rows. Any permuted-label run more than 0.02 bits better than the class prior is a defect to be fixed first.
- **First test:** State equality only, 600 training rows, one seed, 619+e5 and multilingual-e5-large, on seen and unseen states; below 0.15 bits on unseen states ends the hypothesis.
- **Earlier work:** [research/idea_notes.md:1264](research/idea_notes.md#L1264) — Random labels were tested only on 64-dimensional random vectors, to check the backoff prior. No generator of texts with a known rule was run, and no permuted-label test of the whole pipeline.
- **Facts checked (confirmed in the files):** The example texts carry verdict sentences that nearly give the label (research/analyses.md:157 to 169), and the champion reaches 0.02 to 0.10 bits with them (proto/results/champion_dev.json:1212 to 1348). Whether it knows the rule itself is therefore unknown.
- **Needs:** champion.py works only on named cached tasks, so generated tasks must be written in the cache format for all encoders. The threshold rule should use the total amount, as the real tasks do.

<a id="experiment-148"></a>
#### 148. Hide one decisive clause in documents of growing length

1 expert · value 3 · chance 65 % · a day

- **Why:** When a label depends on one short clause in otherwise irrelevant real text, loss should rise steeply with document length for the dense encoders and slowly for word features. It should stay near 1 bit at every length when the label needs the combination of two clauses. This separates failure to see from failure to combine on rule-like tasks.
- **Design:** Take cached contract and case texts cut to 64, 256, 512, 1,024 and 2,048 tokens and insert generated clauses at a random recorded position, with neutral clauses in every document. Rules: a paraphrased clause with unseen test wordings, its negation, and exclusive-or of two clauses. Compare each encoder, TF-IDF, sentence-wise soft OR (idea 701), j_me5l_m3_tap, and an oracle that sees only the clauses, with 300 and 1,000 training rows. Report results by whether the clause was inside the encoder's window.
- **Success and stop:** Informative if, for clauses inside the window, the gap to the clause-only oracle grows by at least 0.2 bits from 64 to 2,048 tokens on two rules. Killed if the champion stays within 0.05 bits of zero for all rules and lengths.
- **First test:** The paraphrase rule and exclusive-or at 64 and 1,024 tokens, 300 rows, BGE-M3 and TF-IDF with a linear model; stop if length makes no difference and exclusive-or is solved.
- **Earlier work:** [research/analyses.md:173](research/analyses.md#L173) — Text length was only correlated with the old model's gain over logistic regression, and no relation was found. No controlled clause was ever hidden in documents of growing length.
- **Facts checked (partly right):** Longer context does help a little: BGE-M3 at 2,048 tokens beats 512 by 0.0015 bits (research/idea_notes.md:1108). But BGE and multilingual-e5-large read only 512 tokens (proto/big_enc_bench.py:113 to 118), so beyond that length the clause is often cut off, not diluted.
- **Needs:** Separate truncation from dilution: record whether the clause lies inside each encoder's window, or test the 512-token encoders only up to 512. Put neutral inserted clauses in every document, or style gives the label away.

<a id="experiment-149"></a>
#### 149. Language model as fallible annotator of unlabelled rows

1 expert · value 2 · chance 12 % · weeks

- **Why:** The language model is poor as a classifier, but its errors are systematic, and 300 to 1000 true labels suffice to learn its confusion matrix. Used on a few thousand unlabelled texts as an annotator of known unreliability, it can add information that raw pseudo-labels cannot. It probably fails where label names say little, and the estimated matrix should tell us so in advance.
- **Design:** Stage 1: on four tasks with real label names, let the model label only training rows with one prompt, learn a smoothed confusion matrix inside each fold, and add the corrected answer to the out-of-fold prediction of j_me5l_m3_tap. Stage 2, only if this helps: label 1,500 spare rows, add them with soft labels and one weight chosen on true labels. Controls: self-training with the model's own soft labels, shuffled answers, and the same number of true labels as the ceiling.
- **Success and stop:** Success: at least 0.02 bits better on average, 6 of 8 tasks better, and at least 0.01 better than self-training. Killed if the gain is under 0.005 or below a tenth of what true labels give.
- **First test:** Stage 1 on four tasks: stop if the corrected answers lower out-of-fold bits by under 0.005 on all four.
- **Earlier work:** [research/idea_notes.md:393](research/idea_notes.md#L393) — Self-training on confident test rows was neutral, and the same language model lost as a zero-shot classifier. Pooling its answers through a learned confusion matrix on new unlabelled rows is untested.
- **Facts checked (partly right):** Spare rows exist for many tasks (proto/results/fresh_pool.json, for example 235,892 PubMed rows), and zero-shot accuracy is 0.57 on average (research/idea_notes.md:427). But the three prompts come from one model, which breaks the independence that this pooling method relies on.
- **Needs:** Three prompts for about 2,500 rows on eight tasks is roughly 60,000 requests on a slow shared machine. Start with one prompt. The champion's per-row out-of-fold probabilities are not stored and must be recomputed.

<a id="experiment-150"></a>
#### 150. Label-blind short gist of long texts as a second view

1 expert · value 2 · chance 8 % · days

- **Why:** A label-blind gist of at most 17 words, written by the local language model, may keep most of the label information of a long text and act as a second view beside the champion, as translation did beside BGE-M3. I expect it probably fails to lower bits, but if it keeps nearly all of them, the gist can replace long highlighted neighbours on screen.
- **Design:** On MedicalAbstracts, FakeNews, SupremeCourtIssue and two more truly long tasks, let the local model write one label-blind gist of at most 17 words per text. Compare j_me5l_m3_tap on the full text, on the gist only, on the first 17 words and on the 17 words with highest TF-IDF weight, plus the full text with an added gist block against the same with the TF-IDF words. Judge the display use separately: does the gist keep nearly all the label information?
- **Success and stop:** As a method: at least 0.01 bits better on average than the full text alone and better than the TF-IDF-word control. As a display: within 0.05 bits of the full text. Killed if the gist alone does not beat the TF-IDF words by 0.02 bits.
- **First test:** MedicalAbstracts with 300 training and 300 test rows: stop if a gist alone does not beat 17 TF-IDF words.
- **Earlier work:** [research/idea_notes.md:473](research/idea_notes.md#L473) — The nearest success is a model-written translation as second view, which gained outside English. No trial with summaries was found; English text perturbations mostly vanished beside several encoders.
- **Facts checked (partly right):** Median lengths are 335 words for BBCNews, 177 for MedicalAbstracts and 5,412 for SupremeCourtIssue, but only 84 for ContractProvision and 108 for Jailbreak (proto/results/fresh_pool.json), so two of the six are not long. BBCNews is already at 0.053 bits, which leaves no room.
- **Needs:** The fresh pool is already scored, so any gain needs new tasks. SupremeCourtIssue would be cut to its first part for the language model, too.

### Scale and cost

<a id="experiment-151"></a>
#### 151. Does the readings' gain and fixed backoff hold at 8000 training rows?

3 experts · value 4 · chance 45 % · days

- **Why:** The backoff mass is a constant while kernel mass grows with the number of stored rows, so its effect fades and hot and cold levels change meaning as data grow. I expect the readings' gain over the linear part to persist to 8000 rows, all family weights to reach 1, and memory in the square distance matrices to be the first thing to break, at a few tens of thousands of rows.
- **Design:** Take 8 to 10 public sources with at least 10,000 labelled rows; proto/results/fresh_pool.json lists many, such as PubMedSentenceRole, NewsCategory, ContractProvision, CustomerSupport and ClincIntent. Fix 2000 test rows and nested training sets of 500, 1000, 2000, 4000 and 8000 rows. Arms: a linear model on the fused features of j_me5l_m3_tap, the full family, and the full family with backoff proportional to rows. Record bits, evidence per penalty setting, seconds and peak memory. Leave the 500-class corner for a later study.
- **Success and stop:** Success: the readings' gain over the same-feature linear model at 8000 rows is known to within 0.005 bits, and scaled backoff is adopted only if it gains at least 0.005 at 4000 rows and above. Recommend the linear part alone for large data if the gain at 8000 rows is below 0.002 bits.
- **First test:** Three tasks at 1000 and 4000 rows with the three arms, plus a peak-memory measurement on random unit vectors at 8000 rows and 77 classes.
- **Earlier work:** [STORY.md:130](STORY.md#L130) — The proposers missed this run: full Banking77 (10,003 labelled rows, a quarter of them held out, 77 classes) with BGE alone, where 16 shared levels beat plain logistic regression by 0.033 bits. It is one task, one encoder and the old selection method. Learning curves otherwise stop at about 750 rows, and I found no recorded result for ideas 202 or 643.
- **Facts checked (partly right):** The backoff is indeed one constant added to the kernel mass (proto/ideas.py:164, value 0.003 at proto/ideas_wave2c.py:33). But the claim that nothing was measured above 750 rows is wrong, see the Banking77 run. proto/prep_extra.py takes only positions 2000 to 8000 of each task and embeds only MiniLM, so it needs extending.
- **Needs:** 10,000 rows with 500 classes in double precision will not fit in 14 GB as written: the readings tensor alone is about 2.6 GB and precond_fit.py holds several copies plus 30 optimiser steps of history. Stop at 8000 rows and about 130 classes, or rewrite in single precision with blocks. Every enlarged task needs new encoding by all encoders.

<a id="experiment-152"></a>
#### 152. One-encoder edition: a single family on BGE-M3 or multilingual-e5-large, with measured cost

1 expert · value 4 · chance 45 % · days

- **Why:** One pass of BGE-M3 at 2048 tokens yields a final vector, a layer-16 tap and learned word weights. With character neighbours and TF-IDF, one family on these should stay within 0.010 bits of the champion on average, with one encoder to install instead of three and one that also handles other languages.
- **Design:** Fit two one-encoder families with the leave-one-out prior on development split 0: (a) BGE-M3 final vector, 0.5 x its layer 16, sparse word weights, TF-IDF, readings on BGE-M3 and characters; (b) the same with multilingual-e5-large and its layer 16, without sparse weights. Controls are j_me5l_m3_tap alone and 619 + e5. Choose one arm on split 0, check it on split 1, then once on a small new pool built as in proto/prep_fresh.py. Measure seconds per 1000 texts at 50, 300 and 2000 words on one processor core and the graphics card, plus memory and download size. Run it together with experiment [154](#experiment-154).
- **Success and stop:** Success: the chosen arm is within 0.010 bits of j_me5l_m3_tap alone on the new pool and better than 619 + e5 there. Kill if it is more than 0.020 bits worse, or no better than 619 + e5.
- **First test:** Fit both arms on 20 development tasks from cached vectors and stop if both are more than 0.020 bits worse than the recorded j_me5l_m3_tap.
- **Earlier work:** [research/idea_notes.md:1197](research/idea_notes.md#L1197) — One-encoder BGE-M3 with its sparse weights was tested only as a linear model, and its layer-16 tap separately (line 1225). One-encoder families with readings (o_me5l, o_bgem3) were fitted without tap or sparse weights, and me5l solo lost 0.0070 to the pair in the mix (line 1123). A complete one-encoder family with tap, and costs from raw text, are new.
- **Facts checked (confirmed in the files):** The cited numbers are right (research/idea_notes.md:1123 and 1176), and Handover.md:97-98 asks for the package and lists the BGE-M3 tap as untested in the full model. The int8 cost of 0.0145 is at research/synthesis_2026-12-15.md:121, for MiniLM only.
- **Needs:** The 'half the cost' mark may be impossible on long texts for the BGE-M3 arm, because BGE-M3 at 2048 tokens is most of the champion's cost there; state cost by text length. A new claim needs a newly built pool.

<a id="experiment-153"></a>
#### 153. Send only uncertain texts to the two large encoders

1 expert · value 4 · chance 35 % · hours

- **Why:** The gain is concentrated in few rows (for the earlier single-encoder model, the best 10 % of rows carried a median 126 % of the saving). So sending only the 40 % of texts on which the cheap model is least sure to multilingual-e5-large and BGE-M3 should keep at least 85 % of the champion's gain and avoid about 60 % of the large-encoder bill.
- **Design:** Use stored per-row probabilities only, no fits. Rank rows by the entropy of 619 + e5 and replace the top 0, 10, 20, 40, 60 and 100 % by j_me5l_m3_tap alone. Controls: random rows, whole tasks chosen by stored cross-validation evidence, and an oracle that knows the per-row gain. Fix one entropy threshold on the development tasks and apply it unchanged to the fresh, non-legal and legal pools. Report bits against the share of large-encoder calls, separately for two classes and more.
- **Success and stop:** Success: with the threshold fixed on development tasks, at most 45 % of fresh rows are sent and at least 85 % of the 0.0470-bit gain is kept, with at least 75 % on the other two pools. Kill if entropy routing keeps less than 15 percentage points more than random routing at the same share.
- **First test:** On the 29 fresh tasks, compare the share of gain kept at 40 % sent by entropy against random, from stored predictions.
- **Earlier work:** [research/idea_trials.md:362](research/idea_trials.md#L362) — This line is only a prediction; I found no measured result for idea 139. It would have switched the cheap readings on or off to gain bits, whereas this idea saves expensive encoder calls and accepts a small loss.
- **Facts checked (partly right):** The 126 % figure is real (research/analyses.md:318) but describes the old single-encoder readings against logistic regression, not the champion against 619 + e5, so the concentration still has to be shown. champion.py:154 does store per-row probabilities for every family.
- **Needs:** The stored predictions exist only on the main machine, not in git (Handover.md:120). All pools were already scored, so the result is exploratory.

<a id="experiment-154"></a>
#### 154. Drop BGE and BGE-M3: multilingual-e5-large with its layer-16 tap only

1 expert · value 4 · chance 35 % · days

- **Why:** Once the layer-16 tap and character readings are present, BGE-base and BGE-M3 will not earn their running cost on short texts, and BGE-M3 will earn it only on long ones. One encoder should stay within 0.010 bits of the three-encoder family on short-text tasks.
- **Design:** Remove parts from j_me5l_m3_tap with the leave-one-out prior: full; without BGE; without BGE-M3; multilingual-e5-large with tap, TF-IDF and character readings only; and that arm plus BGE-M3 only where the median text exceeds 512 tokens. Fit on development split 0 with a small change to the parts list in proto/fusion_tap_family.py, choose there, then check once on split 1 of the fresh pool. Measure encoding seconds per 1000 texts at 20, 200 and 2000 tokens. Merge with experiment [152](#experiment-152), which adds the BGE-M3 one-encoder arm.
- **Success and stop:** Success: an arm loses at most 0.005 bits against the full family on the re-divided fresh pool and cuts measured encoding cost by at least 40 %. Kill if both reduced arms lose more than 0.010 bits; in between, report the price only.
- **First test:** Fit the multilingual-e5-large arm alone on 25 development tasks spread over length and class count; stop if it is more than 0.015 bits worse.
- **Earlier work:** [research/idea_notes.md:1123](research/idea_notes.md#L1123) — Without the tap, multilingual-e5-large without BGE lost 0.0070 ± 0.0029 bits in the mix with 619. Dropping BGE-M3 costs 0.0043 standing alone (0.3988 against 0.3945, lines 1176 and 1178). New here are the family with neither BGE nor BGE-M3 but with the tap, the length rule, and measured cost.
- **Facts checked (confirmed in the files):** The quoted scores match research/idea_notes.md:1123 and 1176-1178, and j_me5l_tap exists as described (proto/fusion_tap_family.py:22, 99-107). They speak against the 0.005 mark, since dropping BGE-M3 alone already uses most of it.
- **Needs:** A re-division of the fresh pool gives new rows but the same tasks, so it is a check and not a new unseen test.

<a id="experiment-155"></a>
#### 155. Shortest definition of the fused family that keeps its score

1 expert · value 4 · chance 35 % · days

- **Why:** The fused family needs about a dozen nouns to define. At least three of its parts (BGE, TF-IDF columns, a reading bank, the penalty grid) can go together with a loss under 0.002 bits, giving a model a newcomer can state in two sentences.
- **Design:** Start from j_me5l_m3_tap alone and remove one concept at a time on development split 0: BGE with its readings, TF-IDF, character readings, readings on all encoders but one, BGE-M3, the tap, and the 24-setting average replaced by one fixed setting. Drop the cheapest, repeat, and stop when the total loss passes 0.002 bits without Diversity. Add a check that no task family loses more than 0.01. Freeze the result, then test it once on split 1 and once on a re-division of the fresh pool. The first round also answers experiment [154](#experiment-154)'s removals.
- **Success and stop:** Success: at least three concepts removed with a mean loss below 0.002 bits and an upper 95 % limit below 0.004 on both checks. Kill if every single removal costs more than 0.002 bits.
- **First test:** The seven single removals on 20 development tasks chosen across families and class counts; stop if the cheapest costs more than 0.004 bits.
- **Earlier work:** [research/idea_notes.md:1176](research/idea_notes.md#L1176) — Two removals are partly known from the additions: dropping BGE-M3 costs 0.0043 bits (0.3988 against 0.3945), and without BGE-M3 the tap is worth 0.0066. Whole families were ablated from the older mixes 617 and 618 (line 776). Removing BGE, TF-IDF, character readings, reading banks or the averaging from the fused family is new.
- **Facts checked (partly right):** The parts list matches proto/fusion_tap_family.py:96-118 and the 0.0025-bit closeness is at research/idea_notes.md:1395-1401. But recorded numbers already show that BGE-M3 cannot go within 0.002 bits, so the three removals must come from the remaining parts.
- **Needs:** Split 1 and the re-divided fresh pool hold known tasks, so they are checks and not a new claim.

<a id="experiment-156"></a>
#### 156. Trace a one-text-at-a-time classifier against recorded predictions, stage by stage

1 expert · value 3 · chance 75 % · hours

- **Why:** A classifier that encodes one text at a time will not reproduce the cached vectors exactly, because the large encoders ran in half precision with batches built from both training and test texts (big_enc_bench.py:31, 52-68). I expect the score to change by less than 0.0005 bits on average, with a few rows moving by more than 0.05 bits, mostly through the sharpest readings.
- **Design:** Take 8 tasks covering short and long texts, 2 to 77 classes and one other language. Re-encode with the recorded recipe, and as a user would: training texts batched as recorded, test texts one at a time in half and in full precision. Put each through the same j_me5l_m3_tap fit. Compare tokens, vectors, centred tap, distances, readings per temperature and final probabilities, and report the first stage that differs. Record model revision, prefix, pooling, length limit and precision for each cache file.
- **Success and stop:** Safe to package if one-at-a-time test encoding is within 0.001 bits on every task, at most 0.5 % of predicted classes change, and the recorded recipe reproduces the vectors to a cosine above 0.9999. More than 0.002 bits on any task means the package must fix precision and batching.
- **First test:** Banking77 with test texts encoded one at a time through multilingual-e5-large and its tap, then the task with the longest texts.
- **Earlier work:** [research/synthesis_2026-12-15.md:121](research/synthesis_2026-12-15.md#L121) — Half precision was measured only for MiniLM as a whole encoder, on both training and test rows. No trial encoded test texts one at a time against recorded training vectors, nor followed the drift through the fused family.
- **Facts checked (confirmed in the files):** Half precision, length-sorted batches over training and test texts together, and the existence-only cache check are at proto/big_enc_bench.py:31, 47-53, 78 and 87. The layer-16 tap is also saved in half precision (proto/midlayer_screen.py:34). Handover.md:97 asks for this check.

<a id="experiment-157"></a>
#### 157. Learn penalty weights across tasks and skip per-task cross-validation

1 expert · value 3 · chance 35 % · a day

- **Why:** The 24 out-of-fold scores per task lie close to a low-dimensional surface that depends mainly on rows, classes and difficulty. A penalty prior learnt from other tasks could therefore replace five-fold fitting of the single fused family within 0.002 bits, and help small tasks when combined with it.
- **Design:** From the stored 24 evidence values of j_me5l_m3_tap on 100 development tasks, compare the task's own evidence weights (A), weights predicted from other task families by rows and classes (B), and the product of both with one strength (C). Leave whole families out. Refit all 24 settings on all rows once per task and save each setting's predictions, so all rules are scored without more fits. Fix the rule on split 0, then test on split 1 and the non-legal and fresh pools. Add one fixed setting for all tasks as a control.
- **Success and stop:** B succeeds if it is at most 0.002 bits worse than A in the mean on every pool and at most 0.05 worse on any task. C succeeds if it is at least 0.002 better on two of three pools. Drop both if B loses more than 0.005 on split 0.
- **First test:** From the stored evidence alone, compute the out-of-fold loss of rule B against the task's own weights with families left out; stop if it exceeds 0.005 bits per row.
- **Earlier work:** [research/synthesis_2026-12-15.md:161](research/synthesis_2026-12-15.md#L161) — The proposer missed this: a prior over penalty settings learnt from the other tasks gave -0.0126 ± 0.0028 against the old reference, against -0.0109 for averaging without it (research/paper.md:601 and 613-615), so about 0.002 of real help. That was the old single-encoder model with a validation quarter. Dropping cross-validation altogether, and today's converged 24-setting model, were not tested.
- **Facts checked (confirmed in the files):** The grid is 8 strengths for the linear part by 3 for the level weights (proto/ideas_wave2c.py:36, proto/sslr.py:53-55), and the files keep the 24 evidence values but only averaged test probabilities (proto/fusion_tap_family.py:136-141). Ideas 25 and 716 lost as stated, but they transferred weights and not penalties.
- **Needs:** The stored evidence files are only on the main machine. Rule B needs one new full-data fit of all 24 settings per task.

<a id="experiment-158"></a>
#### 158. Fit label-free preprocessing once instead of in every fold

1 expert · value 2 · chance 80 % · hours

- **Why:** TF-IDF vocabulary and weights, their principal coordinates, the tap's means and each bank's temperature ladder use no labels, yet are refitted in all five folds and again for the final fit. Computing them once on all training texts should change scores by less than 0.001 bits and make a fold only a row mask, which a usable package needs.
- **Design:** In j_me5l_m3_tap, compute TF-IDF, tap means and temperature ladders once on all training rows; folds then only mask rows and labels. Compare with the present per-fold version on development split 0 and the 30 legal tasks, using the same folds. Add arms that share only one piece at a time if the total differs. Repeat with shuffled labels as a leakage control. Record the time spent in preprocessing and in solving, since the solver may dominate.
- **Success and stop:** Pass: mean difference within 0.001 bits on both pools, no task worse by more than 0.01, and no out-of-fold gain on shuffled labels. Fail if the mean loss exceeds 0.002 bits; the piece responsible stays inside the fold.
- **First test:** Ten tasks, five with the fewest training rows, shared against per-fold preprocessing, reusing stored evidence for the latter.
- **Earlier work:** [research/improvements.md:470](research/improvements.md#L470) — Idea 357 was only listed; I found no result. It is also narrower, since it concerns distances and not TF-IDF, tap means or temperature ladders.
- **Facts checked (confirmed in the files):** Every fold refits TF-IDF (proto/family_dump.py:100-120), the tap's centring (proto/champion.py:77) and the ladder from the fold's own distances (proto/champion.py:68-69). The final fit already uses all training rows, so only the evidence weights can change, as claimed. The line cited for idea 357 is wrong: it is 470, not 478.
- **Needs:** Old out-of-fold evidence can be reused for the present arm, but the final settings must be refitted when the active set of penalty settings changes.

<a id="experiment-159"></a>
#### 159. Replay champion fits without encoder libraries, on processor and graphics card

1 expert · value 1 · chance 80 % · hours

- **Why:** Fitting and scoring from cached arrays executes no encoder library, and two fresh processes on one device give identical stored probabilities. CPU and GPU fits differ in the bits but by far less than 0.002 bits per row. My static reading supports the first part: champion.py reaches sslr, which imports nlupp at top level, and ideas_wave2c reaches ideas_x, but the sentence_transformers imports in both are inside functions.
- **Design:** Run champion.fit with an import hook that raises on encoder libraries, an empty output directory and recorded() disabled. Compare normal, blocked, and blocked in a second process on the same device, then the other device. Use about 10 development tasks across class counts plus 2 with more than 50 classes. Report the largest probability change, the bits change per task and the modules loaded. Keep it as a regression test for the package.
- **Success and stop:** Success: no blocked import is executed, same-device runs agree to 1e-6 in probability, and devices differ by less than 0.0005 bits in the mean and 0.002 on every task. A larger device difference means scores must be recorded per device.
- **First test:** One two-class and one ten-class task, run normally and twice with the import hook active.
- **Earlier work:** [research/idea_notes.md:1291](research/idea_notes.md#L1291) — Champion.py uses the graphics card above two classes, while the earlier recorded family was fitted by fusion_tap_family.py, which sets no device and so ran on the processor. Pool means agreed to about 0.0001 bits, so the device question is largely answered in the mean. A replay with encoder libraries blocked, and exact comparison per row and per task, were not done.
- **Facts checked (confirmed in the files):** The import chain is as described: proto/sslr.py:47 imports nlupp, and the sentence_transformers imports sit inside functions (proto/nlupp.py:41, proto/ideas_x.py:214). Stored LR and lexlr results are indeed read back (proto/champion.py:163-171). 'Nobody has checked' is too strong, see the record.
- **Needs:** Exact equality between two graphics-card runs may need deterministic kernels switched on; use a small tolerance otherwise.

### Encoders and layers

<a id="experiment-160"></a>
#### 160. Which parts of the fused family can be removed without loss?

5 experts · value 5 · chance 60 % · days

- **Why:** The single family j_me5l_m3_tap carries at least one passenger: with multilingual-e5-large and BGE-M3 present, removing BGE-base entirely (linear block and its 16 readings) or the layer-16 tap costs less than 0.002 bits. BGE was shown necessary next to multilingual-e5-large alone, never next to both large encoders.
- **Design:** Give fusion() in champion.py a list of parts and refit penalties in every arm with the leave-one-out prior. On development split 0 test removal of BGE entirely, each linear block alone, each reading bank alone, all embedding banks, and all readings. Then remove all cheap parts together, because two parts can cover for each other. Check that one short model once on split 1, the held-out pools and the other languages, then on a new pool. Report means with and without Diversity and the worst tasks.
- **Success and stop:** Success: a joint removal that saves an encoder or at least three of the nine parts costs under 0.002 bits on split 1, with the upper 95 % limit below 0.004 and no more than 5 % of tasks losing over 0.02 bits. If every single removal costs more than 0.002 bits, the family is recorded as minimal.
- **First test:** Two arms on 33 development tasks: no BGE at all, and no embedding reading banks; stop an arm if it costs more than 0.006 bits.
- **Earlier work:** [research/idea_notes.md:1177](research/idea_notes.md#L1177) — Two of the removal arms already exist as earlier steps on development split 0, under the old prior: without the tap (0.3999 against 0.3965 in the mix) and without BGE-M3 (0.3988 against 0.3945 alone). Removing BGE, any single reading bank, TF-IDF or the final multilingual-e5-large layer was never tried.
- **Facts checked (partly right):** champion.py:76-80 confirms five linear blocks and four banks. The claim that nothing was ever removed overlooks j_me5l_m3 (no tap) and j_me5l_tap (no BGE-M3), both stored for split 0. BGE was shown useful only next to multilingual-e5-large (idea_notes.md:1123).

<a id="experiment-161"></a>
#### 161. Is the layer-16 gain due to depth, or to rescaling and pooling?

9 experts · value 4 · chance 25 % · hours

- **Status:** The confound is confirmed in the code: `proto/champion.py` centres the layer-16 block and only normalises the final layers.
- **Why:** The tap differs from the final layer of multilingual-e5-large in two ingredients, depth and normalization, and only the bundle was ever tested. Layer 16 is centred and then rescaled to unit rows; the final layer is only unit length before centring, so its spread around the mean may be very small under the shared penalty C. I expect depth to keep more than half of the gain, and rescaling to explain a measurable part.
- **Design:** First print the mean squared size of every block after centring. Then run ridge arms on 99 development and 37 non-English tasks: no tap, half-weight layer 16 as now, half-weight final layer treated identically, and the final layer itself centred and rescaled, with and without layer 16. Run them on multilingual-e5-large alone and next to the other encoders. For BGE-M3 add the mean-pooled final layer. Finally fit the fused family with the final-layer copy in place of layer 16 on development split 1.
- **Success and stop:** The depth claim stands if layer 16 beats the best final-layer arm by at least 0.002 bits on development tasks without Diversity and 0.010 bits on the non-English tasks, each with p < 0.05. It must be rewritten if a final-layer arm recovers at least 80 % of the gain on both.
- **First test:** The no-tap, layer-16 and centred final-layer arms for multilingual-e5-large on the 37 non-English tasks; if the copy recovers under 10 % of the recorded 0.0245 bits, the claim is safe for that encoder.
- **Earlier work:** [research/idea_notes.md:1158](research/idea_notes.md#L1158) — Layer 20 with the same centring and scaling gave about half the gain of layer 16 on multilingual-e5-large alone, so depth matters to some extent. The final layer treated the same way was never an arm, nor was the mean-pooled final layer of BGE-M3.
- **Facts checked (confirmed in the files):** internal_tap_bench.py:112-115 only centres the final layer, while line 142 centres and rescales the taps; champion.py:61 and 77 have the same difference. ml_generalization_test.py:41 and 72-74 show that the BGE-M3 tap also changes the pooling from first token to mean.
- **Needs:** The multilingual-e5-large part needs no encoding. The BGE-M3 pooling control needs a new pass, because the mean of its final layer is not stored.

<a id="experiment-162"></a>
#### 162. Replace BGE and BGE-M3 by linear predictions from multilingual-e5-large

4 experts · value 3 · chance 12 % · days

- **Why:** A fixed linear map, learned once on unlabelled development texts, can rebuild from multilingual-e5-large (layers 16 and 24) much of what BGE contributes, but not what BGE-M3 contributes beyond 512 tokens. If so, one encoder can be dropped at prediction time while its cached-array slot is filled by a matrix product.
- **Design:** Fit ridge maps from layers 16 and 24 of multilingual-e5-large to BGE and BGE-M3 on unlabelled development texts, choosing the penalty on held-out task families, and freeze them. Inside j_me5l_m3_tap compare for each encoder: true vectors, predicted vectors, encoder removed, and predictions from a map fitted on shuffled pairs. Evaluate on the non-legal, legal and fresh pools, whose texts the maps never saw, split at 512 tokens.
- **Success and stop:** Success: predicted vectors stay within 0.002 bits of the true ones on all three pools while removal costs at least 0.002 bits on one. Killed if less than a quarter of the removal cost is recovered or the shuffled map does as well.
- **First test:** Removal arms only on the 24 non-legal tasks; an encoder whose removal costs under 0.002 bits needs no map.
- **Earlier work:** [research/idea_notes.md:999](research/idea_notes.md#L999) — Idea 719 used the part of e5-small that BGE cannot predict, with a map fitted per task, and lost. This keeps the predictable part, learns the map on other tasks, and asks whether an encoder can be retired.
- **Facts checked (confirmed in the files):** A single rotation between e5 and BGE matches 99 % of documents at a mean paired cosine of only 0.594, and its use for classification is left open (research/mteb_report.md:128-136). Predicted vectors add nothing outside the span of the source in the linear part, so only distances and penalties can benefit.
- **Needs:** Run it after the removal study (experiment [160](#experiment-160)); if BGE can simply be dropped, no map is needed for it.

<a id="experiment-163"></a>
#### 163. Add neighbour readings on layer 16 of multilingual-e5-large

2 experts · value 3 · chance 20 % · a day

- **Why:** Every encoder in the fused family enters twice, as linear features and as neighbour readings, except layer 16 of multilingual-e5-large, which enters only linearly at half weight. If the layer holds syntax, style and sentiment that the last layer drops, its neighbours should differ too, and a reading bank should gain most on sentiment and outside English.
- **Design:** Extend fusion() with a fifth 16-level bank on layer 16, centred with training means and scaled to unit length. Arms: the present model, the added bank, the layer-16 bank replacing the final-layer bank so the number of weights stays equal, and a control bank on the token maximum of the final layer. Choose on development split 0 and check once on split 1, with the non-English tasks as a secondary look.
- **Success and stop:** Success: at least 0.002 bits better than the present family without Diversity on split 0 and better than the control bank, then the same sign with p < 0.05 on split 1. Killed if the gain on split 0 is below 0.001 bits or no better than the control.
- **First test:** Twenty development tasks (ContractNLI, Diversity, sentiment and a few topics) with the present model, the added bank and the control bank.
- **Earlier work:** [research/idea_notes.md:386](research/idea_notes.md#L386) — Readings on layer 3 of MiniLM replaced those on the last layer: neutral on average, with gains on legal and losses on topic tasks. The note says an extra bank was not tested. This adds a bank from layer 16 of a 24-layer encoder to the fused family.
- **Facts checked (confirmed in the files):** champion.py:76-80 builds banks for BGE, multilingual-e5-large, BGE-M3 and characters only; the tap enters linearly at weight 0.5. ideas.dist assumes unit rows (ideas.py:169-170), and _center_unit_fold subtracts a second mean, so rows must be rescaled first.
- **Needs:** A gain on the present pools is not a claim; it needs a new pool.

<a id="experiment-164"></a>
#### 164. MPNet as third small encoder, retested on the fresh pool

1 expert · value 3 · chance 60 % · hours

- **Why:** MPNet's recorded gain over 619 + e5 (-0.0055 non-legal, -0.0068 on development split 0) was measured with the old prior in both arms. Because the fix itself improved 619 + e5 on non-legal tasks, part of MPNet's gain may have been compensation for the leak. I expect a smaller but real gain of about -0.004.
- **Design:** Embed the 29 fresh tasks with proto/embed_more.py mpnet --ref fresh, then fit j_mpnet alone through enc2_set on the current code into a new folder named after the prior. Compare 619 + e5 + j_mpnet with 619 + e5, reusing the recorded leave-one-out predictions. Second arm: refit j_mpnet on the 24 non-legal tasks for a two-by-two table of prior by MPNet. Report the mean over the 22 sources too.
- **Success and stop:** Success: mean change of -0.002 bits or better on the fresh pool, two-sided sign test below 0.05 and a negative mean over sources. Otherwise remove the experimental variant from Handover.md.
- **First test:** Fit MPNet on the fresh pool directly, since it is cheap; the first ten tasks in alphabetical order show whether the run works, not whether to stop.
- **Earlier work:** [research/mpnet_extension.md:24](research/mpnet_extension.md#L24) — MPNet gained -0.0068 and -0.0055 on the development splits and -0.0055 on non-legal tasks, but only -0.0005 on 30 legal tasks, all under the old prior. The fresh pool and the corrected prior are both new here.
- **Facts checked (confirmed in the files):** The baselines in research/mpnet_extension.md:17-21 (0.4112, 0.6031) equal the constant-prior scores in research/idea_notes.md:1286 and 1303, so the gains do predate the fix. Handover.md:99 confirms that MPNet was never fitted on the fresh pool.
- **Needs:** The fresh pool is scored for other models but never for MPNet; call it a fair check of a choice made earlier, not a fully unseen test. Average the related tasks by source as well.

<a id="experiment-165"></a>
#### 165. Slow components across layer depth instead of a hand-picked layer 16

1 expert · value 3 · chance 45 % · a day

- **Why:** The layer-16 gain is not about layer 16: the mean-pooled state drifts smoothly with depth, and the lowest two or three cosine components over the 25 states hold the same signal without a hand-picked layer. If so, 'the two-thirds law' is a slow band rather than a special place.
- **Design:** One forward pass of multilingual-e5-large storing all 25 mean-pooled states. On top of [BGE; BGE-M3; multilingual-e5-large final layer; TF-IDF], compare at weight 0.5: layer 16, plain mean of all layers, mean of layers 12 to 20, lowest three cosine components, and the same transform after a random reordering of layers. Also plot the gain of every single layer as a tap. Reuse cache_taps in proto/midlayer_screen.py with fit_svd and eval_block on development split 0.
- **Success and stop:** Slow-band account holds if a smooth arm is within 0.002 bits of layer 16 or better and beats the reordered control by 0.002. Killed if layer 16 beats every smooth arm by more than 0.002.
- **First test:** Thirty development tasks with layer 16, the all-layer mean and the mean of layers 12 to 20; stop if layer 16 beats both by over 0.004 bits.
- **Earlier work:** [research/idea_notes.md:1158](research/idea_notes.md#L1158) — Layer 20 gave -0.0039 against -0.0051 for layer 16 on the four-encoder base; layer 12 of BGE-M3 also helped that encoder alone. Single layers were tried one at a time; no mean or transform over all layers was tried.
- **Facts checked (confirmed in the files):** The quoted numbers stand in research/idea_notes.md:1151-1158 and 1229, and neighbouring layers do behave alike. I found no layer mix or cosine transform in the notes or in proto/*.py.
- **Needs:** The seven arms differ by about the noise (standard errors of 0.002 to 0.004 on the linear screen), so a 0.001 equivalence mark cannot be resolved; use paired differences between arms and a wider margin.

<a id="experiment-166"></a>
#### 166. Leave prefix and special tokens out of the layer-16 average

1 expert · value 3 · chance 20 % · hours

- **Why:** The layer-16 tap averages over the start and end tokens and the 'query: ' prefix as well as the text. In a ten-token Swahili command these fixed tokens are a sizeable, length-dependent share of the mean, which centring on training rows cannot remove. Averaging over the text's own tokens should help short texts and leave long ones unchanged.
- **Design:** Cache a second layer-16 mean of multilingual-e5-large that skips the start token, end token and 'query: ' tokens; leave the final embedding alone. Compare: present tap, content-only tap, and present tap plus 1/token count as control. Screen linearly on the 43 multilingual tasks and development split 1, then refit j_me5l_m3_tap through fusion() in proto/champion.py only if the screen passes. Report the change against median token count per task.
- **Success and stop:** Success: at least 0.002 bits better on tasks with median text under 32 tokens, on at least 65% of them, better than the length control and no worse than +0.001 elsewhere. Kill if the short-text change is weaker than -0.001 or the length control does as well.
- **First test:** Linear screen with old against new mask on the 24 parallel tasks (MASSIVE intent, MASSIVE scenario, SIB200 in 8 languages); stop if the mean gain is under 0.002 bits.
- **Earlier work:** [research/idea_notes.md:1146](research/idea_notes.md#L1146) — The layer-16 mean over all tokens was adopted (fixed weight 0.5: -0.0245 bits on 37 non-English tasks, linear models). No trial changed which tokens enter that mean, so only the mask is new.
- **Facts checked (confirmed in the files):** proto/midlayer_screen.py:57-58 and 78-82 average over every unpadded token, including the start and end tokens and 'query: '. The argument from BGE-M3's larger gain is weak: its final embedding uses the first token only (proto/ml_generalization_test.py:41 and 72), so its layer-16 mean also adds a new kind of pooling.
- **Needs:** The multilingual pool is already scored, so a pass is only a lead until confirmed on a new pool.

<a id="experiment-167"></a>
#### 167. Rank new encoders by how they align with the joint model's errors

3 experts · value 2 · chance 35 % · a day

- **Why:** In a block-penalised joint model, the value of admitting a new encoder is governed to first order by how its kernel aligns with the current model's residuals. An out-of-fold version of that score should rank past encoder and tap trials correctly without refitting the joint model, and so price new encoders cheaply.
- **Design:** Compute out-of-fold residuals of the linear joint model on the development tasks. For each candidate block remove what the base predicts linearly, then measure its alignment with the residuals against within-class permutations. Refit about 12 known blocks with eval_block on the same base for the true gains. Add two random projections as null controls, and compare the ranking with standalone bits and with a label-free similarity of the kernels.
- **Success and stop:** Works if the rank correlation with measured gain is at least 0.7 over 10 or more blocks on split 0, repeats on the non-legal pool, and exceeds that of standalone bits by 0.2. Dropped below 0.5 or if a random projection ranks in the top half.
- **First test:** Four blocks with known outcomes plus one random projection on 30 development tasks; the known winners must rank above the known losers and the projection last.
- **Earlier work:** [research/idea_notes.md:1104](research/idea_notes.md#L1104) — Encoders were screened by refitting a ridge model beside the baseline, which works. No screen based on residuals was found; idea 108 used residuals only as readings and was neutral.
- **Facts checked (partly right):** The recorded gains come from different baselines (idea_notes.md:1104-1114, 1151-1159, 1223-1229), so all blocks must be refitted on one base. The saving is small: the ridge bench is itself light, and the new encoder must run over the texts either way.
- **Needs:** The BGE-M3 layer, token-maximum and matching features may need re-extraction, and gte-small and legal-BERT have no recorded gain beside the large encoders.

### Unlabelled data and adaptation

<a id="experiment-168"></a>
#### 168. Cross-fitted low-rank tuning of multilingual-e5-large as extra voter or reading bank

5 experts · value 5 · chance 25 % · days

- **Why:** The frozen encoder is a settled habit, although the project's own small-encoder record argues against it: tuned MiniLM did much better than frozen MiniLM. Adapting only layers 17 to 24 of the large encoder should add errors different from the champion's, and win as a second voter even if it loses alone.
- **Design:** Train rank-8 updates in layers 17 to 24 of multilingual-e5-large with a supervised contrastive loss, 256 tokens, fixed step count. Train five adapters, each on four fifths of the rows; the left-out fifth are queries read against that adapter's own rows, and a sixth adapter on all rows serves the test set. Arms on 24 development tasks: j_me5l_m3_tap alone; its fixed half-and-half vote with the adapted model; the adapted readings as one more bank; the ordinary single-adapter shortcut. Controls: the same vote with a second frozen model, and adapters trained on shuffled labels.
- **Success and stop:** Success: the better of vote and bank, chosen on split 0, beats j_me5l_m3_tap by at least 0.010 bits there and on split 1, wins on at least 16 of 24 tasks, and beats the frozen-vote control by 0.005. Dead if the gain is under 0.003 after the first 6 tasks or no larger than the control's.
- **First test:** Average the existing tuned-MiniLM model half-and-half with the fused family refitted on the same three quarters of rows, against the same vote with frozen MiniLM.
- **Earlier work:** [research/synthesis_2026-12-15.md:120](research/synthesis_2026-12-15.md#L120) — Contrastive tuning took MiniLM with readings from about 0.5845 frozen to 0.5303, but only for the smallest encoder, with a held-out validation quarter and never beside other encoders. A learned metric without cross-fitting lost 0.13 bits, and its note asks for cross-fitting (research/idea_notes.md:185). Nothing was tried on a large encoder or with cross-fitted adapters.
- **Facts checked (confirmed in the files):** The scores match research/synthesis_2026-12-15.md:120 and research/analyses.md:257; proto/xp_finetune.py:92-114 tunes MiniLM once on the stored rows and embeds all rows with it, so its training readings are not honest. Idea 603 warns that out-of-fold training features against full-fit test features can also hurt (+0.0320, research/idea_notes.md:599-602).
- **Needs:** Five-fold penalty evidence on top of cross-fitted adapters would need nested adapters, so fix the penalty or the voting weight beforehand. xp_finetune.py must be extended to a half-precision large encoder with low-rank updates. A final claim needs a new unseen pool.

<a id="experiment-169"></a>
#### 169. Fifty human labels plus machine-labelled texts instead of several hundred labels

1 expert · value 5 · chance 33 % · days

- **Why:** The buyer's largest cost is labelling, not computing. A local 35B model that drafts labels for 500 unlabelled texts, with those labels given their own weight and corrected by 50 human labels, could match a classifier trained on 150 to 300 human labels. It will probably fail on tasks whose labels follow hidden guidelines, but success would cut the price of a first classifier several-fold.
- **Design:** Choose 12 tasks with meaningful label names and at most 26 classes before seeing any language-model score. Compare j_me5l_m3_tap trained on 50, 100, 150, 300 and 500 human labels with the same model trained on 50 human labels plus 500 texts carrying the language model's corrected soft labels, whose single weight is chosen on human rows only. Add an arm where the model first writes a labelling guide from the 50 examples. Controls: the language model alone with guide and 8 nearest examples, and 500 pseudo-labels from the classifier itself. Report human labels saved, using several draws of the 50 labels.
- **Success and stop:** Success: machine labels plus 50 human labels are at least as good as 150 human labels on the mean of 12 tasks and beat the self-labelling control on at least 9 of 12. Kill if the gain over 50 human labels alone is below 0.03 bits, or if the language model used directly beats both machine-label arms.
- **First test:** Four tasks with 200 machine-labelled texts each, against 50 and 150 human labels and against self-labelling; stop if machine labels do not beat self-labelling on at least 3 of 4.
- **Earlier work:** [research/idea_notes.md:431](research/idea_notes.md#L431) — The language model used as the classifier scored 1.06 bits without examples and 0.727 with 8 retrieved examples, against 0.506 for the reference fitted on all labels. It was never used to label texts for training, and never compared with a classifier that has only 50 to 150 labels.
- **Facts checked (confirmed in the files):** The scores and the zero-example accuracy of 0.57 are as quoted (idea_notes.md:427; synthesis_2026-12-15.md:138). ask() in proto/xp_llm.py:30-41 returns class probabilities from one output token for at most 26 classes, with a floor of 0.0001 for options outside the top 20 tokens.
- **Needs:** Around 12,000 to 18,000 requests to a slow, shared machine, so begin with four tasks. With 50 labels a full confusion matrix cannot be estimated for many classes: use a temperature plus a matrix shrunk to the identity. The language model may also know the public datasets, so include some legal or private-style tasks.

<a id="experiment-170"></a>
#### 170. Ten thousand separate unlabelled rows: label spreading and mixture model, priced in labels

2 experts · value 4 · chance 20 % · days

- **Why:** Spreading labels over the neighbour graph gained 0.007 bits with test rows in the graph. If the gain comes from a better picture of the text's shape, a large outside heap of unlabelled rows should give at least as much; if it came from seeing the test rows themselves, it will vanish.
- **Design:** Take 12 fresh sources with at least 12,000 unused rows, remove copies of training and test texts, and embed the rest with the encoders of j_me5l_m3_tap. Add one out-of-fold column to j_me5l_m3_tap, from label spreading, or as a second arm from a Gaussian class model fitted by expectation-maximisation with a tuned weight for unlabelled rows. Arms: training rows only, plus 1,000 or 10,000 rows of the same source, plus 10,000 rows of another task, plus test rows only (declared as such). Run at 100 labels and at all labels with 3 seeds, and convert gains into extra random labels using each task's learning curve.
- **Success and stop:** Success: 10,000 same-source rows beat both the training-only graph and the foreign rows by at least 0.004 bits at all labels, or are worth at least 25 % more labels at 100 labels, on at least 9 of 12 tasks. Kill if the gain is below 0.002 bits at both sizes.
- **First test:** On NewsCategory, FinanceTweetTopic, ContractProvision and MedicalAbstracts, add the column with 10,000 same-source rows to a linear model on the joint features, at 100 labels and at all labels; stop unless at least 3 of 4 improve.
- **Earlier work:** [research/idea_notes.md:373](research/idea_notes.md#L373) — Label spreading with test points in the graph (234) gained 0.007 bits on single small encoders. Self-training (233) and soft labels in the memory (232) gained nothing, and a version without test points (604) was neutral. None used a separate pool of unlabelled rows from the same source, nor the large encoders.
- **Facts checked (partly right):** The old gains and the row counts are right: before duplicate removal, 14 scored fresh sources have at least 12,000 unused rows (proto/results/fresh_pool.json). But proto/ideas_b.py:250-266 is a stand-alone baseline (330); the out-of-fold column meant here is idea 234 in proto/ideas_s4.py:480-508. Also, 234 added nothing on top of several banks (combination 502, +0.0002, idea_trials.md:125).
- **Needs:** Start from the column code in ideas_s4.py and add an inductive step that attaches each test row singly. The fresh pool is already scored, so a win is exploratory until confirmed on new sources.

<a id="experiment-171"></a>
#### 171. Use sister contract tasks' labelled clauses as extra input columns

4 experts · value 3 · chance 17 % · a day

- **Why:** The 31 CUAD tasks were cut from one annotated collection, and each task sees only its own yes/no label. A single clause-type classifier built from the sibling tasks' training rows should tell a task what its negatives are, and lower bits where 'not this clause' is a mixture of known clause types.
- **Design:** For each CUAD task, build one memory from the positive training rows of the other CUAD tasks, labelled by clause type, after deleting near copies (cosine above 0.98) of any target test row. Add the log probability of each clause type as columns with their own scale to the linear part of j_me5l_m3_tap. Controls: clause types shuffled among the same rows, and the same number of columns from unlabelled clusters. Choose on the 23 development tasks and run the 8 others once as a transfer check; try toxicity and sentiment tasks, where label meaning is shared, as a second group.
- **Success and stop:** Success: at least 0.010 bits better than j_me5l_m3_tap on the 23 tasks and at least 0.003 better than both controls. Killed if the gain is under 0.003 bits or shuffled clause types do as well.
- **First test:** Count how many negatives of each target task occur as positives in a sister task, then fit plain logistic regression with and without the columns on 6 tasks.
- **Earlier work:** [research/idea_notes.md:283](research/idea_notes.md#L283) — Idea 134 shared weight directions between tasks of one family and lost 0.077 bits on CUAD; idea 716 (weight covariance) also lost. This one shares labelled rows as extra input columns, which was never run (idea 239 was not started, and its code uses only unlabelled density).
- **Facts checked (partly right):** There are 23 development and 8 held-out CUAD tasks (idea_notes.md:283, champion_prior.json:701-904), many with 50 to 200 training rows. That the negatives of one task are positives of another is not recorded anywhere, and the text cache needed to count it is not in this copy.
- **Needs:** The proposed check by source contract needs a link back to the original CUAD files, because the benchmark stores one text per row. Exact and near copies of target test rows must be removed from the sibling rows in every fold.

<a id="experiment-172"></a>
#### 172. One small encoder trained once to imitate the three large encoders

1 expert · value 3 · chance 10 % · weeks

- **Why:** Much of the large encoders' advantage may be neighbourhood structure that a small model can learn from unlabelled text. An e5-small student taught once, for all tasks, could recover half of the champion's gain at the running cost of the lightweight model. This gives up the frozen-encoder rule once, not once per task.
- **Design:** Train e5-small-v2 once, without labels, to match the in-batch similarities of the cached BGE, multilingual-e5-large, layer-16 and BGE-M3 vectors, plus a linear regression onto them. Use development-pool texts and several hundred thousand public general texts, with all held-out texts removed. Replace e5-small by the student in j_e5 and change nothing else. Controls: the original e5-small, and an e5-small trained equally long on its own similarities. Choose training length on held-out development tasks and test once on a new pool.
- **Success and stop:** Success: 619 + student recovers at least 50 % of the gap between 619 + e5 and j_me5l_m3_tap on a new pool, with sign test p below 0.05. Kill if it recovers under 20 % or the control student does as well.
- **First test:** Train on 20,000 texts from 80 development tasks and compare linear models on [BGE; student; TF-IDF] and [BGE; e5; TF-IDF] on the other 20 tasks; stop if the student recovers under 20 % of the gap to the large encoders.
- **Earlier work:** [research/synthesis_2026-12-15.md:120](research/synthesis_2026-12-15.md#L120) — Earlier encoder training was per task with labels: SetFit MiniLM reached 0.5303 bits and fully fine-tuned MiniLM 0.5727. One label-free training run on legal texts (idea 275, proto/xp_finetune.py:163) is coded, but I found no score for it. Imitating the large encoders once for all tasks was never tried.
- **Facts checked (partly right):** The gap is real: 0.7109 for 619 + e5 against 0.6639 for the champion on the fresh pool (idea_notes.md:1328-1330). That the gap is neighbourhood structure a small model can learn is a guess; Handover.md:81 credits stronger encoders, longer context and the middle layer. The filter in proto/prep_fresh.py catches only exact copies of normalised texts.
- **Needs:** Fits in 14 GB, but gives up the rule of frozen encoders, needs a much larger general text collection than the project's own texts, and needs a new pool of at least 25 sources for the claim. The 0.003-bit gate should be stated as a share of the gap on the same tasks.

<a id="experiment-173"></a>
#### 173. One low-rank adapter trained across tasks, then frozen for all

3 experts · value 2 · chance 8 % · weeks

- **Why:** A single low-rank update of multilingual-e5-large, trained over many tasks so that same-label texts become kernel neighbours, could improve unseen tasks. The arrays would still depend only on one named checkpoint and never on the task being fitted. It will probably fail, because labels rarely share a meaning across tasks, but success would improve every later task at no fitting cost.
- **Design:** Train one rank-8 update of layers 17 to 24 of multilingual-e5-large in episodes over development tasks, weighting task families equally. The loss is that of a small ridge head on frozen BGE, multilingual-e5-large, BGE-M3 and the adapted vector, so only information the frozen encoders miss is rewarded. Swap halves of the families: train on one, test on the other, with j_me5l_m3_tap plus the adapted block. Controls: labels permuted within each task, and a random projection of equal width. Only if the swap test passes, train on all families and test on a new pool.
- **Success and stop:** Success: at least 0.005 bits better than frozen without Diversity over the swapped halves, sign test p below 0.05, and better than the permuted control; then at least 0.002 on a new pool. Kill if the swap test gains under 0.002 bits or the permuted control does as well.
- **First test:** The same episodic loss with an adapter on e5-small beside frozen BGE, e5-small and TF-IDF, leaving out 3 families; stop if the gain there is under 0.003 bits.
- **Earlier work:** [research/idea_notes.md:935](research/idea_notes.md#L935) — Idea 716 transferred linear weight directions between tasks on frozen BGE and lost; idea 134 helped only where label meanings matched (line 283). No encoder was ever trained across tasks with labels: the only shared encoder update was the label-free SimCSE run on MiniLM (proto/xp_finetune.py:163-182).
- **Facts checked (confirmed in the files):** The cited failures are as described (research/idea_notes.md:280-283 and 929-936). About 64 of the 100 development tasks are legal (STORY.md:133), so the worry about learning the development mix is justified.
- **Needs:** A rank-8 update of 8 layers at 256 tokens should fit in 14 GB with small batches. The fresh and non-legal pools were already scored, so they can only screen; the claim needs a newly built pool. More public training tasks would be needed for real variety.

<a id="experiment-174"></a>
#### 174. Linear map from Swahili sentence vectors to English BGE vectors

2 experts · value 2 · chance 6 % · a day

- **Why:** Part of the Swahili deficit may be geometric: the frozen encoders know the meaning but place it badly. A ridge map from the Swahili vectors to the English BGE vectors of parallel sentences would then act as a translator that costs one matrix product. It would give a better space for neighbour readings, although it adds no new information.
- **Design:** Fit a ridge map from the centred Swahili vectors (multilingual-e5-large, its layer 16, BGE-M3) to the English BGE vector of the same sentence. Fit on SIB200 pairs for MASSIVE and the reverse, then with about 50,000 public pairs if the small map shows life. Put the mapped vector in the English BGE slot of fusion() in proto/champion.py, as linear features and as a reading bank. Controls: the map fitted on shuffled pairs, the same procedure for German, and as ceiling the cached BGE vectors of the language-model translations (cache/mteb/ml_trans), which exist for MASSIVE intent and SIB200.
- **Success and stop:** Success: at least 0.02 bits better than the unchanged j_me5l_m3_tap on the mean of the three Swahili tasks, better on all three, and 0.02 better than the shuffled map. Kill if the gain is below 0.005 bits, or if the translation ceiling itself is below 0.02.
- **First test:** On held-out Swahili-English pairs, check whether the mapped vector finds its own English sentence more often than plain multilingual-e5-large cosine search does; stop if not.
- **Earlier work:** [research/idea_notes.md:261](research/idea_notes.md#L261) — Idea 408, removing each language's mean, doubled the gain from pooled memories (-0.040 to -0.082 bits). Ideas 413 and 419 translated the text itself and gained a lot. No linear map learnt from sentence pairs was ever fitted; the rotation in research/mteb_report.md:128 joins two encoders of the same English text.
- **Facts checked (partly right):** Rows are parallel across languages by index (proto/prep_multiling.py:4-8), so the pairs exist, and Swahili showed no gain (idea_notes.md:1389). But MASSIVE intent and scenario are sampled from the same utterances by the same rule (lines 101-113), so there are only about 2,000 MASSIVE and 1,430 SIB200 pairs, and the three Swahili tasks are really two sentence sets.
- **Needs:** The multilingual tasks have already been scored, so a win would need fresh Swahili tasks. A larger set of sentence pairs must be downloaded and must exclude FLORES, on which SIB200 is built.

<a id="experiment-175"></a>
#### 175. Rewrite legal clauses in another style to test reliance on drafting habits

1 expert · value 2 · chance 10 % · weeks

- **Why:** Part of the legal accuracy rests on drafting habits, not substance. Rewriting test clauses in another drafter's rhythm should cost the champion at least 0.05 bits; averaging embeddings of the original and one plain-register rewriting, for training and test rows alike, might recover it and even lower bits on the originals.
- **Design:** On three CUAD, two ContractNLI, one OPP115 and two non-legal tasks, let the local language model rewrite 150 test texts per task in another drafter's rhythm without seeing label or task, and make a light copy-edit as control. Score the stored j_me5l_m3_tap, a linear model on TF-IDF and one on BGE on originals, copy-edits and pastiches, using only pairs that pass a blind check of meaning. Only if style matters, rewrite the training rows too and test averaged embeddings of original and plain-register text against averaging with the copy-edit.
- **Success and stop:** Style dependence is shown if the pastiche costs at least 0.05 bits more than the copy-edit on the legal tasks. Averaging succeeds only if it gains more than 0.005 bits on original test rows and beats copy-edit averaging on at least 6 of 8 tasks; otherwise rewriting is closed.
- **First test:** One CUAD and one ContractNLI task with 150 test rows each, no refit; stop if a person rejects over 10 % of 50 rewritings or the cost over the copy-edit is below 0.01 bits.
- **Earlier work:** [research/idea_notes.md:982](research/idea_notes.md#L982) — Replacing names, dates and amounts gained up to 0.0046 bits on plain BGE, but the gain vanished next to several encoders (Handover.md:77). Paraphrase ideas 189 and 272 were listed and never run. Rewriting the style while keeping the meaning, to test what the model relies on, is new.
- **Facts checked (not checkable from the files):** No record measures how much legal accuracy rests on drafting style; Handover.md:48-50 only says that the middle layer keeps style and syntax. The citations of ideas 189 and 272 (idea_trials.md:341 and :331) and of 707 are right, except that the -0.0046 belongs to the control with fresh indices, not to consistent indices.
- **Needs:** The averaging arm needs every training and test text rewritten in two or more ways by the slow shared language model, plus checking by a person who can judge legal meaning. Run the diagnostic part alone first; it needs only test rows.

### Features and readings

<a id="experiment-176"></a>
#### 176. Character n-gram readings whose vocabulary and weights leave the row out

5 experts · value 4 · chance 15 % · hours

- **Why:** The character TF-IDF vocabulary and document frequencies are fitted on all training rows of a fold, including the row that later reads as a query (proto/family_dump.py:83-93, minimum document frequency 2). An n-gram shared by a training row and just one other row is kept, with the highest weight. For a new text, an n-gram found in only one training row is dropped. Training rows therefore see closer lexical neighbours than test rows do, most in short texts and in languages rich in word forms.
- **Design:** Build one sparse count matrix per fold. For each training row, recompute document frequencies without it, drop n-grams below 2, reweight, renormalize, and use these similarities only for the training side of the character bank. Compare the present code, exact row-out, and minimum document frequency 1 for everyone, inside j_me5l_m3_tap. Choose on development split 0, then check split 1, non-legal and the 37 non-English tasks. The ladder scale must be recomputed from the corrected distances.
- **Success and stop:** Success if row-out is at least 0.002 bits better without Diversity on development and on the non-English tasks, with sign test p < 0.05. Dead if the training-to-held-out gap in median nearest-neighbour distance is under 2 %, or the gain is below 0.002.
- **First test:** No fits: on about 30 tasks, including Swahili and Finnish, compare the median nearest-neighbour character distance of leave-one-out training rows and held-out fold rows, with BGE as control.
- **Earlier work:** [research/idea_notes.md:264](research/idea_notes.md#L264) — The character bank was tried and adopted (ideas 95 and 411), always with a vocabulary fitted on all training rows including the reading row. No test of row-out document frequencies was found.
- **Facts checked (confirmed in the files):** proto/family_dump.py:83-93 fits TfidfVectorizer with min_df=2 on all training rows, and _lex_bank (lines 123-129) removes only the row's own kernel weight. An n-gram shared by a training row and one other row is therefore kept, while one shared by a test row and one training row is dropped.

<a id="experiment-177"></a>
#### 177. Long documents: is the gain from later text, attention or averaging?

2 experts · value 4 · chance 35 % · a day

- **Why:** Most of the gain of 2048 over 512 tokens is mere coverage of unread text, so averaging separately encoded 512-token windows matches it. If long-range attention matters, the full pass must beat those windows, and slow Fourier components along the token axis should then add bits that random token order destroys.
- **Design:** List by text length alone all tasks where at least 20 % of texts exceed 512 tokens. Next to the champion's linear features add in turn: the mean of multilingual-e5-large vectors over up to 16 windows spread across the text; the same number of windows shifted within the first 512 tokens (averaging control); the mean of separate BGE-M3 512-token windows over its 2048 tokens; and BGE-M3 at 8192 tokens. Choose weights by cross-validation and report texts under 512 tokens as a built-in negative control. Leave out the Fourier arms unless attention beats the windows.
- **Success and stop:** Success if spread windows or 8192 tokens beat both the present base and the first-512 averaging control by more than 0.004 bits on the long tasks, with at least 70 % of tasks better. Dead if spread windows are within 0.002 of the averaging control.
- **First test:** SupremeCourtIssue, OneStopEnglish and the five longest legal tasks, linear models only: base, spread windows, and windows from the first 512 tokens.
- **Earlier work:** [research/idea_notes.md:1108](research/idea_notes.md#L1108) — BGE-M3 at 2048 against 512 tokens gave a small gain averaged over mostly short tasks, and BGE tail windows gave -0.007 ± 0.006 on six long tasks (line 894), then failed on split 1 as a general addition. New here: long tasks only, the large encoders in the base, and a control that separates later text from mere averaging.
- **Facts checked (confirmed in the files):** Only 8 development tasks have over 20 % of texts beyond 510 tokens (idea_notes.md:862); SupremeCourtIssue has a median of 5412 words (proto/results/fresh_pool.json:33). multilingual-e5-large reads 512 tokens, BGE-M3 2048.
- **Needs:** embed_windows.py serves BGE with short windows and needs adapting. All long tasks have already been scored, so a gain needs a new pool of long documents before any claim.

<a id="experiment-178"></a>
#### 178. Replace 64 signed neighbour weights by four plain non-negative votes

2 experts · value 4 · chance 30 % · a day

- **Why:** Next to large encoders and a linear part, one temperature per distance with a non-negative weight should cost under 0.003 bits. Then the method can be told in one sentence: a linear score plus a vote of the closest cases, with no 'subtract the blur'.
- **Design:** In j_me5l_m3_tap alone, with the same folds, grid and leave-one-out prior, compare: (A) 64 signed weights as now; (B) 64 non-negative weights; (C) one temperature per bank at 0.17 times its median nearest-neighbour distance with four non-negative weights; (C2) the same four with signs allowed; (D) no readings. Adapt fusion() in proto/champion.py and add a non-negative version to proto/precond_fit.py, checked against arm A when the bound is inactive. Use 100 development tasks, splits 0 and 1, then the fresh and non-legal pools as a check on seen data. In each arm also count rows whose net support contradicts the similarity-weighted vote of the eight nearest rows.
- **Success and stop:** Adopt B or C if its mean cost against A without Diversity is at most +0.003 bits, with the upper 95 % limit below +0.006, on both splits, and at most 5 % of tasks lose over 0.03. Kill a form that costs more than 0.006 on either split.
- **First test:** Arms A, C and D on 20 development tasks of split 0, five of them with 20 or more classes; stop if C loses more than 0.010 bits on average.
- **Earlier work:** [research/synthesis_2026-12-15.md:94](research/synthesis_2026-12-15.md#L94) — With the linear part kept, forbidding negative weights cost 0.0019 bits on BGE alone. Single-spike and pruned-level versions lost 0.0235 and 0.0073 on MiniLM. None was tried inside the four-bank model with large encoders and evidence averaging.
- **Facts checked (partly right):** The +0.0019 is flattered by five Diversity tasks; without them the cost was +0.0085 (research/synthesis_2026-12-15.md:101), and that is the comparison the idea wants to pass. Linear models on nearly the same features score 0.4166 (99 tasks, idea_notes.md:1223) against 0.3945 (100 tasks) for the joint family (line 1178), so dropping all readings will probably not tie.
- **Needs:** The solver needs a non-negative parametrisation. The smoothness penalty is already skipped for blocks under three columns (proto/precond_fit.py:53), so that step is unnecessary; the shrinkage target becomes 1/4 instead of 1/64 and should be noted.

<a id="experiment-179"></a>
#### 179. Keep a finished classifier alive under a different encoder by linear translation

1 expert · value 4 · chance 25 % · a day

- **Why:** A single linear map, learnt once from public unlabelled texts, can translate a new encoder's vectors into the old encoder's space. Existing classifiers and memories would then keep working after a supplier withdraws a model or the training texts have been deleted.
- **Design:** Learn one ridge map from BGE-M3 (512 tokens) to multilingual-e5-large on development-pool texts, with the penalty chosen on held-out development tasks. On the 29 fresh tasks fit logistic regression and a one-encoder readings model on old vectors, freeze them, and predict from translated queries. Compare with the old encoder throughout, full re-encoding, untranslated queries, and one added arm: translating the stored rows as well where the old texts are gone but new-encoder queries keep arriving. Report the linear part and the readings part separately, with and without a temperature fitted on development tasks.
- **Success and stop:** Success if translated queries are within 0.030 bits of full re-encoding on the mean of the fresh tasks, with at most 10 % of tasks losing over 0.10. Dead if the mean loss exceeds 0.080 bits.
- **First test:** Logistic regression on cached vectors for 10 fresh tasks with one map fitted on 20,000 development texts.
- **Earlier work:** [research/mteb_report.md:136](research/mteb_report.md#L136) — The proposer missed this: one rotation between e5-small and BGE, fitted on 42,757 development texts, found the same text in 99 % of cases on 24 non-legal tasks, but with a paired cosine of only about 0.6. Classification through the map was left open, and that is what this idea tests.
- **Facts checked (partly right):** The claim that nothing close was tried is wrong (research/mteb_report.md:128-136). That record supports a usable linear map but also the stated risk: a cosine near 0.6 puts translated queries far from the stored rows compared with nearest-neighbour distances.

<a id="experiment-180"></a>
#### 180. Three or four temperatures per bank instead of sixteen

3 experts · value 3 · chance 45 % · a day

- **Why:** In the fused model, a level profile fixed by two or three numbers per bank predicts as well as sixteen signed weights. On BGE alone a fixed three-level version gained 0.014 over logistic regression where sixteen gained 0.010, though on MiniLM sixteen won (0.034 against 0.021), so the answer with four strong banks is open.
- **Design:** In j_me5l_m3_tap compare 16 levels with three real levels (2, 8, 15), four evenly spaced levels, and 16 levels whose weights are piecewise linear between three knots. Match the prior variance of the summed weight so that only the number of temperatures changes, and note that the BGE bank has a fixed ladder. Fix the design on split 0 and test once on split 1 and on fresh splits of the held-out tasks. Skip dynamic programming unless equal spacing fails; record seconds per fit.
- **Success and stop:** The short ladder replaces the long one if the upper end of the 95% interval of the difference, clustered by source, is below +0.002 bits. Sixteen levels stay if the difference exceeds +0.002 with the interval excluding zero.
- **First test:** 16 against 3 levels on 20 development tasks chosen by name order; stop if three levels lose by more than 0.006 bits.
- **Earlier work:** [research/improvements.md:17](research/improvements.md#L17) — Partial single-encoder results: three levels were better on BGE and worse on MiniLM. The fused, converged four-bank model with a matched penalty was not tested.
- **Facts checked (confirmed in the files):** The quoted figures are correct (improvements.md:16-17, mteb_report.md:45-47), but they come from partial runs with the older penalty. The no-readings arm looks largely answered: a linear model with the same blocks plus e5-small scored 0.4166 over 99 tasks (idea_notes.md:1223) against 0.3945 for the fused family over 100 (idea_notes.md:1178), though the fitting differed.

<a id="experiment-181"></a>
#### 181. Which tasks can be solved without any content words?

1 expert · value 3 · chance 45 % · a day

- **Why:** Several tasks may be solvable from punctuation, casing, length and function words, because classes came from different sources. I expect FakeNews, Clickbait, Jailbreak and PromptInjection to keep at least half their information without any content word, and part of the champion's gain there to be better reading of register, not of meaning.
- **Design:** On the 29 fresh tasks make a skeleton version (function words, punctuation and casing kept, content words replaced by a placeholder) and a content-only version. Fit logistic regression and j_me5l_m3_tap on each, plus logistic regression on 10 plain counts such as length, capitals, digits and line breaks. Report recovered bits as a share of class-frequency bits minus full-text champion bits. Use OneStopEnglish as positive control, ClincIntent and SymptomDiagnosis as negative controls, and a constant-placeholder text of equal length to separate length from style.
- **Success and stop:** The finding stands if at least 5 of 29 tasks recover 50 % or more from the skeleton while both negative controls stay under 25 %. Dead if no task other than OneStopEnglish exceeds 50 %.
- **First test:** Logistic regression on the 10 plain counts on all 29 tasks; if nearly all recover under 10 %, run the skeleton on the four named tasks only.
- **Earlier work:** [research/idea_notes.md:1031](research/idea_notes.md#L1031) — Replacing names and sums, or shuffling words, was tried only as an added feature to lower the bits. No test removed all content words to ask what a score rests on.
- **Facts checked (partly right):** The named tasks are in the fresh pool with champion bits of 0.09 to 0.13 (proto/results/champion_fresh.json), so nearly all their information is recovered. But the TF-IDF features are lower-cased by default (proto/family_dump.py:88) and BGE-base-en is, as far as I know, an uncased model, so casing can reach the model only through the multilingual encoders.
