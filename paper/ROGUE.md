# ROGUE: Resilient Output Generation Using Ensembles

*Shared Attention and Independently Trainable Workers for Distributed Language Modeling*

William Taggart  
Modern and Classical Languages and Literatures, Virginia Tech  
wtaggart@vt.edu  
Technical report · December 11, 2026

## Abstract

ROGUE is a modular language-model research system that separates shared causal context processing from four stateless feed-forward workers and a shared vocabulary decoder. Its purpose is distributed execution, replaceable capacity and tolerance of missing worker responses, rather than maximum inference speed. The implemented model has 98,100,224 unique parameters, a 512-dimensional interface, ten shared transformer blocks and three residual SwiGLU blocks per worker. An initial FineWeb campaign combined shared warm-up with independent worker training; subsequent joint continuations brought nominal cumulative campaign exposure to 21.1 billion tokens. The final continuation uses 40 percent Wikipedia, 40 percent FineWeb-Edu and 20 percent FineWeb. The final pretrained checkpoint achieves WikiText-2 byte-normalized perplexity 2.135 at context 1,024 and stride 512, ARC-Easy accuracy 43.10 percent and BLiMP accuracy 75.53 percent. These constrained measurements coexist with weak open-ended factual generation. Controlled pilots compare aggregation, additional shared attention, replay and explanatory supervised fine-tuning. Full-model explanatory tuning learns a taught photosynthesis explanation across three prompt formats but worsens general-text perplexity; workers-only tuning better retains language modeling but confuses related concepts. The report distinguishes observed capability from proposed worker expansion, documents TLS service boundaries and the native macOS controller, and identifies generalization and resilience measurements still needed.

## Purpose and Research Context

Conventional language models organize most of their computation as a sequence of dependent transformations. ROGUE asks whether some capacity can instead reside in interchangeable parallel workers whose absence reduces available evidence without preventing the next prediction. The intended users are researchers studying modular model construction and distributed inference on unreliable or heterogeneous machines. The immediate deliverable is a controlled research prototype, not a general-purpose assistant or a claim of decentralized consensus. The long-term setting is inference across internet-connected workers; the initial setting is a single-GPU training job followed by separate processes on a university cluster.

The Transformer separates contextual token mixing through attention from position-wise feed-forward transformations [1]. This separation motivates a shared causal backbone that manages sequence state and independent FFNs that transform its output. The Multi-Branch Transformer (MBT) provides a closer architectural precedent: independently parameterized stacks branch between shared initial and final layers [2]. Its tested fusion uses normalized concatenation and projection; more elaborate learned fusion produced little additional benefit in the reported ablation. Its smallest baseline has approximately 0.8B total MoE parameters but only 139M active-body parameters, trained on approximately 27.8B tokens. Its speed results concern an optimized single-H200 implementation. Those findings support investigating branching, not the effectiveness of internet voting or stateless FFN replacement.

Sparse mixture-of-experts research places multiple FFNs behind a learned routing mechanism [3,4]. ROGUE differs by requesting predictions from available branches and combining vocabulary distributions after separate decoding, rather than selecting token-dependent experts and merging their intermediate activations. Deep ensembles motivate combining predictive distributions, although their calibration results do not establish that branches sharing a backbone will be diverse or reliable [5]. Petals demonstrates collaborative language-model execution across independently operated machines [6]. The project investigates a different failure boundary: optional parallel FFN responses rather than a required sequence of remotely hosted transformer blocks.

Branch-Train-Merge (BTM) is a direct precedent for independently expanding an ensemble: its experts are complete language models trained on textual domains, with no shared parameters, and can be added, removed or combined [25]. Its experiments favor domain specialization over random data splits. That finding motivates a specialist-data control for ROGUE, but does not establish that random partitions fail with a frozen shared backbone. Unlike BTM, ROGUE reuses contextual computation and confines each independent worker to a terminal FFN stack.

Branch-Train-MiX first trains complete specialist models independently, then places their feed-forward parameters into MoE layers, averages the remaining parameters and trains token-level routing [26]. It supports the feasibility of independently acquired expertise followed by learned combination, while differing from ROGUE’s fixed shared context and output-probability average. AdapterFusion offers another relevant separation: task-specific adapters are learned before a composition stage, with results on natural-language understanding tasks [27]. It motivates learned fusion as a comparison, not a prediction about autoregressive pretraining quality.

Sparse upcycling initializes additional MoE capacity from a dense checkpoint and continues training [28]. This supports reusing learned weights when expanding capacity, but does not demonstrate indefinite growth behind a frozen 512-dimensional interface. Doubov et al. further find quality improvements from upcycling alongside higher inference costs relative to continued pretraining [29]. Together, these precedents make worker expansion a grounded research question. They do not establish the effectiveness or novelty of ROGUE’s exact combination of shared context, terminal FFN workers, probability averaging and omission tolerance.

The modular boundary also defines a smaller unit of contribution: a participant could train, edit and publish one compatible worker rather than finance an entire language model. Agent-assisted direct weight editing provides a further experimental possibility. Takehi et al. report early weight-space programming experiments using a general-purpose LLM and tensor tools [30]. Their results motivate testing targeted worker repair, while leaving open whether such edits improve a shared-context ensemble.

The research questions are consequently specific. Can a common attention and decoding interface support useful independently trained branches? How does predictive quality change across all nonempty subsets of workers? Can a replacement branch learn compatibility without modifying existing components? What bandwidth and latency are required when only contextual and branch-output vectors cross service boundaries? A slower or less accurate model can still be an informative result if its modularity is demonstrated and its degradation is measured.

## Architecture and Prediction Protocol

### Shared context, independent transformations

Figure 1 shows the implemented inference path. The tokenizer and input embedding feed a causal contextual backbone, not a bidirectional encoder. The implemented backbone uses ten causal attention-plus-FFN blocks internally; “shared attention” identifies where all sequence-dependent computation resides, rather than claiming that every shared layer is attention-only. The manifest distinguishes shared FFNs from worker FFNs: context width is 512, context FFN inner width is 1536, and each of four workers has three residual SwiGLU layers with inner width 2048. An attention-only shared backbone is a separate ablation. The output head is called the decoder service here; it is not necessarily another stack of transformer blocks.

![Implemented inference path. Independent workers receive the same contextual vector. The remote-capable decoder optionally steers each worker output with CAA, applies a common vocabulary head separately, then combines available distributions. The committed token returns to the contextual service; there is no branch-to-branch hidden-state exchange.](figures/architecture.png)

**Figure 1.** Implemented inference path. Independent workers receive the same contextual vector. The remote-capable decoder optionally steers each worker output with CAA, applies a common vocabulary head separately, then combines available distributions. The committed token returns to the contextual service; there is no branch-to-branch hidden-state exchange.

$$
h_t=C_\theta(x_{\leq t}),\quad z_{i,t}=B_{\phi_i}(h_t),\quad p_i(v\mid x_{\leq t})=\mathrm{softmax}\left(W\thinspace \mathrm{Norm}(z_{i,t})/T_i\right)_v.
$$

Here C is the causal contextual backbone, B is a worker branch, W is the vocabulary projection, and T is a positive temperature initially fixed to one. Each branch returns a vector in the decoder interface dimension. All branches use a common vocabulary and tokenizer. Equal vector sizes alone are insufficient: training must align the representations with the shared projection. Temperature calibration on a reserved calibration split is an optional ablation motivated by Guo et al. [7], not evidence that the initial ensemble is calibrated.

Workers contain residual FFN transformations using SwiGLU [8]. They have no attention or persistent per-session KV cache. Different internal widths are possible through learned input and output projections, but the first experiment uses equal branch sizes to isolate the training and failure questions. Architectural width here means parallel computational paths; it does not necessarily mean a larger residual-vector dimension. Exports record depths, widths, embedding tying, vocabulary size, and parameter counts; the current implementation contains 98,100,224 unique parameters. The approximately 100M budget counts unique parameters across the whole system, including embeddings, normalization, all branches, and the decoder.

Each worker block computes two fixed 512-to-2,048 projections, combines their activations through SwiGLU, projects back to 512, and adds a residual connection. Thus an activation expands and contracts within a block; the trained matrices do not change shape during inference. Three such blocks act at each position without looking back independently. The shared backbone already contextualizes that position. Extra worker depth or a larger internal FFN width could increase capacity without changing the 512-dimensional wire interface, but cannot itself add access to earlier tokens. The shared parameter set, including the tied embedding/head and decoder normalization, contains 60,345,344 unique parameters; the four workers contain 37,754,880. All four workers are active in the reported ensemble, so this is not sparse MoE routing.

### Probability averaging and ranked-choice comparison

$$
\bar p_t(v)=\frac{1}{|A_t|}\sum_{i\in A_t}p_i(v\mid x_{\leq t}),\qquad x_{t+1}=\arg\max_v\bar p_t(v).
$$

A is the nonempty set of valid responses received before a deadline. The primary method is equal-weight probability averaging, or soft voting, not ranked-choice voting. With one response it reduces exactly to that branch’s distribution. With no responses the request waits, retries, or returns an explicit unavailable status; the protocol does not invent a prediction. Greedy selection gives a reproducible initial comparison. The desktop generation path also supports temperature and nucleus sampling from the averaged distribution, with a recorded random seed.

The implemented instant-runoff comparison ranks a fixed common candidate set, count first preferences, eliminate the least-supported token, and transfer ballots until a winner remains. Candidate construction, truncation and deterministic tie-breaking must be fixed before evaluation. With four voters and a large vocabulary, ties are an expected complication. Averaging logits is another distinct control: after softmax it yields a normalized geometric rather than arithmetic combination of branch probabilities. No voting rule is assumed to improve quality merely because more workers participate.

The coordinator assigns a session identifier, token position, request identifier, and model/interface version to each query. It accepts at most one finite, dimensionally valid response per registered worker for that position. Late or duplicated responses cannot revise a committed token. The selected token is appended to an ordered session log and supplied to the contextual backbone. Implemented request checks enforce version, position and response-shape compatibility; durable distributed log consensus remains outside the prototype. Predictive voting should not be confused with a fault-tolerant consensus algorithm among replicas of that log.

### Contrastive activation addition before decoding

An optional contrastive activation addition (CAA) module sits between each worker output and the shared decoder normalization and vocabulary head. Rimsky et al. estimate steering directions from mean differences between paired positive and negative activations [23]. ROGUE adapts that procedure to its worker interface; effectiveness reported for Llama 2 does not establish effectiveness for this architecture. The practical reference is AFFECTOR-ARC, whose activation module uses matched-context differences, RMS normalization, signed strength and a relative displacement budget [24]. ROGUE uses a separate direction for each worker rather than assuming that independent workers share identical activation distributions.

Calibration runs a frozen assembled model on matched positive and negative texts. For worker i, the module captures the final-token output for each member of a pair, averages positive-minus-negative differences, and normalizes the resulting direction to unit RMS. A zero direction is rejected. The saved basis records the exact model artifact version, width, injection site, pooling rule, pair count and calibration-file hash. Changing any model component requires recalibration. Calibration examples are separate from behavioral test prompts and the language-model validation set.

$$
v_i=\frac{1}{N}\sum_{j=1}^{N}(z_i(x_j^+)-z_i(x_j^-)),\qquad \hat v_i=v_i/\mathrm{RMS}(v_i).
$$

At each decoding step, the module forms a displacement from the worker vector RMS, the unit-RMS direction and a signed strength alpha. It then caps the displacement RMS at beta times the original vector RMS, where beta is the nonnegative budget, before adding it to the worker output. The decoder independently converts each modified output into probabilities and averages the available distributions. Strength zero bypasses the module exactly. Negative strength reverses the direction. Steering does not modify stored weights, shared contextual activations or KV state; the committed token can influence subsequent context in the normal autoregressive way.

The initial module is stateless, with one calibrated axis per basis and common strength and budget controls across participating workers. Unlike AFFECTOR-ARC, it does not implement a multi-axis emotional geometry, temporal inertia or internal-layer hooks. It runs inside the decoder service after authenticated worker results arrive, so it adds no service hop. Reports record the basis hash, controls and per-worker displacement RMS. The macOS controller supports calibration, steering controls and comparison jobs. Evaluation compares disabled, zero, positive and negative strength, checks the RMS cap and baseline equivalence, and measures held-out behavior and NLL across worker subsets. Behavioral steering remains an experimental hypothesis until measured on trained weights.

## Training Design and Completed Campaigns

The initial campaign used FineWeb. Later joint continuations used a Wikipedia, FineWeb-Edu and FineWeb mixture, as reported below. FineWeb documents filtering and deduplication decisions for broad English web text [9]. Its official sample-10BT configuration is approximately 10B GPT-2-tokenizer tokens and 27.6 GB of downloadable data [12]. A different tokenizer changes the token budget. Preparation pins dataset revisions and records token counts after preprocessing; “10BT” is a source-sample label, not an exact promise about the training stream.

Validation and calibration documents are reserved before assigning training shards. Document-level hashing with a recorded seed provides stable partitions; near-duplicate leakage should be checked where practical. Tokenization and packing must not introduce future-token access or unintended cross-document context. The implemented tokenizer is the pinned GPT-2 tokenizer; GPT-2 model weights are not used. Data manifests record exclusions, licenses, token counts, and document boundaries. Corpus availability does not imply unrestricted rights in every underlying webpage.

![Two-phase data allocation, before held-out reservations and tokenizer-dependent adjustments. The common warm-up gives every branch the same foundation. Subsequent shards are disjoint; overlap in lifetime exposure comes from warm-up. Frozen shared services still execute during independent training.](figures/training.png)

**Figure 2.** Two-phase data allocation, before held-out reservations and tokenizer-dependent adjustments. The common warm-up gives every branch the same foundation. Subsequent shards are disjoint; overlap in lifetime exposure comes from warm-up. Frozen shared services still execute during independent training.

**Table 1.** Nominal initial FineWeb schedule; source tokenization and held-out reservations alter exact counts.

| Phase | Unique tokens | Exposure per branch | Updated components |
| --- | --- | --- | --- |
| Warm-up | 1B | 1B | Shared backbone, all branches, head |
| Independent | 9B total | 2.25B | Assigned branch only |
| Combined | 10B | 3.25B | Phase-dependent |

During warm-up all branches receive the same contextual representations, but begin with independent parameter initializations. The primary loss is the mean next-token cross-entropy of individual branches. Shared gradients are normalized across branches so that adding branches does not silently multiply the shared learning-rate scale. Ordinary teacher forcing supplies the correct prefix during training; deployment conditions on committed generated tokens. An ensemble-loss term is optional and must be compared against the individual-only objective.

$$
\mathcal L=\lambda\frac{1}{K}\sum_{i=1}^{K}-\log p_i(y_t)+(1-\lambda)\left[-\log\left(\frac{1}{K}\sum_{i=1}^{K}p_i(y_t)\right)\right].
$$

K is four, y is the next training token, and the initial setting is lambda = 1. The default warm-up checkpoint is at approximately 1B tokens, with shorter checkpoints evaluated along the way. Freezing is conditional on stable validation loss, nondegenerate branch outputs, and a functioning individual decoder path. If these checks fail, warm-up is extended or the design revised; the actual exposure and cost are reported rather than forcing the nominal schedule.

After warm-up, the contextual backbone, input embeddings, vocabulary projection, and shared normalization parameters are frozen. Each branch trains on its own randomly assigned quarter of the remaining corpus. Independent training is possible because the shared interface no longer changes. The contextual forward pass runs without its backward graph. The frozen decoder still performs input-gradient computation to update the branch; freezing weights does not justify disabling autograd across that decoder. Branch jobs may execute sequentially on one GPU or concurrently on separate devices.

Nominally, each branch encounters 3.25B tokens, including 1B common tokens: about 31 percent overlap in its lifetime exposure. There are approximately 13B branch-token exposures but 10B unique corpus tokens. This distinction prevents treating the design as four separately pretrained 100M models. The 100M prototype is an architectural instrument, and its usefulness still requires an adequate minimum of language quality. Compute-optimal scaling research concerns the allocation of a fixed training budget [10]; it does not supply a universal tokens-per-parameter rule for shared, frozen, independently trained modules.

## Completed Pretraining and Model Status

As of December 11, 2026, the preserved final base checkpoint is the output of the additional 10B-token joint continuation, not an SFT checkpoint. Its manifest version begins d3e140e37670. The nominal lineage is the original 10B FineWeb campaign, a 100M-token mixed-corpus joint pilot, a further 1B joint continuation, and the final 10B joint continuation. The final mix is 40 percent Wikipedia, 40 percent FineWeb-Edu and 20 percent FineWeb. These are cumulative training presentations, not 21.1B unique documents or 21.1B updates to each component. Rounding, packing and source tokenization affect exact counters. Separate SFT and pilot forks are not added to the base lineage.

**Table 2.** Nominal token accounting along the final base-model lineage. B denotes billion token presentations; shared update exposure excludes frozen forward-only use.

| Stage | Campaign B | Per-worker update B | Shared update B |
| --- | --- | --- | --- |
| Initial shared warm-up | 1.0 | 1.0 | 1.0 |
| Initial independent phase | 9.0 | 2.25 | 0 |
| Mixed-corpus joint pilot | 0.1 | 0.1 | 0.1 |
| First joint continuation | 1.0 | 1.0 | 1.0 |
| Final joint continuation | 10.0 | 10.0 | 10.0 |
| Nominal total | 21.1 | 14.35 | 12.1 |

The final continuation updates shared context, all four workers and the decoder together on the same token stream. Workers remain independently parameterized, but this phase does not create domain-specialist workers by assigning different corpora to different branches. The next-token objective is the mean of the four individual worker cross-entropies; deployment averages their probabilities. BF16 training, FP32 scoring, fixed checkpoint identities and preserved predecessor exports separate numerical implementation from claims about learning. CAA is disabled for the reported base-model and SFT comparisons.

On the same fixed 131,072-token test windows per domain, the final 10B continuation reduced Wikipedia perplexity from 26.73 to 21.04, FineWeb-Edu from 35.75 to 29.84, and FineWeb from 46.17 to 41.07. Next-token accuracy rose from 41.53 to 44.40 percent, 36.44 to 38.34 percent, and 34.13 to 35.33 percent respectively. These within-model comparisons are stronger evidence of training progress than cross-model leaderboard placement. The training summary records exactly 10,000,000,000 target presentations over 305,180 optimizer steps and 72.68 hours in the training loop; preparation, checkpoint/evaluation overhead and queue time are additional.

### External evaluation and late-run improvement

The final base checkpoint was evaluated without SFT or CAA using the Tiny-ML leaderboard reference methods [33]. WikiText-2 [34] uses the raw test split, space-joined rows, no added BOS/EOS, and 287,639 scored GPT-2 tokens. Byte-normalized perplexity is exp(total token negative log likelihood divided by scored UTF-8 bytes); it is not token perplexity and does not remove differences in context length or preprocessing. Both 256/256 and 1,024/512 context/stride settings are reported. Overlapping-window evaluation scores each target once with available preceding context.

**Table 3.** Final base-model evaluations. These measure different abilities and do not establish open-ended assistant competence.

| Measure | Setting / denominator | Result |
| --- | --- | --- |
| WikiText-2 byte PPL | Context 256; stride 256 | 2.4477 |
| WikiText-2 token PPL | Context 256; stride 256 | 55.7503 |
| WikiText-2 byte PPL | Context 1,024; stride 512 | 2.1348 |
| WikiText-2 token PPL | Context 1,024; stride 512 | 30.1555 |
| WikiText-2 next-token accuracy | Context 1,024; stride 512 | 38.13% |
| ARC-Easy accuracy | 1,024 correct / 2,376 | 43.10% |
| BLiMP accuracy | 50,602 correct / 67,000 | 75.53% |
| ACI | 5,000 valid items; max length 256 | 51.81 |
| Snapshot efficiency score | 256 / 1,024 WikiText context | 73.69 / 74.53 |

At the earlier +7B checkpoint, the same 1,024/512 WikiText evaluation gave byte perplexity about 2.1573, token perplexity about 31.6091 and next-token accuracy 37.54 percent. At +10B these became 2.1348, 30.1555 and 38.13 percent. ARC-Easy rose from 1,001 to 1,024 correct answers, or 42.13 to 43.10 percent. These measurements support continued language-modeling improvement late in the run, not a statistically established gain in general reasoning. The public tests were inspected repeatedly during development; they are not untouched final tests, and Wikipedia/WikiText overlap has not been audited.

BLiMP [35] compares the summed log probability of grammatical and ungrammatical minimal pairs, using all 67 configurations and a 256-token cap; ties count as incorrect. ARC-Easy [36] uses the leaderboard continuation score log P(question plus choice) minus log P(question), a 256-token cap, no answer-length normalization and deterministic first-choice tie breaking. ACI [38] is an attribution diagnostic using the reference scoring procedure on shared-attention matrices and ensemble language-model loss; it is not question-answer accuracy. Its two components were 51.09 for priority and 52.53 for linkage. An eager-attention evaluation adapter was checked against ordinary inference; no optimizer updates were performed.

### Comparison with other small models

The comparison is a December 11 snapshot of publicly reported Tiny-ML results [33], not a new controlled rerun of the other models. The illustrative peers have 74–125M total parameters. Entries with the board’s manual benchmark-review or automatic outlier flags are excluded, following the project’s preference to avoid benchmark-targeted comparisons. An unflagged entry is not a certification of clean training or independent evaluation. The displayed efficiency score combines BLiMP, ARC-Easy and log-normalized byte perplexity with a capped size bonus; ACI is not included, and the score measures neither GPU efficiency nor energy use.

**Table 4.** Illustrative unflagged small-model entries and ROGUE. BLiMP and ARC are percentages; lower byte PPL is better. Community scores are not protocol-matched.

| Model | M params | BLiMP | ARC | Byte PPL | ACI | Efficiency |
| --- | --- | --- | --- | --- | --- | --- |
| Archaea-74M | 74 | 74.91 | 39.06 | 2.200 | 52.58 | 73.54 |
| KeyLM-75M | 75 | 76.10 | 35.65 | 2.080 | 52.27 | 73.08 |
| Escarda-86M-Base | 85.7 | 71.44 | 38.01 | 2.223 | 52.51 | 71.49 |
| Gros-Michel-90m-Base | 91.1 | 78.35 | 41.50 | 2.070 | 54.51 | 75.36 |
| Gros-Michel-90m-Base-v2 | 95 | 80.20 | 43.18 | 2.080 | 53.90 | 76.43 |
| TinyMoE-100m-2x8-retrained | 99.8 | 66.01 | 33.88 | 2.879 | 51.69 | 66.18 |
| GPT-X2-125M | 125 | 81.28 | 57.07 | 1.860 | 54.53 | 81.41 |
| ROGUE (256 context) | 98.10 | 75.53 | 43.10 | 2.448 | 51.81 | 73.69 |
| ROGUE (1,024 context) | 98.10 | 75.53 | 43.10 | 2.135 | 51.81 | 74.53 |

The same leaderboard reports approximately 1.2B training tokens for Archaea, 18B for KeyLM, 20B for Escarda, 6.5B and 9B for the two Gros-Michel models, and 75B for GPT-X2; a retraining token total is not supplied for the selected TinyMoE entry. ROGUE’s 21.1B is nominal campaign exposure with partly frozen early training, so these labels are not equivalent compute budgets. Tokenizers, corpora, active parameters and context settings also differ. TinyMoE reports roughly 22.5M active parameters despite about 99.8M total, whereas ROGUE executes every available worker.

The Gros-Michel and KeyLM model cards describe length-normalized ARC scoring in their own evaluation reports, unlike ROGUE’s unnormalized leaderboard adapter. The precise WikiText windowing of every submitted row is not established. The table therefore preserves the leaderboard’s reported values rather than merging them with other model-card numbers. ROGUE is competitive with some nearby entries on constrained metrics but trails stronger ones, and it has no official leaderboard submission or rank in this report. Both ROGUE context settings are shown to prevent the longer-context number from being mistaken for a protocol-matched result.

## Pilots, Supervision Audits and Explanatory Tuning

### Frozen context, corpus choice and aggregation

An early matched 16.384M-token continuation compared frozen shared components with joint updates. On its 32,768-token held-out sample, ensemble perplexity was 43.48 before continuation, 43.49 after frozen-context training and 44.04 after joint training. This small pilot did not show an immediate joint-training advantage. It should not be conflated with the later, much longer mixed-corpus continuations. Corpus and instruction-format studies subsequently motivated the 40/40/20 joint mixture and replay-based SFT; the saved final base checkpoint remains distinct from every instruction-tuned derivative.

Aggregation pilots used an earlier selected 512K-answer-token SFT checkpoint. Within one fixed test set of 480 answerable prompts, exact match was 10.42 percent for probability averaging, 10.63 for rank-sum, 10.21 for plurality and 9.79 for instant runoff. A separate top-three-of-four probability experiment on its own test set gave 16.88 versus 17.08 percent for the control. A third study gave 13.54 percent for probability averaging and 13.33 for both logit averaging and calibrated weighting. The tiny differences do not establish a robust improvement. Absolute values across these three studies cannot be compared because their test sets differ; prompt variants are not independent questions.

### Additional shared-attention pilot

A 10M-token pilot compared the original topology with two variants: worker-vector mean followed by an additional shared causal-attention residual and a decoder; and that same additional attention followed by a second application of the workers before decoding. The added attention has a zero-initialized output projection and adds 1,049,088 parameters. Mean-hidden fusion changes the prediction path even when the attention residual initially contributes zero. All arms started from copies of the final base checkpoint and used the same small continuation budget.

**Table 5.** Full WikiText-2 evaluation after the attention pilot, context 1,024 and stride 512. The pilot also changed the training objective, so these are not pure architecture ablations.

| Checkpoint | Byte PPL | Token PPL | Next-token accuracy |
| --- | --- | --- | --- |
| Untouched final base | 2.1348 | 30.1555 | 38.13% |
| Original topology after pilot | 2.1819 | 33.2644 | 37.86% |
| One added attention pass | 2.1748 | 32.7779 | 37.96% |
| Attention plus second worker pass | 2.1942 | 34.1152 | 37.72% |

The one-pass variant narrowly outperformed the pilot control, but all three pilot outputs were worse than the untouched base. Crucially, the pilot optimized ensemble negative log likelihood rather than the earlier mean of individual worker cross-entropies. Consequently, regression cannot be attributed to added attention alone. A longer objective-matched trial would be required before accepting or rejecting recurrent shared attention. The production checkpoint and desktop architecture were not replaced by these pilot variants.

### Instruction-tuning checkpoint and replay comparisons

A repaired matched 512K-answer-token SFT comparison evaluated starts from the beginning, +5B and +10B points of the last continuation. Mean answerable exact match across five final prompt formats was 10.94, 15.52 and 17.50 percent respectively. Development questions selected the +10B starting checkpoint before final evaluation; the wrapper format absent from training scored 14.58 percent for that arm. This supports improved elicitation after additional pretraining, while leaving most questions unanswered or wrong. The selected SFT checkpoint is a derivative of the final base, not a replacement for it.

A subsequent replay comparison held the 512K answer budget and 4.096M replay targets fixed. FineWeb-only replay produced 17.08 percent mean answerable exact match; 40/40/20 Wikipedia/Edu/FineWeb replay produced 16.56 percent on the same reused question set. Mixed replay improved Wikipedia perplexity from 27.21 to 26.07 and Edu from 37.40 to 36.80 relative to the FineWeb-replay arm, while FineWeb changed from 50.51 to 50.71. Thus mixed replay modestly favored retention in its emphasized domains but did not demonstrate an answering advantage. The reused test questions limit confirmatory interpretation.

### Knowledge and supervision before explanatory SFT

Direct generation and candidate ranking tell different stories. In the latest concept audit, both final pretraining and its earlier 512K SFT derivative preferred the correct photosynthesis explanation over three incorrect alternatives under both total and mean token log probability. The SFT derivative nevertheless answered the open question with “the process of photosynthesis.” It correctly supplied the sun as the energy source, carbon dioxide as the input gas, and chlorophyll as the pigment, but incorrectly supplied carbon dioxide for the output gas and stored-energy product. With a passage explicitly giving the explanation, it produced a correct short description. These results show partial associations and passage use, not complete knowledge waiting behind a decoding switch.

The actual preceding SFT dataset had a median target length of three tokens including EOS; 99 percent of targets were no longer than eighteen tokens and the preparation capped them at forty. In the selected 512K-target schedule, 89,758 targets came from science answers, 226,391 from reading answers, 68,267 from arithmetic and 127,584 from abstention. SciQ [37] short correct-answer fields were used rather than extended supporting explanations. Thus a nominal 512K SFT budget did not mean 512K tokens teaching coherent scientific explanations.

### Full-model versus workers-only explanatory SFT

The matched explanatory study starts both arms from the preserved final base checkpoint. Each receives 256,000 answer targets and 2,048,000 FineWeb replay targets over 1,000 steps, with identical examples, order and seed. AdamW uses learning rate 2e-5, betas 0.9/0.95, weight decay 0.1, 100 warm-up steps, cosine decay and gradient clipping at one. Replay weight is 0.5; losses remain the mean per-worker cross-entropy. Training uses BF16 and evaluation FP32. Full-model tuning updates all 98,100,224 parameters. Workers-only updates 37,754,880 parameters; hashes verify that all 73 frozen shared-context and decoder parameter tensors remain unchanged.

Targets combine sixteen authored concept explanations with filtered SciQ training supports. Review of two fixed samples of 32 candidate examples found erroneous and decontextualized text; exclusions and further structural filters were applied before training. This is sample review, not certification of the remaining corpus. The final stream contains 44,436 authored-concept targets and 211,564 SciQ explanation targets. Eight different concepts are reserved for development and eight for final testing using lexical exclusions; historical pretraining exposure is unknown. Final evaluation also rephrases the sixteen taught concepts and includes a wrapper format absent from SFT. Neither final checkpoint is selected using final-test answers.

**Table 6.** Explanatory SFT retention on fixed 131,072-token test windows per domain. These historical text windows are reused, not newly sealed tests. Lower perplexity is better.

| Domain | Base PPL / accuracy | Full-model PPL / accuracy | Workers-only PPL / accuracy |
| --- | --- | --- | --- |
| Wikipedia | 21.04 / 44.40% | 24.10 / 42.97% | 21.41 / 43.95% |
| FineWeb-Edu | 29.84 / 38.34% | 34.60 / 36.97% | 30.99 / 37.67% |
| FineWeb | 41.07 / 35.33% | 46.45 / 34.43% | 41.86 / 35.14% |

Full-model tuning correctly explains photosynthesis in all three tested final prompt formats. In two formats it reproduces the taught explanation: “Photosynthesis uses light energy to turn carbon dioxide and water into sugars. Plants use chlorophyll to absorb light, and oxygen is released as a byproduct.” In the withheld format it adds that other organisms also perform photosynthesis. Workers-only tuning instead assigns the taught respiration explanation to photosynthesis: “Photosynthesis transfers energy from food molecules into ATP,” or produces a content-free description. These observations establish learning of a taught association and transfer across phrasing, not unseen-concept mastery.

The retention tradeoff is substantial: full-model tuning raises general-text perplexity by about 13–16 percent, whereas workers-only raises it by about 1.7–3.9 percent. Full-model responses terminate in all 72 final prompts, versus 87.5 percent for workers-only. Automatic lexical-cue coverage improves much more on taught concepts than held-out ones; it must not be called factual accuracy because an incorrect answer can contain the expected words. Inspection of withheld answers remains discouraging: the full model describes buoyancy using the taught refraction explanation, while other outputs are circular or wrong. The original topology can learn useful explanations, but neither this study nor the aggregate benchmarks establish robust concept association. Broader, carefully reviewed explanatory supervision and retention-constrained adaptation are next research questions, not demonstrated solutions.

## Resilience, Replacement, and Distribution

The initial failure model is omission: workers disconnect, respond slowly, or return detectably malformed messages. Branch dropout is not required for the soft-voting expression to remain defined with one worker. Whether predictions remain useful is measured separately. Optional missing-branch training is an ablation only if it improves the objective under failures. There is no assumption that removing a worker monotonically reduces quality; a poorly calibrated or weak worker could harm the full ensemble.

FFN workers are stateless across tokens and can rejoin using the current request once the correct weights and interface are loaded. The contextual service owns the KV cache. Restarting that service requires replaying the committed prefix or restoring a compatible cache checkpoint. The tokenizer, attention service, output head and session coordinator remain critical dependencies. Their replication and ordered-log failover are future work; the first prototype establishes branch-level resilience, not end-to-end decentralized availability.

A replacement experiment freezes all existing components and trains a fresh branch against the published interface. One replacement retains the original internal width, while a later variant changes width and learns an adapter. Evaluation measures the tokens and compute required to recover individual and ensemble performance. Version compatibility is explicit: old workers are not assumed compatible after the attention backbone or decoder changes. Distribution packages contain a manifest, weights, interface hash, tokenizer hash and training provenance.

### Binary tensors and comparison transport

The implemented service protocol supports binary FP32 vectors and the original JSON comparison mode over mutually authenticated TLS 1.3. Binary messages contain a magic identifier, a bounded JSON metadata header and contiguous little-endian FP32 vector payloads. Width, byte counts, tensor references and finite values are checked before evaluation. Responses match the incoming encoding; the context service selects its outbound encoding explicitly. The CLI defaults to binary while direct Python RPC callers retain the JSON default for compatibility. There is no silent format downgrade, and these changes do not alter in-process training.

A width-512 FP32 vector contains 2,048 bytes. One request and response total 4 KiB per worker; four workers exchange 16 KiB per generated token, plus 8 KiB when their returned vectors are relayed to the separate decoder. These counts exclude metadata, HTTP/TLS framing and decoder control messages. BF16 transport could halve vector payloads but is not implemented. Batch size and the number of transmitted positions multiply payload size. Internet latency remains on each autoregressive step even when bandwidth is modest.

Local tests compared JSON and binary responses from the same loaded workers and decoder. Worker vectors matched exactly, decoder results agreed for all 15 nonempty worker subsets under probability, logit and ranked voting, and generated token sequences matched an in-process reference. Malformed frames, invalid tensor descriptors and size limits were exercised. These CPU fixture tests establish protocol equivalence, not Internet throughput or cross-device numerical identity.

### Artifact distribution through HF and IPFS

Artifacts and live computation have separate paths. HF repositories can identify versioned worker weights, while optional Kubo CLI commands publish and fetch component packages through IPFS [31]. A package contains the model manifest, configuration and selected safetensors files; arbitrary files from the source directory are excluded. Fetching requires an expected model version obtained through a trusted channel, verifies hashes and bounds file sizes before exposing the completed directory. Offline Kubo 0.43.1 tests exercised round trips and rejection of corrupt, oversized and mismatched artifacts; no trained weights were published to public IPFS during validation.

An IPFS content identifier addresses content rather than a running service, and is distinct from the manifest version and raw file hashes [32]. The publisher pins its package locally; continued network availability requires an online provider retaining the content. Downloads alone do not promise permanent cache retention [31]. Live vectors remain on direct TLS connections. Neither an HF repository nor an IPFS identifier proves that a compatible worker is online; the native peer workflow makes that distinction explicit.

The system does not promise confidentiality from activations or robustness to malicious participants. Authenticated identities prevent counting the same registered worker repeatedly but do not solve arbitrary identity creation or poisoned predictions. Tests with deliberately corrupted responses must be reported separately from ordinary omissions. The first network experiments use controlled workers and the authenticated transport profile below; open participation requires a further security design.

## Post-Quantum Inter-Service Communication

### Transport profile and security boundary

Implemented inter-service RPC encrypts and authenticates network traffic with mutual TLS 1.3; in-process training does not introduce network service hops. The optional post-quantum profile requests X25519MLKEM768 hybrid key establishment. ML-KEM is a key-encapsulation mechanism standardized in NIST FIPS 203, used to establish secrets rather than encrypt tensors directly [18]. RFC 10024 describes its TLS hybrid combination [19], and OpenSSL 3.5 documents group support [20]. Support in a library does not prove support through Python’s SSL binding: the tested binding cannot select this group, so the optional required-hybrid mode fails closed. Only the classical TLS 1.3 path is validated here.

Mutual TLS identifies endpoints through a controlled trust store, and service identity allowlists restrict participating roles. Both minimum and maximum TLS versions are set to 1.3. Request version, worker identity, position and vector checks complement transport authentication. The required-hybrid option must not silently downgrade; production deployment would need verification of negotiated groups and the actual RPC runtime. Network proxies must preserve the encrypted connection or terminate it at an explicitly trusted boundary and protect the onward link. Encryption does not conceal activations from the endpoint processing them or establish the honesty of an authorized worker.

### Confidentiality, authentication, and connection lifetime

Hybrid key establishment targets confidentiality against recorded-traffic attacks involving future quantum computation; it does not by itself make endpoint authentication post-quantum. If certificates and handshake signatures use RSA or elliptic-curve algorithms, the initial deployment must be described as hybrid post-quantum key exchange with classical authentication. NIST FIPS 204 defines ML-DSA signatures [21], but deploying them requires a compatible TLS signature, certificate and trust-chain profile. A later authentication experiment will select and verify that entire profile before claiming resistance to active quantum impersonation. Adding an ML-DSA signature to a model file would not upgrade channel authentication.

Persistent connections amortize handshakes across token requests where supported; connection failures trigger reconnection. The implemented server disables session tickets. TLS 1.3 early data has replay limitations [22], and request identifiers, token positions, model versions and duplicate rejection remain application concerns. Broader resumption, credential rotation and revocation behavior require explicit deployment testing. Traffic volume and timing remain visible. The proposed hybrid security profile is not a claim that the current service has post-quantum authentication.

## Evaluation Framework and Remaining Tests

The primary outcomes are held-out next-token negative log-likelihood (NLL), the change in NLL under worker loss, and the ability to replace a branch without changing shared weights. Perplexity is reported with a fixed tokenizer. Greedy sample continuations are illustrative and are not substitutes for these measurements. Because a shared backbone can correlate errors, disagreement is measured alongside quality: pairwise top-token disagreement, distribution divergence, and whether an ensemble improves on its strongest individual branch.

**Table 7.** Core experiments and the claims they test.

| Experiment | Controlled comparison | Primary measurement |
| --- | --- | --- |
| Aggregation | Soft vote, logits, instant runoff | NLL / selection accuracy; latency |
| Availability | All 15 nonempty subsets of 4 workers | Mean and worst-subset NLL by size |
| Training | Frozen-shared vs continued joint updates | Quality at matched measured FLOPs |
| Data overlap | Common warm-up vs fully shared exposure | Diversity and quality per token cost |
| Replacement | New branch; fixed shared interface | Recovery quality and adaptation cost |
| Network | Local, delayed, outage and rejoin traces | Completion rate; p50/p95 latency |
| Transport | Hybrid TLS; identity and downgrade tests | Handshake cost; rejection correctness |

A conventional sequential model near the same total parameter count provides a quality reference. An otherwise identical branched model with continued joint updates isolates the cost of freezing. A full-transformer-branch comparison tests whether independent attention is worth its state and communication requirements. Parameter matching and compute matching are reported separately: a repeated shared output projection consumes FLOPs each time despite being counted once in the parameter total. The first campaign prioritizes the sequential and joint-update controls; more expensive architectural ablations follow only after the prototype is stable.

Availability tests enumerate all 15 nonempty subsets, rather than evaluating only a random surviving worker. Fixed-prefix scoring separates model degradation from the compounding effects of different generated histories. Separate rollout tests measure actual sequence behavior under changing availability. Report document-bootstrap uncertainty intervals and repeat promising configurations across seeds where the budget permits. Calibration uses a split distinct from the final test set; downstream task evaluations, if added, use fixed prompts and disclose overlap checks.

Before running the comparison, set provisional decision thresholds: deterministic protocol correctness; finite predictions for every nonempty subset; successful interruption and restart; and a replacement branch that reaches within 0.1 nat/token of the original branch on the held-out set under a stated adaptation budget. A 0.2 nat/token loss increase relative to the full ensemble is a provisional target for the average two-worker subset, not a literature-derived guarantee. Report full curves and worst cases even if a threshold is met. Failure to meet a quality threshold is a research finding, not evidence that continued token generation alone establishes resilience.

## Scaling Independent Workers

### Capacity, width, and shared constraints

Adding workers expands total model capacity; it does not leave the system at 100M parameters. The implemented shared context contains 60,344,832 parameters, including the tied vocabulary embedding, and decoder normalization adds 512 unique parameters. Each worker contributes 9,438,720. For K workers with unchanged dimensions, the unique parameter count is:

$$
P(K)=60{,}345{,}344+9{,}438{,}720K.
$$

**Table 8.** Worker expansion with the existing shared interface; counts include all unique parameters.

| Workers | Total parameters (millions) |
| --- | --- |
| 4 | 98.100 |
| 8 | 135.855 |
| 16 | 211.365 |
| 32 | 362.384 |
| 64 | 664.423 |

This is capacity distributed across parallel predictions, not additional serial reasoning depth. All workers receive the same contextual vector and cannot consult one another. They may learn complementary mappings or specialized knowledge, but cannot reliably recover distinctions the frozen context mapping has discarded. A width of 512 is therefore a possible shared bottleneck, not a theorem establishing a fixed capability ceiling. Increasing it to 768 or 1024 would be a separate architectural experiment requiring compatible workers and shared retraining, rather than a drop-in worker addition.

Equal probability averaging can dilute specialization. If one worker assigns a candidate probability 0.8 and seven others assign 0.1, the average is 0.1875; whether that token wins still depends on competing tokens. Duplicating an identical worker changes its voting weight but adds no information. More workers can improve coverage or calibration only if their learned predictions combine usefully. Factual accuracy, reasoning-task performance and robustness must be measured separately instead of being collapsed into an undefined intelligence score.

### Incremental growth and controlled comparisons

The proposed growth experiment freezes the shared context and decoder at a recorded checkpoint, initializes additional workers from an existing worker or a fresh initialization control, and trains them on new streams. Existing workers need not change. The current four-worker workflows, service registration, exports and desktop controls would need extension before arbitrary worker counts are supported. CAA bases are tied to the complete model artifact and must be recalibrated after expansion. Replacement compatibility alone does not demonstrate that adding workers improves the ensemble.

Compare 4, 8, 16 and 32 workers, with 64 contingent on earlier results. Within each count, compare random partitions against domain-specialized streams with recorded overlap. Compare equal probability averaging with calibrated weights and a learned router trained on a separate split. Controls spend the same additional token and measured-FLOP budgets on continued training of the original four workers and on a larger jointly trained backbone; parameter-matched and compute-matched comparisons are separate. Report both total and active parameters, since evaluating every available worker is not sparse activation.

Measure held-out NLL, factual and reasoning tasks with fixed prompts, calibration, individual-worker strength, ensemble diversity, latency and quality under worker loss. Keep test documents and near duplicates outside all training and routing-calibration streams. Exhaustive evaluation is practical for four workers but grows as two to the power K minus one; larger experiments use reproducible stratified samples of subsets at each availability level, with uncertainty intervals. The central test is whether quality gains persist at matched resource budgets and whether useful gains survive missing specialists.

## Collaborative Modular Development and Weight-Space Programming

### Workers as independently contributed artifacts

ROGUE could support collaborative development in which contributors improve separate workers against a published, frozen context and decoding interface. Contributions could include domain training, architectural variants with compatible projections, compression, or targeted weight changes. A common evaluation harness would allow components to compete on quality, resource use and marginal ensemble benefit, while users select combinations suited to their workloads. This distributes investment across participants and over time; it does not eliminate total training, evaluation or serving costs. Training the shared backbone remains a substantial common investment, and decentralized contribution does not remove the shared services as availability dependencies.

A worker library would distribute weights together with the exact shared-interface and tokenizer hashes, parent checkpoint, architecture, training provenance, applicable license, evaluation configuration and resource measurements. Candidate versions should be immutable and reproducible, with the original retained for rollback. Compatibility requires behavioral evaluation as well as matching tensor dimensions. Results should distinguish performance of the worker with the shared services from its marginal contribution when combined with other workers. The library and contribution workflow are proposed extensions, not features already implemented by the desktop app.

### Targeted editing and its evidential limits

The current 9,438,720-parameter worker requires approximately 37.8 MB for FP32 weight values, or 18.9 MB if stored in BF16, excluding metadata and runtime memory. The current service loads FP32 parameters. This makes local tensor inspection and artifact exchange manageable, but does not make millions of numerical values suitable for direct inclusion in an agent prompt. An agent would use scripts to examine selected matrices, activation statistics and candidate edits. Workers in a future 1B or 4B system must be sized explicitly: their affordability depends on how parameters are divided, not only on total model size. Evaluation still requires the shared context and decoder, or compatible cached context vectors for fixed-prefix tests; autoregressive rollouts require the shared services.

Takehi et al. report that a targeted edit to Qwen3.5-0.8B reduced reasoning loops and improved task scores, whereas their attempt to improve mathematical reasoning in a non-looping Gemma 3 270M model did not establish a gain [30]. These author-reported blog experiments have not been independently reproduced here. They motivate distinguishing removal of a specific failure from acquisition of a missing capability. Small files and modular boundaries make an experiment easier to isolate; they do not establish that worker weights are readily interpretable or that direct editing can replace pretraining.

### Proposed agent-assisted worker-editing experiment

Start from a trained baseline and freeze the context service, decoder and all workers except one candidate copy. Select a specific measurable failure on a development split, such as repetition or a domain-specific prediction error. Give the agent that worker, an interface specification, tensor-analysis tools and a bounded development-evaluation budget. The direct-edit condition permits explicit tensor modifications and forward evaluations but no gradient-based fitting or training loop. Record the agent version, prompts, tool calls, candidate patches, edited parameter count and norms, and every evaluated candidate, including unsuccessful attempts.

Compare the original worker, direct edits, ordinary worker fine-tuning and CAA under separately reported resource budgets. All methods use the same development examples and a sealed final test split. Record accelerator time, agent inference cost, number of trials, forward evaluations and training tokens; gradient-free editing is not compute-free. CAA bases and strengths are fitted only on development or calibration data, and a basis for an edited artifact is recalibrated if a combined edit-plus-CAA condition is tested. Repeat the comparison across workers and agent runs where feasible, and publish negative outcomes.

Evaluate the edited worker with the shared head, then substitute it into the unchanged ensemble and test all 15 nonempty subsets of the four-worker baseline. Measure target-task success, general held-out NLL, calibration, repetition, factual and reasoning regressions, and inference cost. Use fixed-prefix scoring and separate autoregressive rollouts with identical generation settings. The decisive outcome is whether an improvement survives composition: a stronger individual worker may be diluted by probability averaging or may damage other combinations. A candidate is accepted only against prespecified task and regression criteria on untouched tests; a successful local edit is not evidence of unrestricted capability growth.

## Compute Accounting and Scaling Scenarios

Training starts on one A100 80 GB with all components resident on the device. Separate files and parameter groups preserve modularity without introducing network overhead into every optimization step. BF16, sufficiently large token batches, and an efficient attention implementation are initial engineering choices. FlashAttention shows why memory traffic, rather than operation count alone, affects attention runtime [11]. Performance must be measured independently for warm-up and frozen-interface training.

ARC lists a subsidized allocation of 2,000,000 units per month per PI across subsidized allocations [13]. Its billing table gives 100 SU per A100-hour, 1 per CPU-core-hour and 0.125 per GB of host RAM-hour [14]. Thus one A100 with eight CPU cores and 64 GB host RAM is provisionally 116 SU/hour at ordinary rates. The FAQ also contains older inconsistent examples; actual Slurm billing weights and allocation balance must be checked before submission. Queue limits and other PI workloads are separate from the nominal monthly budget.

ARC identifies A100 80 GB devices on TinkerCliffs [15]. NVIDIA specifies 312 TFLOP/s peak dense BF16 tensor throughput for A100; the 624 figure requires structured sparsity [16]. Neither is an expected end-to-end rate for this small architecture. The following rates are budgeting scenarios, not observed ARC benchmarks. Initial memory planning assumes approximately 1.6–2 GB of conventional mixed-precision state for 100M parameters plus activations, logits, temporary buffers and framework overhead. Microbatching or chunked branch losses control peak logits memory.

Let S denote shared contextual matrix parameters, B the matrix parameters in one branch, and H the vocabulary-head matrix parameters. Neglecting attention score/value products, embeddings as lookups, normalization, losses and recomputation, a matrix-forward pass costs roughly two FLOPs per parameter per token. A trainable matrix needs approximately six including backward; a frozen decoder still needs about four for forward and input gradients. With warm-up tokens D_w and total independent-phase tokens D_i:

$$
C_w\approx6D_w(S+4B+4H),\qquad C_i\approx D_i(2S+6B+4H).
$$

An illustrative allocation S = 40M, B = 10M and H = 20M produces 0.96 exaFLOPs for warm-up and 1.98 for independent training, or 2.94 exaFLOPs total. This sizing example assumes the input embedding is tied to the 20M vocabulary head, so it is not counted twice. The completed architecture must reconcile all matrix and non-matrix parameters in its manifest. It is not a precise application of the usual 6ND rule, since shared matrices are reused and some gradients are omitted. No data-dependent routing or structured sparsity benefit is assumed.

**Table 9.** Conditional arithmetic costs for the 2.94-exaFLOP example, excluding omitted work and operational overhead.

| Effective rate | GPU hours | SUs at 116/hour |
| --- | --- | --- |
| 10 TFLOP/s | 81.7 | 9,473 |
| 25 TFLOP/s | 32.7 | 3,789 |
| 50 TFLOP/s | 16.3 | 1,895 |

The original two-phase campaign was provisionally budgeted at 24–48 single-A100 hours, before full-run measurements. That estimate is not applicable to the later all-joint continuation, whose training loop took 72.68 hours for 10B targets. At the historical 116 SU/hour reservation, 48 running hours would cost 5,568 SUs. These arithmetic scenarios exclude queue time and must be replaced by measured phase-specific throughput, actual resource requests and checkpoint/evaluation overhead when scheduling a future run.

### Observed Single-A100 Throughput

ARC job 9245866 completed on one A100-SXM4-80GB with eight CPU cores and 64 GB host RAM. The 98,100,224-parameter implementation used BF16, sequence length 1024 and accumulation one. Batch sizes 8, 16, 32, 64 and 128 were attempted separately for shared warm-up and worker-only training; batch 128 exhausted memory in both phases. Each successful sweep measured at least 90 seconds after 20 excluded startup steps. Batch 32 then received a five-minute confirmation for each phase. The confirmation measurements are reported below; memory is peak PyTorch allocated memory, not total device use.

**Table 10.** Observed five-minute confirmation runs on one A100 80GB; input-token rates exclude startup and checkpoint/export I/O.

| Phase | Batch | Tokens/s | Allocated GiB |
| --- | --- | --- | --- |
| Shared warm-up | 32 | 38,590 | 33.8 |
| Independent worker 0 | 32 | 227,011 | 25.1 |

Batch 64 yielded only a small speed gain while roughly doubling activation memory, so batch 32 is the recommended throughput starting point for both phases. The allocation lasted 1547 seconds and consumed approximately 49.85 SUs at its observed 116 SU/hour billing weight. Applying the confirmed step rates to 1B shared tokens and 9B total worker tokens gives 18.2 GPU-hours before operational overhead. This assumes sequential worker training at the measured worker-0 rate. The small corpus was reused repeatedly, and these runs do not compare convergence or language quality. Gradient accumulation and the effective optimization batch remain separate experimental choices. A previous short GPU test verified checkpoint interruption and resume; these throughput measurements do not establish full-pretraining quality.

### Conditional larger-model budgets

Larger configurations remain proposals rather than measured implementations. A transparent extrapolation uses the 18.2-hour baseline for 98.1M parameters and 10B training-token presentations, preserving its 10 percent shared and 90 percent independent schedule. Assume approximately proportional shared and worker sizing, unchanged sequence length, runtime proportional to parameters times tokens, and multi-GPU efficiency eta relative to ideal linear speedup. Then, for N unique parameters, D total token presentations and G A100 GPUs:

$$
t(N,D,G,\eta)\approx18.2\thinspace \mathrm{hours}\thinspace \frac{N}{98.1\times10^6}\frac{D}{10^{10}}\frac{1}{G\eta}.
$$

**Table 11.** Illustrative scaling of measured small-model runtime, not benchmark forecasts. Eight-GPU ranges assume 50–80 percent parallel efficiency.

| Parameters / tokens | One A100, days | Eight A100s, days |
| --- | --- | --- |
| 1B / 80B | 61.8 | 9.7–15.5 |
| 4B / 10B | 30.9 | 4.8–7.7 |
| 4B / 80B | 247.4 | 38.7–61.8 |

These figures are scenarios, not confidence intervals. Matrix shapes, attention cost, repeated vocabulary projections, checkpointing, optimizer state, activation recomputation, data loading and communication can change the scaling substantially. The worker-count experiment above does not preserve shared-to-worker proportions and therefore must not use this formula as its cost model. A 4B model trained on 10B tokens is also not quality-equivalent to a 4B/80B run. Compute-optimal dense-model ratios do not determine the best budget for a partly frozen ensemble [10].

At the stated A100 billing rates, eight GPUs plus 64 CPU cores and 512 GB host RAM cost approximately 928 SU/hour [14]. The 1B/80B scenario therefore uses roughly 216,000–345,000 SUs, excluding preparation, evaluation, recovery and other workloads. Queue time affects completion dates even when it is not training time. Actual reservations, QoS limits and billing weights must be checked at submission; a monthly allocation is not a guarantee of immediate simultaneous GPU access.

ARC also lists H200 141 GB and B200 180 GB hardware for larger training workloads [15]. Their peak arithmetic rates do not predict ROGUE throughput. If a measured eight-H200 implementation were 1.5 times faster than the eight-A100 scenario, the 1B/80B arithmetic would become about 6.5–10.3 days; at twice the speed, about 4.8–7.7 days. These conditional multipliers are not observed H200 performance. Benchmark both phases on the intended software stack before selecting hardware or asserting a two-week schedule.

The present trainer is single-GPU. Multi-GPU warm-up requires implemented and tested data or parameter sharding, synchronized updates and restart handling. The independent phase can assign separate workers to separate GPU groups, with no gradient synchronization between workers; a four-worker design does not automatically use eight GPUs efficiently. Parallel training changes global batch and scheduling and must preserve the intended optimization budget. None of these future configurations changes the current one-A100 baseline.

For a future 80B-token study, the FineWeb 100BT sample is a candidate source [12]. Select and pin documents before tokenization, preserve global train/calibration/test separation, and record overlap rather than treating repeated presentations as new data. With four workers and an 8B shared plus 72B independent schedule, each worker receives 18B independent token presentations, or 26B including warm-up, not 80B individually. Corpus selection and preparation at that scale require a separate validated pipeline and storage budget.

## Persistence and Staged Execution

Checkpointing is an implementation requirement. Each checkpoint stores component weights, optimizer and scheduler states, phase and token counts, per-branch data cursors, packing/shuffle state, random states, and any precision-scaler state. Frozen shared versions are referenced by immutable hashes. For future jobs, stage inputs and run in scratch, checkpoint there, and copy complete checkpoints and results back to project storage through the job wrapper. The completed older main continuation used its original storage layout; it was not migrated while running. Retain multiple complete checkpoints and an explicit warm-up boundary checkpoint. A deliberate stop-and-resume test must verify continuation before a long job is submitted.

ARC documents zero billing on preemptable partitions in exchange for cancellation and requeue, and doubled billing for short QoS [17]. A scheduler restart does not restore the training process’s memory. The script must discover and load the latest complete checkpoint, and normal wall-time expiry may require resubmission. The first sustained run should use an ordinary partition; preemptable runs follow only after recovery is validated. No termination-warning interval is assumed.

The original staged implementation progressed through causal-loss and restart checks, short ARC benchmarks, FineWeb training and controlled separate-service inference. Later studies added joint corpus continuation, supervised fine-tuning and diagnostic evaluations. Replacement-worker compatibility, large-scale omission testing, Internet impairment measurements and adversarial participation remain distinct future studies. Successful local fixtures and continued token emission are not substitutes for those measurements.

## Desktop Chat and Completion Workflows

Version 0.2 adds native Chat and Completions workspaces to the macOS controller. Each request packages a model export path, prompt or conversation, output budget, sampling controls and optional CAA settings into a scheduled ARC GPU job. The desktop records the Slurm job identifier, retrieves the atomic result file on demand, and stores conversation turns and request metadata locally for subsequent inspection and JSON export. Generation uses all four workers and arithmetic probability averaging; the existing separate-service experiment remains available for network and worker-loss studies.

Figure 3 shows the Generation: Chat workspace in the native macOS application. Model and sampling controls sit above the conversation editor; the CAA disclosure exposes optional steering settings. The interface prepares a job for review rather than sending an immediate request to a continuously running chat server.

![Generation: Chat in ROGUE 0.2.0 (build 4). The native macOS controller provides model selection, output budget, sampling settings, optional CAA steering, conversation input, job review and history export. The screenshot shows the initial empty conversation, not generated results or evidence of model quality.](figures/chat-workspace.png)

**Figure 3.** Generation: Chat in ROGUE 0.2.0 (build 4). The native macOS controller provides model selection, output budget, sampling settings, optional CAA steering, conversation input, job review and history export. The screenshot shows the initial empty conversation, not generated results or evidence of model quality.

Chat serializes optional system text and alternating user and assistant turns as ordinary text. It is an experimental interaction surface, not evidence that base-model pretraining supplies instruction-following behavior. The entire formatted prefix and reserved reply must fit the context limit; excessive inputs fail with token counts instead of silently truncating history. Temperature zero selects the maximum-probability token. Positive temperature and nucleus filtering support sampled completions with a recorded seed. EOS, the output budget and generated role boundaries delimit replies. Each turn runs in a fresh scheduled process, so this workflow has queue latency and does not stream tokens or maintain a persistent server.

CAA is applied at the same worker-to-decoder boundary as other generation paths. Results record model version, token counts, finish reason, elapsed time, sampling settings and basis identity. SSH protects desktop job submission and result retrieval; in-process generation adds no network service hop. Distributed component traffic continues to use mutually authenticated TLS 1.3. Trained ROGUE checkpoints exist separately on ARC; no model weights are bundled with the desktop application.

### Trusted peer invitations and availability

Build 5 adds Connection: Peers to the native controller. An operator creates a public invitation describing an already deployed worker: a name, HTTPS origin, complete model-manifest version, worker ID and SHA-256 fingerprint of the server leaf certificate. An optional HF repository and exact commit identify artifact provenance separately from the service address. Users import, retain, export and remove these entries. Identical invitations are deduplicated, while conflicting identities at a saved endpoint require explicit removal and replacement. Invitations are not digitally signed and must be exchanged or verified through a trusted channel.

Credential files remain separate. The app stores local paths to a trusted CA certificate and PKCS#12 client identity; the identity password is used in memory and cleared from the input field after checking. Importing an invitation does not trigger networking. A requested availability check uses native macOS networking to send a fresh authenticated health request over TLS 1.3, checks the CA chain, hostname, validity and certificate fingerprint, and requires the expected worker role, ID and model version. Redirects are refused, responses are bounded to 16 KiB and request lifetime is bounded. The interface displays a timestamped result; status resets to unchecked on restart rather than presenting an old success as current availability.

A compiled Swift client was tested against the actual Python worker with isolated development certificates. Tests covered successful mutual authentication, wrong certificate fingerprints, incompatible model versions and worker IDs, unauthorized client identities, incorrect identity passwords and an unreachable endpoint. Invitation persistence and secret-free export were checked separately. These local tests do not establish Internet reachability or inference performance. The native probe enforces TLS 1.3 but does not enforce or certify the optional hybrid post-quantum group described earlier.

### Local shared computation with saved workers

Build 6 connects the saved peer list to Chat and Completions through an explicit Local plus saved peers mode. A separate local Python/PyTorch CPU process loads the tokenizer, context backbone and decoder, while selected remote services supply worker outputs. Local storage needs the configuration, complete manifest and shared component files, but no worker weight files. The selected invitations must name the same complete model version and distinct valid worker IDs. The original scheduled ARC GPU workflow remains a separate selectable mode; no automatic fallback changes the execution location.

For each generated token, requests to selected workers run concurrently over mutually authenticated TLS 1.3 with pinned server certificates. Pins are checked before sending requests on new connections; worker health and response identities, version, position and vector shape are validated. CAA and probability averaging remain local, followed by greedy or temperature/nucleus sampling. Workers that fail are omitted for that step and retried at the next; no valid responses produce a failed request rather than an invented token. Result traces record actual participants and failures. KV state stays local and is rebuilt from the conversation for each request.

The native app supplies local runtime/model paths, worker selection, per-run identity passwords and binary/JSON transport controls. Passwords pass through a stdin pipe rather than process arguments or persisted history. PKCS#12 identities are converted using encrypted temporary key files in a private directory and removed after SSL context loading. Completed results enter history automatically, with cancellation and interrupted-request handling. The app does not bundle Python, pretrained weights or a persistent local inference server, and responses are returned on completion rather than streamed.

Tiny synthetic-model CPU tests established token/text agreement with all-in-process inference for both interaction modes, both transport encodings, greedy and seeded sampled generation, and CAA. Tests also exercised worker loss, pin/version failures and credential rejection. A native Swift harness ran the actual Python helper against worker services and verified conversation updates, history persistence, password exclusion and cancellation. Sampling is seeded after component loading to make the random sequence independent of construction order; this can change sampled outputs relative to earlier builds. These checks do not establish trained-model quality, Internet latency or cross-hardware identity.

Reachable addresses or a private network remain necessary. Automatic NAT traversal, relays, public discovery, reputation and adversarial-result validation are future work. Health and certificate checks establish neither worker quality nor confidentiality from a worker operator. Local generation enforces ordinary TLS 1.3 and does not certify the optional hybrid post-quantum profile. Training remains in-process on ARC and is unaffected by this inference path.

## Contributions and Remaining Limits

The contribution sought is an evaluated separation between stateful context and replaceable predictive workers. Deliverables include code, configuration and data manifests, checkpoints, interface specifications, fault traces, and quality-versus-availability results. Public release depends on applicable terms. The completed training and inference pilots establish executable mechanisms and measured small-model behavior; they do not establish reliable Internet-scale operation or useful quality under arbitrary worker loss.

Shared context and correlated FFNs may yield little complementarity. Early freezing may constrain every branch, while voting may dilute specialist knowledge. The measured model does not yet provide reliable general-purpose assistant behavior. Scaling should follow evidence of replacement compatibility and graceful quality degradation, rather than continued token emission alone.

## AI Disclosure

Codex assisted with software implementation, experiment scripts, result inspection and local checks. Codex also assisted with literature discovery, drafting, revision, diagrams and production of this report. Numerical results are attributed to saved experiment outputs; model generations, lexical scoring and comparative benchmark limitations are distinguished explicitly. Responsibility for the final report remains with the author. This disclosure does not assert completed author review.

## References

1. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Advances in Neural Information Processing Systems 30.

2. Gaotang Li, Lingjie Chen, Chunyuan Deng, Zhiwei Xu, Hongzheng Chen, Christopher De Sa, Jingrui He, Yingheng Wang, and Hanghang Tong. 2026. [Multi-Branch Transformer](https://arxiv.org/abs/2611.19800v1). arXiv:2611.19800v1.

3. Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538). arXiv:1701.06538.

4. William Fedus, Barret Zoph, and Noam Shazeer. 2022. [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://jmlr.org/papers/v23/21-0998.html). Journal of Machine Learning Research 23(120), 1–39.

5. Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. 2017. [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://arxiv.org/abs/1612.01474). Advances in Neural Information Processing Systems 30.

6. Alexander Borzunov, Dmitry Baranchuk, Tim Dettmers, Max Ryabinin, Younes Belkada, Artem Chumachenko, Pavel Samygin, and Colin Raffel. 2023. [Petals: Collaborative Inference and Fine-tuning of Large Models](https://aclanthology.org/2023.acl-demo.54/). Proceedings of ACL 2023: System Demonstrations.

7. Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). Proceedings of Machine Learning Research 70, 1321–1330.

8. Noam Shazeer. 2020. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). arXiv:2002.05202.

9. Guilherme Penedo, Hynek Kydlicek, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro von Werra, and Thomas Wolf. 2024. [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557). Advances in Neural Information Processing Systems 37, Datasets and Benchmarks Track.

10. Jordan Hoffmann and others. 2022. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). Advances in Neural Information Processing Systems 35.

11. Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Re. 2022. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). Advances in Neural Information Processing Systems 35.

12. Hugging Face FineData. 2026. [FineWeb dataset card and sample configurations](https://huggingface.co/datasets/HuggingFaceFW/fineweb). Online documentation; accessed December 3, 2026.

13. Virginia Tech Advanced Research Computing. 2026. [Allocations](https://www.docs.arc.vt.edu/pi_info/allocations.html). Online documentation; accessed December 3, 2026.

14. Virginia Tech Advanced Research Computing. 2026. [Frequently Asked Questions: Slurm Billing and Job Limits](https://docs.arc.vt.edu/usage/00faq.html). Online documentation; accessed December 3, 2026.

15. Virginia Tech Advanced Research Computing. 2026. [ARC Cluster GPU Selection Guide](https://www.docs.arc.vt.edu/resources/gpu.html). Online documentation; accessed December 3, 2026.

16. NVIDIA. 2020. [NVIDIA A100 Tensor Core GPU Architecture](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf). Architecture white paper.

17. Virginia Tech Advanced Research Computing. 2025. [ARC System Changes: 2025-05](https://www.docs.arc.vt.edu/resources/systemchanges/2025_05.html). Billing and preemption policy; accessed December 3, 2026.

18. National Institute of Standards and Technology. 2024. [Module-Lattice-Based Key-Encapsulation Mechanism Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf). FIPS 203; DOI: 10.6028/NIST.FIPS.203.

19. K. Kwiatkowski, P. Kampanakis, B. E. Westerbaan, and D. Stebila. 2026. [Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3](https://www.rfc-editor.org/rfc/rfc10024.html). RFC 10024; IETF Proposed Standard, August 2026.

20. OpenSSL Project. 2026. [SSL_CTX_set1_curves: Supported Groups and Hybrid Key Exchange](https://docs.openssl.org/3.5/man3/SSL_CTX_set1_curves/). OpenSSL 3.5 documentation; accessed December 3, 2026.

21. National Institute of Standards and Technology. 2024. [Module-Lattice-Based Digital Signature Standard](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf). FIPS 204; DOI: 10.6028/NIST.FIPS.204.

22. Eric Rescorla. 2018. [The Transport Layer Security (TLS) Protocol Version 1.3](https://www.rfc-editor.org/rfc/rfc8446.html). RFC 8446; IETF Standards Track.

23. Nina Rimsky, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, and Alexander Turner. 2024. [Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/). Proceedings of ACL 2024, 15504–15522; DOI: 10.18653/v1/2024.acl-long.828.

24. William Taggart. 2026. [AFFECTOR-ARC: Activation-Steering Research Software](https://huggingface.co/will-taggart/AFFECTOR-ARC). Project documentation and engine source; accessed December 3, 2026.

25. Margaret Li, Suchin Gururangan, Tim Dettmers, Mike Lewis, Tim Althoff, Noah A. Smith, and Luke Zettlemoyer. 2022. [Branch-Train-Merge: Embarrassingly Parallel Training of Expert Language Models](https://arxiv.org/abs/2208.03306). arXiv:2208.03306.

26. Sainbayar Sukhbaatar, Olga Golovneva, Vasu Sharma, Hu Xu, Xi Victoria Lin, Baptiste Rozière, Jacob Kahn, Daniel Li, Wen-tau Yih, Jason Weston, and Xian Li. 2024. [Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM](https://arxiv.org/abs/2403.07816). arXiv:2403.07816.

27. Jonas Pfeiffer, Aishwarya Kamath, Andreas Rücklé, Kyunghyun Cho, and Iryna Gurevych. 2021. [AdapterFusion: Non-Destructive Task Composition for Transfer Learning](https://aclanthology.org/2021.eacl-main.39/). Proceedings of EACL, 487–503; DOI: 10.18653/v1/2021.eacl-main.39.

28. Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp, Carlos Riquelme, Basil Mustafa, Joshua Ainslie, Yi Tay, Mostafa Dehghani, and Neil Houlsby. 2023. [Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints](https://arxiv.org/abs/2212.05055). International Conference on Learning Representations; arXiv:2212.05055v2.

29. Sasha Doubov, Nikhil Sardana, and Vitaliy Chiley. 2024. [Sparse Upcycling: Inference Inefficient Finetuning](https://proceedings.mlr.press/v262/doubov24a.html). Proceedings of the 4th NeurIPS Efficient Natural Language and Speech Processing Workshop, PMLR 262:194–205.

30. Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. 2026. [Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights](https://rikiyat.github.io/blog/weight-space-programming/). Author research blog, November 2, 2026; accessed December 4, 2026.

31. IPFS Project. 2026. [Kubo CLI](https://docs.ipfs.tech/reference/kubo/cli/). Online documentation; accessed December 5, 2026.

32. IPFS Project. 2026. [Content Identifiers (CIDs)](https://docs.ipfs.tech/concepts/content-addressing/). Online documentation; accessed December 5, 2026.

33. Glint Research. 2026. [Tiny-ML Leaderboard](https://huggingface.co/spaces/Glint-Research/Tiny-ML-Leaderboard). Public leaderboard, evaluation code and submitted model scores; snapshot December 11, 2026.

34. Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. 2016. [Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843). arXiv:1609.07843; introduces WikiText.

35. Alex Warstadt, Alicia Parrish, Haokun Liu, Anhad Mohananey, Wei Peng, Sheng-Fu Wang, and Samuel R. Bowman. 2020. [BLiMP: The Benchmark of Linguistic Minimal Pairs for English](https://aclanthology.org/2020.tacl-1.25/). Transactions of the Association for Computational Linguistics 8, 377–392; DOI: 10.1162/tacl_a_00321.

36. Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. [Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457). arXiv:1803.05457.

37. Johannes Welbl, Nelson F. Liu, and Matt Gardner. 2017. [Crowdsourcing Multiple Choice Science Questions](https://aclanthology.org/W17-4413/). Proceedings of the 3rd Workshop on Noisy User-generated Text, 94–106; DOI: 10.18653/v1/W17-4413.

38. Axiomic Labs. 2026. [ACI-Bench](https://huggingface.co/datasets/AxiomicLabs/ACI-Bench). Dataset card and attribution-evaluation reference implementation; accessed December 11, 2026.

## Suggested Citation

William Taggart. 2026. ROGUE: Resilient Output Generation Using Ensembles. Shared Attention and Independently Trainable Workers for Distributed Language Modeling. Technical report. Modern and Classical Languages and Literatures, Virginia Tech. https://huggingface.co/will-taggart/ROGUE
