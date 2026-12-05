# Source verification record

Original sources accessed December 3, 2026; scaling literature and ARC GPU guide checked December 4, 2026. Prototype throughput is measured; worker-scaling quality and larger-model runtimes remain proposed or extrapolated. Implementation baseline: commit 0c352ab; configs/rogue-100m.json and training/07-benchmark-results.md.

Identity/metadata, corroboration/resolution, and claim relevance are recorded separately. Where independent corroboration or full text was unavailable, the limitation is explicit. The linked private ChatGPT conversation was inaccessible; the supplied conversation and PDF guided the proposal.

## [1] transformer

Identity: Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. 2017. Attention Is All You Need. Advances in Neural Information Processing Systems 30.

Primary: https://arxiv.org/abs/1706.03762

Corroboration/resolution: https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Claim/access scope: Attention/positionwise FFN separation; architecture section read.

## [2] mbt

Identity: Gaotang Li, Lingjie Chen, Chunyuan Deng, Zhiwei Xu, Hongzheng Chen, Christopher De Sa, Jingrui He, Yingheng Wang, and Hanghang Tong. 2026. Multi-Branch Transformer. arXiv:2611.19800v1.

Primary: https://arxiv.org/abs/2611.19800v1

Corroboration/resolution: https://github.com/GaotangLi/Multi-Branch-Transformer (author repository; not independent peer review); supplied v1 PDF read locally, sections 2–4 and Table 1

Claim/access scope: Shared/branched stacks, normalized concat fusion, small MoE scale, fusion ablation, single-H200 limits. Not evidence for ROGUE effectiveness.

## [3] moe

Identity: Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer. arXiv:1701.06538.

Primary: https://arxiv.org/abs/1701.06538

Corroboration/resolution: https://dblp.org/rec/conf/iclr/ShazeerMMDLHD17.html (metadata only); OpenReview blocked by browser challenge

Claim/access scope: Sparse gated FFN experts, supported by arXiv abstract; no full-text numerical claim used.

## [4] switch

Identity: William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. Journal of Machine Learning Research 23(120), 1–39.

Primary: https://jmlr.org/papers/v23/21-0998.html

Corroboration/resolution: https://arxiv.org/abs/2101.03961; https://jmlr.org/papers/volume23/21-0998/21-0998.pdf

Claim/access scope: Token routing and sparse activation; abstract/full-text opening checked. JMLR 2022 version reconciled with 2021 preprint.

## [5] ensemble

Identity: Balaji Lakshminarayanan, Alexander Pritzel, and Charles Blundell. 2017. Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles. Advances in Neural Information Processing Systems 30.

Primary: https://arxiv.org/abs/1612.01474

Corroboration/resolution: https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html

Claim/access scope: Probability averaging, section 2.4 explicitly checked; ensemble benefits do not transfer automatically to shared-backbone workers.

## [6] petals

Identity: Alexander Borzunov, Dmitry Baranchuk, Tim Dettmers, Max Ryabinin, Younes Belkada, Artem Chumachenko, Pavel Samygin, and Colin Raffel. 2023. Petals: Collaborative Inference and Fine-tuning of Large Models. Proceedings of ACL 2023: System Demonstrations.

Primary: https://aclanthology.org/2023.acl-demo.54/

Corroboration/resolution: https://arxiv.org/abs/2209.01188; https://arxiv.org/html/2209.01188v2 (Internet collaboration and internal structure)

Claim/access scope: Collaborative internet inference with remote model blocks; no claim that it implements the proposed FFN architecture.

## [7] calibration

Identity: Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. 2017. On Calibration of Modern Neural Networks. Proceedings of Machine Learning Research 70, 1321–1330.

Primary: https://proceedings.mlr.press/v70/guo17a.html

Corroboration/resolution: https://arxiv.org/abs/1706.04599; https://proceedings.mlr.press/v70/guo17a/guo17a.pdf

Claim/access scope: Held-out temperature scaling as an ablation; not a claim that this model is calibrated.

## [8] glu

Identity: Noam Shazeer. 2020. GLU Variants Improve Transformer. arXiv:2002.05202.

Primary: https://arxiv.org/abs/2002.05202

Corroboration/resolution: https://arxiv.org/html/2002.05202v1 (same source, not independent corroboration); no independent metadata record established

Claim/access scope: SwiGLU definition in equations 5–6; design option, no imported benchmark claim.

## [9] fineweb

Identity: Guilherme Penedo, Hynek Kydlicek, Loubna Ben Allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro von Werra, and Thomas Wolf. 2024. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. Advances in Neural Information Processing Systems 37, Datasets and Benchmarks Track.

Primary: https://arxiv.org/abs/2406.17557

Corroboration/resolution: https://proceedings.neurips.cc/paper_files/paper/2024/file/370df50ccfdf8bde18f8f9c2d9151bda-Paper-Datasets_and_Benchmarks_Track.pdf

Claim/access scope: Broad web corpus and documented filtering/deduplication; not conflated with FineWeb-Edu.

## [10] chinchilla

Identity: Jordan Hoffmann and others. 2022. Training Compute-Optimal Large Language Models. Advances in Neural Information Processing Systems 35.

Primary: https://arxiv.org/abs/2203.15556

Corroboration/resolution: https://proceedings.neurips.cc/paper_files/paper/2022/file/c1e2faff6f588870935f114ebe04a3e5-Paper-Conference.pdf

Claim/access scope: Fixed-compute data/parameter allocation; no guarantee of optimal token ratio for this architecture.

## [11] flash

Identity: Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Re. 2022. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. Advances in Neural Information Processing Systems 35.

Primary: https://arxiv.org/abs/2205.14135

Corroboration/resolution: https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html

Claim/access scope: IO-aware exact attention can alter runtime; no benchmark transferred to ARC.

## [12] dataset

Identity: Hugging Face FineData. 2026. FineWeb dataset card and sample configurations. Online documentation; accessed December 3, 2026.

Primary: https://huggingface.co/datasets/HuggingFaceFW/fineweb

Corroboration/resolution: FineWeb paper and official card; sample-10BT is approximately 10B GPT-2 tokens and 27.6GB. Mutable card, revision to be pinned before training.

Claim/access scope: Official sample size and tokenizer-dependent token count.

## [13] allocation

Identity: Virginia Tech Advanced Research Computing. 2026. Allocations. Online documentation; accessed December 3, 2026.

Primary: https://www.docs.arc.vt.edu/pi_info/allocations.html

Corroboration/resolution: Cross-check: ARC May 2025 changes. FAQ still has old 1M wording; proposal follows allocation page 2M per PI across projects.

Claim/access scope: 2M units/month per PI, shared among subsidized allocations.

## [14] billing

Identity: Virginia Tech Advanced Research Computing. 2026. Frequently Asked Questions: Slurm Billing and Job Limits. Online documentation; accessed December 3, 2026.

Primary: https://docs.arc.vt.edu/usage/00faq.html

Corroboration/resolution: ARC partition examples and table conflict in older prose. Use table only for provisional calculation; confirm live TRESBillingWeights.

Claim/access scope: 100 A100 + 8 CPU + 8 RAM = 116 SU/hour under stated table assumptions.

## [15] gpu

Identity: Virginia Tech Advanced Research Computing. 2026. ARC Cluster GPU Selection Guide. Online documentation; accessed December 3, 2026.

Primary: https://www.docs.arc.vt.edu/resources/gpu.html

Corroboration/resolution: NVIDIA A100 white paper used for BF16 specifications; ARC used for cluster/device identity only.

Claim/access scope: A100 80GB on TinkerCliffs; no measured training rate.

## [16] a100

Identity: NVIDIA. 2020. NVIDIA A100 Tensor Core GPU Architecture. Architecture white paper.

Primary: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf

Corroboration/resolution: https://www.nvidia.com/en-us/data-center/a100/?ncid=no-ncid; dense 312 versus sparse 624 TFLOP/s. No application performance evidence.

Claim/access scope: Dense BF16 tensor peak 312 TFLOP/s, not effective model throughput.

## [17] policy

Identity: Virginia Tech Advanced Research Computing. 2025. ARC System Changes: 2025-05. Billing and preemption policy; accessed December 3, 2026.

Primary: https://www.docs.arc.vt.edu/resources/systemchanges/2025_05.html

Corroboration/resolution: ARC FAQ cross-check for walltime; precise live preemption grace period not established and not assumed.

Claim/access scope: Preemptable zero billing, interruption/requeue, short QoS double rate.

## [18] mlkem

Identity: National Institute of Standards and Technology. 2024. Module-Lattice-Based Key-Encapsulation Mechanism Standard. FIPS 203; DOI: 10.6028/NIST.FIPS.203.

Primary: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.203.pdf

Corroboration/resolution: FIPS 203 primary PDF and DOI https://doi.org/10.6028/NIST.FIPS.203 resolved; NIST 2024 finalized-standards announcement corroborates. Landing page intermittently inaccessible.

Claim/access scope: ML-KEM establishes shared secrets; NIST FIPS 203, August 13, 2024.

## [19] hybridtls

Identity: K. Kwiatkowski, P. Kampanakis, B. E. Westerbaan, and D. Stebila. 2026. Post-Quantum Traditional (PQ/T) Hybrid Key Agreement Mechanisms for TLS 1.3. RFC 10024; IETF Proposed Standard, August 2026.

Primary: https://www.rfc-editor.org/rfc/rfc10024.html

Corroboration/resolution: https://datatracker.ietf.org/doc/rfc10024/ cross-checked with RFC Editor; August 2026 Proposed Standard; same IETF provenance.

Claim/access scope: Standardized hybrid TLS groups including X25519MLKEM768; not full post-quantum authentication.

## [20] openssl

Identity: OpenSSL Project. 2026. SSL_CTX_set1_curves: Supported Groups and Hybrid Key Exchange. OpenSSL 3.5 documentation; accessed December 3, 2026.

Primary: https://docs.openssl.org/3.5/man3/SSL_CTX_set1_curves/

Corroboration/resolution: Versioned OpenSSL 3.5 manual HISTORY and upstream SSL_CONF_cmd documentation; library support is not a test of a future RPC runtime.

Claim/access scope: Hybrid groups introduced in OpenSSL 3.5; deployment still must enforce and verify negotiation.

## [21] mldsa

Identity: National Institute of Standards and Technology. 2024. Module-Lattice-Based Digital Signature Standard. FIPS 204; DOI: 10.6028/NIST.FIPS.204.

Primary: https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf

Corroboration/resolution: Primary FIPS 204 PDF title, DOI and abstract checked; NIST finalized-standards announcement corroborates. DOI/landing-page access failed in this pass.

Claim/access scope: ML-DSA is a post-quantum signature standard; a complete TLS/PKI profile remains unspecified future work.

## [22] tls13

Identity: Eric Rescorla. 2018. The Transport Layer Security (TLS) Protocol Version 1.3. RFC 8446; IETF Standards Track.

Primary: https://www.rfc-editor.org/rfc/rfc8446.html

Corroboration/resolution: RFC Editor primary record, protocol abstract and early-data replay limitations; authoritative standard, no independent implementation validation.

Claim/access scope: TLS transport and early-data replay distinction; persistent connections and disabled resumption are proposed policies.

## [23] caa

Identity: Nina Rimsky, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, and Alexander Turner. 2024. Steering Llama 2 via Contrastive Activation Addition. Proceedings of ACL 2024, 15504–15522; DOI: 10.18653/v1/2024.acl-long.828.

Primary: https://aclanthology.org/2024.acl-long.828/

Corroboration/resolution: ACL Anthology metadata and arXiv:2312.06681 cross-checked; published ACL author name used.

Claim/access scope: Mean paired activation differences and signed inference-time additions; no transfer of efficacy claims to ROGUE.

## [24] affector

Identity: William Taggart. 2026. AFFECTOR-ARC: Activation-Steering Research Software. Project documentation and engine source; accessed December 3, 2026.

Primary: https://huggingface.co/will-taggart/AFFECTOR-ARC

Corroboration/resolution: Local AFFECTOR-ARC engine/steering.py and project README inspected; HF repository identity verified by API.

Claim/access scope: RMS-normalized matched-pair calibration and bounded activation displacement; different injection site in ROGUE.

## [25] btm

Identity: Margaret Li, Suchin Gururangan, Tim Dettmers, Mike Lewis, Tim Althoff, Noah A. Smith, and Luke Zettlemoyer. 2022. Branch-Train-Merge: Embarrassingly Parallel Training of Expert Language Models. arXiv:2208.03306.

Primary: https://arxiv.org/abs/2208.03306

Corroboration/resolution: arXiv abstract and PDF metadata agree; these are the same provenance, not independent corroboration.

Claim/access scope: Abstract and introduction: independent full-model experts, domain specialization and poor random-partition comparison; no ROGUE result inferred.

## [26] btx

Identity: Sainbayar Sukhbaatar, Olga Golovneva, Vasu Sharma, Hu Xu, Xi Victoria Lin, Baptiste Rozière, Jacob Kahn, Daniel Li, Wen-tau Yih, Jason Weston, and Xian Li. 2024. Branch-Train-MiX: Mixing Expert LLMs into a Mixture-of-Experts LLM. arXiv:2403.07816.

Primary: https://arxiv.org/abs/2403.07816

Corroboration/resolution: arXiv abstract and PDF metadata agree; OpenReview full-text access blocked by browser challenge. Cited as 2024 preprint.

Claim/access scope: Abstract and introduction: independent specialist training, FFN assembly, other-weight averaging and learned token routing.

## [27] adapterfusion

Identity: Jonas Pfeiffer, Aishwarya Kamath, Andreas Rücklé, Kyunghyun Cho, and Iryna Gurevych. 2021. AdapterFusion: Non-Destructive Task Composition for Transfer Learning. Proceedings of EACL, 487–503; DOI: 10.18653/v1/2021.eacl-main.39.

Primary: https://aclanthology.org/2021.eacl-main.39/

Corroboration/resolution: ACL Anthology publication and arXiv:2005.00247 cross-checked; published 2021 version used instead of 2020 submission date.

Claim/access scope: Abstract and PDF: two-stage adapter learning and composition; NLU evidence, not an autoregressive scaling result.

## [28] upcycling

Identity: Aran Komatsuzaki, Joan Puigcerver, James Lee-Thorp, Carlos Riquelme, Basil Mustafa, Joshua Ainslie, Yi Tay, Mostafa Dehghani, and Neil Houlsby. 2023. Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints. International Conference on Learning Representations; arXiv:2212.05055v2.

Primary: https://arxiv.org/abs/2212.05055

Corroboration/resolution: arXiv metadata and PDF agree; PDF explicitly states ICLR 2023. Published PDF author Carlos Riquelme used; arXiv expands surname to Riquelme Ruiz.

Claim/access scope: Abstract and introduction: initialize MoE from dense checkpoint and continue training; not a frozen-interface worker experiment.

## [29] upcyclingcost

Identity: Sasha Doubov, Nikhil Sardana, and Vitaliy Chiley. 2024. Sparse Upcycling: Inference Inefficient Finetuning. Proceedings of the 4th NeurIPS Efficient Natural Language and Speech Processing Workshop, PMLR 262:194–205.

Primary: https://proceedings.mlr.press/v262/doubov24a.html

Corroboration/resolution: PMLR proceedings record and provided BibTeX agree; same provenance. Linked raw PDF inaccessible in browser; no independent metadata record established.

Claim/access scope: Publisher abstract only: improved quality can accompany increased inference cost. No numerical result imported.

## [30] weightspace

Identity: Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. 2026. Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights. Author research blog, November 2, 2026; accessed December 4, 2026.

Primary: https://rikiyat.github.io/blog/weight-space-programming/

Corroboration/resolution: Author-hosted article metadata and full experimental descriptions checked December 4, 2026. Blog report; no independent replication or peer-reviewed publication established.

Claim/access scope: Experiments 8 and additional Gemma test: targeted loop repair versus unestablished reasoning gain. Used as motivation for a proposed experiment, not evidence of ROGUE efficacy.

## [31] ipfscli

Identity: IPFS Project. 2026. Kubo CLI. Online documentation; accessed December 5, 2026.

Primary: https://docs.ipfs.tech/reference/kubo/cli/

Corroboration/resolution: Official Kubo RPC reference and pin-files guide cross-checked; same project provenance, not independent research. Offline Kubo 0.43.1 exercised add/cat and pin behavior. Accessed December 5, 2026.

Claim/access scope: Component artifact publication/retrieval and retention semantics; not computation or a live peer registry.

## [32] ipfscid

Identity: IPFS Project. 2026. Content Identifiers (CIDs). Online documentation; accessed December 5, 2026.

Primary: https://docs.ipfs.tech/concepts/content-addressing/

Corroboration/resolution: Official content-addressing guide and linked CID inspector explanations; same provenance. No independent experimental claim. Accessed December 5, 2026.

Claim/access scope: Content identifiers address content, not endpoints, and are distinct from raw file hashes.
