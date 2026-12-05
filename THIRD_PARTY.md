# Third-party components and references

- **PyTorch:** BSD-style license; used as an installed dependency for tensors, autograd, SDPA, RMSNorm and optimization. https://github.com/pytorch/pytorch/blob/main/LICENSE
- **Transformers / Hugging Face Hub / Datasets:** Apache-2.0 libraries, installed externally. https://github.com/huggingface/transformers / https://github.com/huggingface/huggingface_hub / https://github.com/huggingface/datasets
- **GPT-2 tokenizer:** openai-community/gpt2, MIT model/tokenizer repository, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Tokenizer assets are fetched on the compute host; model weights are not used. https://huggingface.co/openai-community/gpt2
- **safetensors:** Apache-2.0 dependency for component weight files. https://github.com/huggingface/safetensors
- **NumPy:** BSD-3-Clause dependency. https://github.com/numpy/numpy
- **FineWeb:** downloaded separately under its published dataset terms; underlying web content may carry other rights. https://huggingface.co/datasets/HuggingFaceFW/fineweb
- **ARC-Explorer:** William Taggart, MIT. `macos/Sources/Process.swift` and the native SSH askpass helper are adapted from its source. Its interface informed ROGUE's desktop design. https://huggingface.co/will-taggart/ARC-Explorer
- **AFFECTOR-ARC:** reference for contrastive calibration and RMS-bounded activation steering. ROGUE's steering code is newly implemented at the worker-output boundary; its emotion atlas and Qwen hooks are not bundled. https://huggingface.co/will-taggart/AFFECTOR-ARC
- **CAA method:** Nina Rimsky et al., ACL 2024. https://aclanthology.org/2024.acl-long.828/
- **SwiGLU:** Noam Shazeer, GLU Variants Improve Transformer. https://arxiv.org/abs/2002.05202

The repository does not bundle library installations, CUDA, the corpus, external model weights or Apple credentials. The paper's bibliography supplies the research references. `LICENSE` applies to original and MIT-derived project code, not to externally hosted data or dependencies.

- **cryptography:** optional installed dependency for PKCS#12 client identity loading in local peer generation. Upstream licensing and source: https://github.com/pyca/cryptography . Not embedded in the Mac app.
