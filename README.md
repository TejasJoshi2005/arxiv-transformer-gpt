# ⚡ ArXiv Transformer: Distributed Causal LM from Scratch

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white)
![Distributed Training](https://img.shields.io/badge/Training-Multi--GPU_DDP-success?style=for-the-badge)

## 📝 Overview
An end-to-end, high-performance Causal Transformer language model implemented entirely from first principles. Built to process the 100GB+ ArXiv metadata corpus, this project demonstrates mastery over the hardware-software contract in deep learning by explicitly managing memory layouts, distributed synchronization, and continuous data streaming.

This is not a wrapper around high-level APIs. The core attention mechanisms, training loops, and distributed orchestrators were architected from scratch.

## 🚀 Architectural Highlights

* **Distributed Data Parallel (DDP) Orchestration:** Engineered a multi-GPU training pipeline using PyTorch's NCCL backend. Includes dynamic process group initialization, gradient synchronization across devices, and fault-tolerant checkpointing.
* **$O(1)$ Inference via Custom KV-Cache:** Implemented a stateful Key-Value cache within the `CausalSelfAttention` module. This prevents redundant matrix multiplications during autoregressive text generation, reducing time complexity per token from $O(T^2)$ to $O(1)$.
* **Zero-Memory Streaming Pipeline:** Bypassed RAM limitations on the 100GB dataset by wrapping the HuggingFace `load_dataset` generator inside a custom `IterableDataset`. Utilized mathematical modulo routing (`i % world_size == rank`) to shard the data stream perfectly across distributed GPUs without deadlocks.
* **Semantic Weight Tying:** Tied the weights of the input token embedding table to the final language modeling projection head (`self.lm_head.weight = self.token_embd_table.weight`), enforcing semantic symmetry and eliminating millions of redundant parameters.

## 📂 System Architecture
```text
arxiv-transformer-gpt/
├── src/
│   ├── __init__.py
│   ├── config.py           # Core GPTHyperparameters dataclass
│   ├── dataset.py          # Modulo-sharded IterableDataset
│   └── model.py            # GPT, CausalSelfAttention, and FeedForward modules
└── scripts/
    ├── build_tokenizer.py  # Fetches and compiles the BPE tokenizer
    ├── check_tokenizer.py  # Validation gate for string round-trips
    ├── train.py            # DDP training orchestrator and evaluation loop
    └── inference.py        # Autoregressive text generator
