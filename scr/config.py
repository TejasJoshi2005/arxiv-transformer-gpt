from dataclasses import dataclass

@dataclass
class GPTHyperparameters:

    vocab_size: int = 32000
    context_window: int = 512
    batch_size: int = 8
    n_embd: int = 768
    num_heads: int = 12 
    n_layers: int = 12
    max_iters: int = 13500
    head_size: int = None
    def __post_init__(self):
        if self.head_size is None:
            self.head_size = self.n_embd // self.num_heads