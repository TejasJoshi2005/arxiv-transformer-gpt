import torch
from torch.utils.data import IterableDataset
from datasets import load_dataset
from transformers import PreTrainedTokenizerFast
from config import GPTHyperparameters
import torch.distributed as dist

import kagglehub

# Download latest version
path = kagglehub.dataset_download("Cornell-University/arxiv")

class ArxivDataset(IterableDataset):
    def __init__(self, config: GPTHyperparameters, split: str = "train"):
        self.config = config
        self.split = split
        self.tokenizer_path = "/kaggle/input/datasets/tejasjoshi2005/arxiv-bpe-fast-tokenizer"
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(self.tokenizer_path)
        self.data_files = f"{path}/arxiv-metadata-oai-snapshot.json"
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        self.dataset = load_dataset("json", data_files=self.data_files, split="train", streaming=True)
        
        
    def __iter__(self):
        token_buffer=[]
        for i, document in enumerate(self.dataset):
            is_val_doc = (i % 100 == 0)

            if self.split == "val" and not is_val_doc:
                continue

            if self.split == "train" and is_val_doc:
                continue

            if i % self.world_size != self.rank:
                continue
            abstract_text = document['abstract']
            encoded = self.tokenizer(abstract_text)
            tokens = encoded['input_ids']
            tokens.append(self.tokenizer.eos_token_id)
            token_buffer.extend(tokens)

            while len(token_buffer) >= self.config.context_window+1:
                chunk = token_buffer[: self.config.context_window+1]
                del token_buffer[: self.config.context_window+1]
                X = torch.tensor(chunk[:-1], dtype=torch.long)
                Y = torch.tensor(chunk[1: ], dtype=torch.long)

                yield X, Y


# We are using yield instead of return because return 
# function would load entire huge dataset into a giant
#list in RAM, return the list and then shut down, 
# memory would instantly overflow

# Where as the yield, preserves the state of loop at 
# the same moment hence it can unfreeze and resume 
# execution on the exact line immediately after the 
# yield statement, retaiing all of its previous state

