import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
import os
import glob
from config import GPTHyperparameters
from model import GPT
from transformers import AutoTokenizer, PreTrainedTokenizerFast


device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer_dir_path = "/kaggle/input/datasets/tejasjoshi2005/arxiv-bpe-fast-tokenizer"
custom_tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir_path)

human_prompt = "The quantum"
encoded = custom_tokenizer(human_prompt)
tokens = torch.tensor(encoded['input_ids'])
tokens = tokens.unsqueeze(0)
tokens = tokens.to(device)
print(tokens)

print(f"Shape of prompt : {tokens.shape}")
config = GPTHyperparameters()


model = GPT(config)
model.to(device)

old_checkpoints = sorted(glob.glob("gpt_arxiv_checkpoint_*.pt"), key=os.path.getmtime)
#load checkpoint: 
checkpoint = torch.load(old_checkpoints[-1], map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

logits = model(tokens)
logits = logits[:, -1, :]

print(f"Shape of logits = {logits.shape}")

#temperature scalar: 
t = 0.8
logits = logits / t

# Top - K sampling
sorted_logits, inidices = torch.sort(logits, descending=True)

# Number of probs to keep
K = 100
logits[logits < sorted_logits[0, K].item()] = float('-inf')
probs = F.softmax(logits, dim=-1)
idx_next = torch.multinomial(probs, num_samples = 1)
print(f"idx_next = {idx_next}")
tokens = torch.cat((tokens, idx_next), dim=1)
print(f"new_tokens shape = {tokens.shape}")

max_tokens = config.context_window - tokens.shape[1]
eos_id = custom_tokenizer.eos_token_id

for i in range(max_tokens):

    logits = model(idx_next)
    logits = logits[:, -1, :] / t
    sorted_logits, indices = torch.sort(logits, descending=True)
    K = 100
    logits[logits < sorted_logits[0, K].item()] = float('-inf')
    probs = F.softmax(logits, dim=-1)
    idx_next = torch.multinomial(probs, num_samples = 1)
    tokens = torch.cat((tokens, idx_next), dim=1)
    if idx_next.item() == eos_id:
        break


tokens_list = tokens.cpu().tolist()[0]
print(custom_tokenizer.decode(tokens_list, skip_special_tokens=True))
    
    

