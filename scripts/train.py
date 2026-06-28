import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import os
import glob
from config import GPTHyperparameters
from model import GPT
from dataset import ArxivDataset

def estimate_val_loss(model, val_dataloader, criterion, config, device, eval_iters=20):
    total_loss = 0.0
    model.eval()
    with torch.no_grad():
        for i, (data, targets) in enumerate(val_dataloader):
            if i >= eval_iters:
                break
            data, targets = data.to(device), targets.to(device)
            logits = model(data)

            logits_reshaped = logits.contiguous().view(-1, config.vocab_size)
            targets_reshaped = targets.contiguous().view(-1)
            
            loss = criterion(logits_reshaped, targets_reshaped)
            total_loss += loss.item()

        mean_loss = total_loss / eval_iters
        model.train()
        
        return mean_loss
# DDP variables
dist.init_process_group(backend='nccl')
local_rank = int(os.environ["LOCAL_RANK"])
print(f"local_rank = {local_rank}")
torch.cuda.set_device(local_rank)
device = torch.device(f"cuda:{local_rank}")
is_master_process = (local_rank == 0)

config = GPTHyperparameters()
#load train dataset
train_dataset = ArxivDataset(config, split="train")
train_dataloader = DataLoader(train_dataset, batch_size = config.batch_size)
# load val dataset
val_dataset = ArxivDataset(config, split='val')
val_dataloader = DataLoader(val_dataset, batch_size = config.batch_size)

model = GPT(config)
model = model.to(device)
model = DDP(model, device_ids=[local_rank])
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
criterion = nn.CrossEntropyLoss()
max_iters = config.max_iters
model.train()

data_iter = iter(train_dataloader)

for batch_idx in range(max_iters):
    data, targets = next(data_iter)
    data, targets = data.to(device), targets.to(device) # y = (B, T)
    #forward: 
    logits = model(data) #(B, T, V=vocab_size)
    # since Cross Entropy loss function struggles with multi dimensional arrays, 
# to calculate loss perfectly, reshape logits --> (BT, V)
 # reshape targets --> (BT)
    logits_reshaped = logits.contiguous().view(-1, config.vocab_size)
    targets_reshaped = targets.contiguous().view(-1)
    loss = criterion(logits_reshaped, targets_reshaped)
    #backward
    optimizer.zero_grad()
    loss.backward()
    #update
    optimizer.step()

    if is_master_process:
        print(f"batch_idx: {batch_idx}, loss = {loss.item()}")

        if batch_idx> 0 and batch_idx % 500 == 0:
            val_loss = estimate_val_loss(model, val_dataloader, criterion, config, device)
            print(f"Step {batch_idx}: Validation Loss = {val_loss:.4f}")
            
            checkpoint = {
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config, 
            }
            torch.save(checkpoint, f"gpt_arxiv_checkpoint_{batch_idx}.pt")
            print(f"Checkpoint saved at {batch_idx}")

            old_checkpoints = sorted(glob.glob("gpt_arxiv_checkpoint_*.pt"), key=os.path.getmtime)
            while len(old_checkpoints) > 3:
                checkpoint_to_delete = old_checkpoints.pop(0)
                os.remove(checkpoint_to_delete)
                print(f"Deleted old checkpoint to free space: {checkpoint_to_delete}")
    
dist.destroy_process_group()  