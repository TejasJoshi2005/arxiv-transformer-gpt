import torch
import torch.nn as nn
import torch.nn.functional as F
from config import GPTHyperparameters

class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTHyperparameters):
        super(CausalSelfAttention, self).__init__()
        self.config=config
        self.qkv_concat = nn.Linear(self.config.n_embd, 3 * self.config.n_embd, bias=False)
        self.proj = nn.Linear(self.config.n_embd, self.config.n_embd)
        self.register_buffer("bias", torch.tril(torch.ones(self.config.context_window, self.config.context_window)).view(1,1, config.context_window, config.context_window))
        self.K_cache = None
        self.V_cache = None
    def forward(self, x):
        B, T, C = x.shape
        if T == 1 and self.K_cache is not None:
            x = self.qkv_concat(x) #(B, 1, 3C)
            Q_curr, K_curr, V_curr = torch.split(tensor=x, split_size_or_sections=self.config.n_embd, dim=2)
            
            Q_curr = Q_curr.view(B, T, self.config.num_heads, self.config.head_size) # (B, T, num_heads, head_size)
            K_curr = K_curr.view(B, T, self.config.num_heads, self.config.head_size) # --> why to split C?
            V_curr = V_curr.view(B, T, self.config.num_heads, self.config.head_size)
            Q_curr = Q_curr.transpose(1, 2)# (B, num_heads, T, head_size)  --> why to take transpose?
            K_curr = K_curr.transpose(1, 2)
            V_curr = V_curr.transpose(1, 2)
            
            self.K_cache = torch.concatenate((self.K_cache, K_curr), dim=2) #(B, num_heads, T+1, head_size)
            self.V_cache = torch.concatenate((self.V_cache, V_curr), dim=2)
        
            wei = Q_curr @ self.K_cache.transpose(-2, -1)

            wei = wei * (self.config.head_size ** -0.5)
            wei = F.softmax(wei, dim=-1)
            out = wei @ self.V_cache #(B, num_heads, 1, head_size)
            out = out.contiguous().view(B, T, self.config.n_embd)
            out = self.proj(out)
            return out
        
        else: 
            x = self.qkv_concat(x) # (B, T, 3C)
            Q, K, V = torch.split(tensor=x, split_size_or_sections=self.config.n_embd, dim=2)
            Q = Q.view(B, T, self.config.num_heads, self.config.head_size) # (B, T, num_heads, head_size)
            K = K.view(B, T, self.config.num_heads, self.config.head_size) # --> why to split C?
            V = V.view(B, T, self.config.num_heads, self.config.head_size)
            Q = Q.transpose(1, 2)# (B, num_heads, T, head_size)  --> why to take transpose?
            K = K.transpose(1, 2)
            V = V.transpose(1, 2)
            if not self.training:                            
                self.K_cache = K
                self.V_cache = V

            # Attention(Q, K, V) = softmax(Q @ K.T/dk^0.5) @ V
            wei = Q @ K.transpose(-2, -1) # (B, num_heads, T, T)
            # the above wei matrix contains the raw connection
            # scores between every single word and every 
            # other word
            wei = wei * (self.config.head_size ** -0.5)
            wei = wei.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            wei = F.softmax(wei, dim=-1)
            out = wei @ V #(B, num_heads, T, head_size)
            # lets get out as shape of (B, T, C)
            out = out.contiguous().view(B, T, self.config.n_embd)
            # or use out.reshape(B, T, C)
            # recall why we used .contiguous() first and then .view()
            out = self.proj(out)
            return out

        #We have simply concatenated the 12 heads side by side. 
        #But the network hasent logically mixed the information, 
        #to do so we use the final self.proj to blend all 
        #insights of 12 heads together 
        
class FeedForward(nn.Module):
    def __init__(self,config: GPTHyperparameters):
        super(FeedForward, self).__init__()
        self.net = nn.Sequential( 
            nn.Linear(config.n_embd, 4*config.n_embd),
            nn.GELU(),
            nn.Linear(4*config.n_embd, config.n_embd)
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, config: GPTHyperparameters):
        super(Block, self).__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attention = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = FeedForward(config)

    def forward(self, x):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
        
class GPT(nn.Module):
    def __init__(self, config: GPTHyperparameters):
        super(GPT, self).__init__()

        
        # this is like a weight matrix with vocab_size, n_embd as 
        # as tokenizer has exactly 32000 unique subwords. Therefore 
        # model needs exactly 32000 unique vectors
        # n_embd is the capacity for meaning as a single 
        # number like an integer ID cannot capture the meaning
        # of a word 

        # B - Batch T - context_window C - n_embd
        # this is a table of semantic meaning
        self.token_embd_table = nn.Embedding(config.vocab_size, config.n_embd)
        # this is a table of geometric space
        self.position_embd_table = nn.Embedding(config.context_window, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layers)])
        # * unpacks the python list so nn.Sequential 
        # recieves 12 seperate arguments
        self.ln_f = nn.LayerNorm(config.n_embd)
        #Since x exits as raw, unnormalized residual 
        #vector after forward pass through Block class, 
        #the variance wil be chaotic so we normalize one 
        #last time
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        #Right now the tensor exiting ln_f has the shape (B, T, C)
        #where as we need to predict a word out of 32,000 word 
        #dict. We must project C into vocab_size to get logits"""
        self.token_embd_table.weight = self.lm_head.weight
        #token_embd_table maps 32000 vocab into 768 
        #dimensional space. lm_head maps 768 dim into 32000
        #these two layers are doing the exact same job but in reverse. 
        #Instead of forcing GPU to learn two different set of weights, 
        #we tie them together, this gurantees semantic symmetry 
        #and deletes 24 million parameters --> accelerates training"""
        self.current_seq_length = 0
    
    def forward(self, idx):  
        B, T = idx.shape #where idx is your input X  --> In above class shape of input x is B, T, C why here shap of input idx is only B, T?
      
        token_embd = self.token_embd_table(idx)#(B, T, C)  --> How did this happen??
        if T != 1:
            pos_list = torch.arange(T, device=idx.device)
            self.current_seq_length = T
        else: 
            pos_list = torch.tensor([self.current_seq_length],device=idx.device)
            self.current_seq_length += 1
            
        pos_embd = self.position_embd_table(pos_list) # (T, C) 
        x = token_embd + pos_embd #(B, T, C)
        x = self.blocks(x) #(B, T, C)
        x = self.ln_f(x) #(B, T, C)
        logits = self.lm_head(x)  #(B, T, V)
        return logits
            
         
        #What actually happens when x is passed through nn.Embedding:
        #--> nn.Embedding is a matrix of size (vocab_size, n_embd) 
        #x is of size(B, T), Pytorch simply loops over every single 
        #integer in (B, T) tensor, uses that as an index and 
        #copies the corresponding 1D vector of length C from 
        #nn.Embedding matrix. Because it replaces every single
        #integer in (B, T) grid with a vector of length C, 
        #the final shape after this step is (B, T, C)
        
        #Similary for position embedding with respective shape
        
        

        