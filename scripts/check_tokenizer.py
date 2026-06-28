from transformers import AutoTokenizer, PreTrainedTokenizerFast

tokenizer_dir_path = "/kaggle/input/datasets/tejasjoshi2005/arxiv-bpe-fast-tokenizer"
custom_tokenizer = PreTrainedTokenizerFast.from_pretrained(tokenizer_dir_path)

gpt_tokenizer = AutoTokenizer.from_pretrained("gpt2")

test_abstract = r"""
This paper introduces a novel Spectral Proper Orthogonal Decomposition (sPOD) integrated Transformer architecture for high-fidelity Computational Fluid Dynamics (CFD) simulations. Traditional Convolutional Neural Networks (CNNs) struggle with the non-linear spatio-temporal dynamics of turbulent boundary layers. By leveraging a custom sparse self-attention mechanism with $O(N \log N)$ complexity, our model bypasses the standard $O(N^2)$ memory bottleneck. We employ a custom Byte Pair Encoding (BPE) pipeline to process raw Navier-Stokes equations directly. Empirical results on a 300GB dataset demonstrate a 4.28x reduction in validation perplexity and a theoretical speedup of \mathcal{O}(k^2) during backpropagation compared to baseline ResNet models. Code and boundary condition datasets (including .xmf and .h5 files) are open-sourced.
"""

custom_ids = custom_tokenizer.encode(test_abstract) # encoing is numbers
gpt_ids = gpt_tokenizer.encode(test_abstract)

custom_tokens = custom_tokenizer.tokenize(test_abstract) # tokenization is splitting into smaller words
gpt_tokens = gpt_tokenizer.tokenize(test_abstract)

print(f"Custom tokens = \n{custom_tokens}\n")
print(f"GPT tokens = \n{gpt_tokens}\n")

#calculate compression ratio --> the higher the better!!

# compression ratio = total chars/ total tokens
total_chars = len(test_abstract)
custom_total_tokens = len(custom_ids)
gpt_total_tokens = len(gpt_ids)

print(f"Total chars = {total_chars}")
print(f"custom total tokens = {custom_total_tokens}")
print(f"gpt total tokens = {gpt_total_tokens}")


cr_custom = total_chars / custom_total_tokens
cr_gpt = total_chars / gpt_total_tokens

if cr_custom > cr_gpt:
    improvement = ((cr_custom - cr_gpt) / cr_gpt)*100
    print(f"cr_custom = {cr_custom}", f"cr_gpt = {cr_gpt}")
    print(f"cr_custom is better than cr_gpt by : {improvement}")
else:
    print("rerun build_tokenizer.py")