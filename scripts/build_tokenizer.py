
from datasets import load_dataset
from tokenizers import (decoders, models, normalizers, pre_tokenizers, processors, trainers, Tokenizer)
from config import GPTHyperparameters
import kagglehub
from transformers import PreTrainedTokenizerFast

path = kagglehub.dataset_download("Cornell-University/arxiv")

class BPETokenizer():
    def __init__(self, config:GPTHyperparameters):
        self.config = config
        self.data_files = f"{path}/arxiv-metadata-oai-snapshot.json"
        self.dataset = load_dataset("json", data_files=self.data_files, split="train", streaming=True)

    def __iter__(self):
        data_buffer = []
        for document in self.dataset:
            data_buffer.append(document['abstract'])
            if len(data_buffer) == 1000:
                data_yielder = data_buffer[:1000]
                del data_buffer[:1000]
                yield data_yielder
        if len(data_buffer) > 0:
            yield data_buffer

    def train_and_save(self):
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.pre_tokenizer.pre_tokenize_str("Let's test this tokenizer")
        trainer = trainers.BpeTrainer(vocab_size=self.config.vocab_size, special_tokens=["<|endoftext|>"])
        tokenizer.train_from_iterator(iter(self), trainer=trainer)
        encoding = tokenizer.encode("Let's test this tokenizer")
        print(encoding.tokens)
        tokenizer.post_processor = processors.ByteLevel(train_offsets=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.save("arxiv_BPE_tokenizer.json")

        wrapped_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            bos_token = "<|endoftext|>",
            eos_token = "<|endoftext|>",
        )
        save_directory = "./fast_tokenizer"
        wrapped_tokenizer.save_pretrained(save_directory)

if __name__ == "__main__":
    config = GPTHyperparameters()
    bpe_fast_tokenizer = BPETokenizer(config)
    bpe_fast_tokenizer.train_and_save()
        
