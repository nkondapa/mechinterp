import transformer_lens
from transformer_lens.HookedTransformer import HookedTransformer
import json
import torch



model = HookedTransformer.from_pretrained("gpt2-small")
model.eval()

print("Shapes should be (N, 1) because all words should be single tokens")

path = 'objects.json'
with open(path, 'r') as f:
    data = json.load(f)

tokens = model.to_tokens([' ' + d for d in data], prepend_bos=False)
print(tokens.shape, torch.unique(tokens).shape)
model.to_str_tokens(tokens.flatten())


path = 'places.json'
with open(path, 'r') as f:
    data = json.load(f)

tokens = model.to_tokens([' ' + d for d in data], prepend_bos=False)
print(tokens.shape, torch.unique(tokens).shape)
model.to_str_tokens(tokens.flatten())

path = 'names.json'
with open(path, 'r') as f:
    data = json.load(f)

tokens = model.to_tokens([' ' + d for d in data], prepend_bos=False)
print(tokens.shape, torch.unique(tokens).shape)
if tokens.shape[1] == 2:
    inds = torch.where(tokens[:, 1] != model.tokenizer.eos_token_id)[0]
    [print(data[ind]) for ind in inds]
    model.to_str_tokens(tokens.flatten())
