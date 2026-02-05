import json
import transformer_lens as tl
from functools import partial
import torch
import numpy as np
import matplotlib.pyplot as plt

with open('./dataset/ioi_dataset.json', 'r') as f:
    data = json.load(f)

prompts = data['prompts']
labels = data['labels']
base_prompts = data['base_prompts']
meta = data['meta']
print(meta)


model = tl.HookedTransformer.from_pretrained("gpt2")
prepend_bos = False
model.eval()
model.requires_grad_(False)

ioi_cache = {}
base_cache = {}
def collect(act, hook, state='ioi'):
    if state == 'ioi':
        ioi_cache[hook.name] = act.detach().clone()
    else:
        base_cache[hook.name] = act.detach().clone()


fwd_hooks = [
    (f"blocks.{li}.attn.hook_z", partial(collect, state='base')) for li in range(model.cfg.n_layers)
]
base_tokens = model.to_tokens(base_prompts, prepend_bos=prepend_bos)
base_attn_mask = (base_tokens != model.tokenizer.eos_token_id).type(torch.int) # mask out padding tokens, not clear if this is done automatically
base_logits = model.run_with_hooks(base_tokens, fwd_hooks=fwd_hooks, attention_mask=base_attn_mask)
model.reset_hooks()
fwd_hooks = [
    (f"blocks.{li}.attn.hook_z", partial(collect, state='ioi')) for li in range(model.cfg.n_layers)
]
tokens = model.to_tokens(prompts, prepend_bos=prepend_bos)
attn_mask = (base_tokens != model.tokenizer.eos_token_id).type(torch.int)
logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks, attention_mask=attn_mask)
model.reset_hooks()

eos_mask = (tokens == model.tokenizer.eos_token_id).type(torch.int)
last_token_indices = eos_mask.argmax(-1) - 1
last_token_indices[eos_mask.sum(-1) == 0] = eos_mask.shape[1] - 1
logit_differences = []
for i in range(len(prompts)):
    base_prompt = base_prompts[i]
    prompt = prompts[i]
    lti = last_token_indices[i]
    lab_tokens = model.to_tokens(labels[i], prepend_bos=prepend_bos)
    ld = logits[i, lti, lab_tokens[1]] - logits[i, lti, lab_tokens[0]]
    bld = base_logits[i, lti, lab_tokens[1]] - base_logits[i, lti, lab_tokens[0]]
    logit_differences.append([ld.item(), bld.item()])
    print(f'\nExample {i}')
    print(f'Base prompt: {base_prompt}')
    print(f'Prompt: {prompt}')
    print(f'Base prompt last token: {model.tokenizer.decode(tokens[i, lti].item())}')
    print(f'Prompt last token: {model.tokenizer.decode(tokens[i,lti].item())}')
    print(f'Base Prompt: DO Logit: {base_logits[i, lti, lab_tokens[0]].item():.4f}, IOI Logit: {base_logits[i, lti, lab_tokens[1]].item():.4f}, Difference: {bld.item():.4f}')
    print(f'IOI Prompt: DO Logit: {logits[i, lti, lab_tokens[0]].item():.4f}, IOI Logit: {logits[i, lti, lab_tokens[1]].item():.4f}, Difference: {ld.item():.4f}')

print()

logit_differences = torch.tensor(logit_differences)

## Path patching

def patch(act, hook, layer_index, head_index):
    act[:, :, head_index, :] = base_cache[hook.name][:, :, head_index, :]
    return act

scores = []
for li in range(model.cfg.n_layers):
    head_scores = []
    for hi in range(model.cfg.n_heads):
        model.reset_hooks()
        fwd_hooks = [
            (f"blocks.{li}.attn.hook_z", partial(patch, layer_index=li, head_index=hi))
        ]
        patched_logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks, attention_mask=attn_mask)
        patched_logit_differences = []
        for i in range(len(prompts)):
            lti = last_token_indices[i]
            lab_tokens = model.to_tokens(labels[i], prepend_bos=prepend_bos)
            ld = patched_logits[i, lti, lab_tokens[1]] - patched_logits[i, lti, lab_tokens[0]]
            patched_logit_differences.append(ld.item())
        patched_logit_differences = torch.tensor(patched_logit_differences)
        print(f'{li}.{hi}: Patched Logit Difference: {torch.mean(patched_logit_differences):.4f}, Original Logit Difference: {torch.mean(logit_differences[:, 0]):.4f}, Base Logit Difference: {torch.mean(logit_differences[:, 1]):.4f}')
        score = (patched_logit_differences - logit_differences[:, 0]) / logit_differences[:, 0]
        print(f'{li}.{hi}: Score: {torch.mean(score):.4f}')
        head_scores.append(torch.mean(score).item())
    scores.append(head_scores)

scores = -torch.tensor(scores)
fig, axes = plt.subplots(1, 1, figsize=(10, 5))
im = axes.imshow(scores, cmap='bwr', vmin=-0.5, vmax=0.5)
axes.set_xticks(np.arange(scores.shape[1]))
axes.set_yticks(np.arange(scores.shape[0]))
axes.set_xlabel('Head')
axes.set_ylabel('Layer')
axes.set_title('Path Patching Scores')
fig.colorbar(im, ax=axes)
plt.show()