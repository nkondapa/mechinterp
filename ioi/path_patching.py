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
# logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks, attention_mask=attn_mask)
logits, ioi_cache = model.run_with_cache(tokens, attention_mask=attn_mask)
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

#### Visualize top heads attention

attn_dict = {}
def collect_attn(act, hook):
    attn_dict[hook.name] = act

fwd_hooks = [
    (f"blocks.{li}.attn.hook_pattern", collect_attn) for li in range(model.cfg.n_layers)
]
# tokens = model.to_tokens(prompts, prepend_bos=prepend_bos)
# attn_mask = (base_tokens != model.tokenizer.eos_token_id).type(torch.int)
model.reset_hooks()
logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks, attention_mask=attn_mask)
model.reset_hooks()
str_tokens = []
[str_tokens.append(model.to_str_tokens(tokens[i])) for i in range(len(tokens))]
ioi_indices = torch.tensor([np.where(np.array(str_tokens[i]) == labels[i][1])[0].item() for i in range(tokens.shape[0])]).squeeze().to(last_token_indices.device)
do_indices = torch.tensor(np.array([np.where(np.array(str_tokens[i]) == labels[i][0])[0] for i in range(tokens.shape[0])]).squeeze()).to(last_token_indices.device)

ioi_attn = []
do_attn = []
for key in attn_dict.keys():
    attn = attn_dict[key]
    lti = last_token_indices[i]
    N, H, S, _ = attn.shape
    lt_attn = torch.gather(attn, 2, index=last_token_indices.reshape(-1, 1, 1, 1).expand(N, H, 1, S)).squeeze()
    lt_to_ioi_attn = torch.gather(lt_attn, 2, index=ioi_indices.reshape(-1, 1, 1).expand(N, H, 1)).squeeze()
    lt_to_do_attn = torch.gather(lt_attn, 2, index=do_indices[:, -1].reshape(-1, 1, 1).expand(N, H, 1)).squeeze()
    print(lt_to_ioi_attn.mean(0))
    ioi_attn.append(lt_to_ioi_attn)
    do_attn.append(lt_to_do_attn)

lab_tokens = model.to_tokens(labels, prepend_bos=prepend_bos)
ioi_attn = torch.stack(ioi_attn).cpu()
do_attn = torch.stack(do_attn).cpu()
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
im = axes[0].imshow(ioi_attn.mean(1), cmap='bwr')
im = axes[1].imshow(do_attn.mean(1), cmap='bwr')
axes[0].set_title('IO Token Attention')
axes[1].set_title('DO Token Attention')
plt.colorbar(im, ax=axes)
plt.show()


write_scores = []
for li in range(model.cfg.n_layers):
    head_delta = torch.einsum('nshd,hdo->nhso', ioi_cache[f'blocks.{li}.attn.hook_z'], model.blocks[li].attn.W_O)
    write_mat = head_delta @ model.W_U
    write_score = torch.gather(write_mat.cpu(), 3, index=lab_tokens[:, 1].reshape(-1, 1, 1, 1).expand(N, H, S, 1).cpu()).squeeze()
    write_score = torch.gather(write_score, 2, index=last_token_indices.reshape(-1, 1, 1).expand(N, H, 1).cpu()).squeeze()
    write_scores.append(write_score)

write_scores = torch.stack(write_scores)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
im = axes[0].scatter(ioi_attn.flatten(), write_scores.flatten(), c=scores.unsqueeze(1).repeat(1, N, 1))
im = axes[1].scatter(do_attn.flatten(), write_scores.flatten(), c=scores.unsqueeze(1).repeat(1, N, 1))
plt.colorbar(im, ax=plt.gca())
plt.show()

name_indices = torch.cat([ioi_indices[:, None], do_indices], dim=1).cpu()
act = ioi_cache['blocks.0.hook_mlp_out']  # [N, seq, d_model]
copy_scores = []
for li in range(model.cfg.n_layers):
    # act = ioi_cache[f'blocks.{li}.hook_resid_pre']
    VO = torch.einsum('hmd,hdn->hmn', model.blocks[li].attn.W_V, model.blocks[li].attn.W_O)
    # head_out = torch.einsum('nsm, hmo->nhso', act, OV)
    # head_out = model.ln_final(head_out)
    # logits = (head_out @ model.W_U).cpu()

    head_copy_scores = []
    for hi in range(model.cfg.n_heads):
        copy_score = 0

        for i in range(N):
            # Get the 3 name positions for this sample
            # (assuming you have IO, S1, S2 positions)
            name_positions = name_indices[i]  # e.g., [IO_pos, S1_pos, S2_pos]

            for ni, name_pos in enumerate(name_positions):
                # 1. Get residual stream at this name position
                resid_at_name = act[i, name_pos, :]  # [d_model]

                # 2. Apply OV matrix (simulate perfect attention)
                head_output = resid_at_name @ VO[hi]  # [d_model]

                # 3. Get logits
                head_output_normed = model.ln_final(head_output)
                logits = head_output_normed @ model.W_U  # [vocab]

                # 4. Check if original name token in top-5
                top5 = logits.topk(5).indices
                original_name_token = lab_tokens[i, np.array([1, 0, 0])[ni]]  # Token at this position

                if original_name_token in top5:
                    copy_score += 1

        copy_score /= (N * 3)  # Normalize by total checks
        head_copy_scores.append(copy_score)
        print(f'{li}.{hi} : {copy_score:.4f}')

    copy_scores.append(head_copy_scores)

copy_scores = torch.tensor(copy_scores)


fig, axes = plt.subplots(1, 2, figsize=(10, 5))
im1 = axes[0].imshow(copy_scores.cpu(), cmap='bwr', vmin=0, vmax=1)
im2 = axes[1].imshow(scores.cpu(), cmap='bwr', vmin=-0.5, vmax=0.5)
axes[0].set_title('Copy Scores')
axes[1].set_title('Path Patching Scores')
plt.colorbar(im1, ax=axes[0])
plt.colorbar(im2, ax=axes[1])
plt.show()

