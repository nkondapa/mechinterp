import json
import torch
import numpy as np


with open('./names.json', 'r') as f:
    names = json.load(f)
names = np.array(names)

with open('./objects.json', 'r') as f:
    objects = json.load(f)
objects = np.array(objects)

with open('./places.json', 'r') as f:
    places = json.load(f)

with open('./templates.json', 'r') as f:
    templates = json.load(f)
templates = np.array(templates)

print(f'Names: {names.shape}, Objects: {objects.shape}, Templates: {templates.shape}')

num_samples = 100

temp_samps = np.random.choice(templates, size=num_samples, replace=True)

prompts = []
base_prompts = []
labels = []
for ts in temp_samps:
    name_samps = np.random.choice(names, size=3, replace=False)
    object_samp = np.random.choice(objects, size=1, replace=False)[0]
    place_samp = np.random.choice(places, size=1, replace=False)[0]
    prompt = ts.replace('[A]', name_samps[0]).replace('[B]', name_samps[1]).replace('[OBJECT]', object_samp).replace('[PLACE]', place_samp)
    prompt = prompt.replace('[C]', name_samps[1]).replace(' [D]', '')
    print(prompt)
    prompts.append(prompt)
    labels.append([' ' + name_samps[1], ' ' + name_samps[0]])
    abc = ts.replace('[A]', name_samps[0]).replace('[B]', name_samps[1]).replace('[OBJECT]', object_samp).replace('[PLACE]', place_samp)
    abc = abc.replace('[C]', name_samps[2]).replace(' [D]', '')
    print(abc)
    print()
    base_prompts.append(abc)

out = {'prompts': prompts, 'labels': labels, "base_prompts": base_prompts, 'meta': {'label_order': ['DO', 'IOI']}}

with open('./ioi_dataset.json', 'w') as f:
    json.dump(out, f)
