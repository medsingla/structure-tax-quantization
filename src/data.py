import random
import re

from datasets import load_dataset


def gsm8k_sample(n, seed):

    ds = load_dataset('openai/gsm8k', 'main', split='test')
    indices = random.Random(seed).sample(range(len(ds)), n)
    rows = []

    for idx in indices:

        item = ds[idx]
        match = re.search(r'####\s*([+-]?[\d,]+(?:\.\d+)?)', item['answer'])

        rows.append({
            'id': idx,
            'question': item['question'],
            'reference': match.group(1).replace(',', '')
        })

    return rows