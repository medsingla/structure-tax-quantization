import argparse
import json
import time
import random
from pathlib import Path

import torch
import numpy as np

from transformers import AutoTokenizer
from gptqmodel import GPTQModel, GPTQConfig, AWQConfig, CalibrationConfig, BACKEND


MODELS = {
    'tiny': 'Qwen/Qwen2.5-0.5B-Instruct',
    'qwen': 'Qwen/Qwen2.5-7B-Instruct',
    'gemma': 'google/gemma-2-9b-it'
}


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--method', choices=['gptq', 'awq'], required=True)
    parser.add_argument('--bits', type=int, choices=[3, 4], required=True)
    parser.add_argument('--samples', type=int, default=128)
    parser.add_argument('--seq-len', type=int, default=512)
    parser.add_argument('--seed', type=int, default=123)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    model_id = MODELS[args.model]

    output = Path(
        f'checkpoints/{args.model}_{args.method}{args.bits}'
        f'_n{args.samples}_s{args.seq_len}'
    )

    if output.exists():

        raise FileExistsError(output)

    print(f'Model: {model_id}')
    print(f'Method: {args.method}')
    print(f'Bits: {args.bits}')
    print(f'Output: {output}')

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    texts = json.loads(Path('data/calibration_c4_128.json').read_text())

    calibration = []

    for text in texts[:args.samples]:

        tokens = tokenizer(
            text,
            truncation=True,
            max_length=args.seq_len,
            add_special_tokens=True
        )

        calibration.append(tokens)

    kwargs = {
        'bits': args.bits,
        'group_size': 128,
        'sym': args.method == 'gptq'
    }

    if args.method == 'gptq':

        config = GPTQConfig(
            **kwargs,
            desc_act=True,
            act_group_aware=False,
            damp_percent=0.05,
            true_sequential=True,
            static_groups=False,
            lm_head=False
        )

    else:

        config = AWQConfig(**kwargs)

    backend = BACKEND.AUTO

    if args.method == 'awq' and args.bits == 3:

        backend = BACKEND.AWQ_TORCH

    print(f'Quantization config: {config}')
    print(f'Quantization backend: {backend}')

    start = time.perf_counter()

    model = GPTQModel.load(
        model_id,
        quantize_config=config
    )

    print('Starting quantization')

    model.quantize(
        calibration=CalibrationConfig(
            dataset=calibration,
            batch_size=1
        ),
        backend=backend
    )

    print('Saving checkpoint')

    model.save(str(output))
    tokenizer.save_pretrained(str(output))

    metadata = {
        **vars(args),
        'model_id': model_id,
        'config': str(config)
    }

    (output / 'experiment_metadata.json').write_text(
        json.dumps(metadata, indent=2)
    )

    elapsed = time.perf_counter() - start

    print(f'Completed in {elapsed / 60:.2f} minutes')
    print(f'Checkpoint: {output}')


if __name__ == '__main__':
    main()