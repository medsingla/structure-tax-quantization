import argparse
import gc
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from gptqmodel.utils.model_dequant import dequantize_model


DTYPES = {
    'bf16': torch.bfloat16,
    'fp16': torch.float16
}


def merge_checkpoint(source, output):

    index = json.loads((source / 'model.safetensors.index.json').read_text())
    weight_map = index['weight_map']
    shards = sorted(set(weight_map.values()))

    tensors = {}

    for shard in shards:

        print(f'Loading shard: {shard}', flush=True)

        loaded = load_file(str(source / shard), device='cpu')
        tensors.update(loaded)
        del loaded

    print(f'Merging {len(tensors)} tensors', flush=True)

    save_file(tensors, str(output / 'model.safetensors'), metadata={'format': 'pt'})

    del tensors
    gc.collect()

    for file in source.iterdir():

        if not file.is_file():

            continue

        if file.suffix == '.safetensors' or file.name == 'model.safetensors.index.json':

            continue

        shutil.copyfile(file, output / file.name)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--dtype', choices=DTYPES, default='fp16')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()

    source = args.checkpoint
    output = source.with_name(f'{source.name}_dense_{args.dtype}')
    dtype = DTYPES[args.dtype]
    device = None if args.device == 'cpu' else args.device

    if output.exists():

        raise FileExistsError(f'Output already exists: {output}')

    print(f'Source: {source}')
    print(f'Output: {output}')
    print(f'Dtype: {dtype}')
    print(f'Device: {args.device}')

    start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix='dequantization_', dir='/tmp') as tmp:
    
        temp = Path(tmp)
        dequant_source = source
        dense_output = temp / 'dense'
    
        if (source / 'model.safetensors.index.json').exists():
    
            print('Merging sharded checkpoint')
    
            dequant_source = temp / 'merged'
            dequant_source.mkdir()
    
            merge_checkpoint(source, dequant_source)
    
        print('Starting dequantization', flush=True)
    
        dequantize_model(
            model_path=dequant_source,
            output_path=dense_output,
            target_dtype=dtype,
            device=device
        )
    
        print('Copying dense checkpoint to network volume')
    
        output.mkdir(parents=True)
    
        for file in dense_output.rglob('*'):
    
            target = output / file.relative_to(dense_output)
    
            if file.is_dir():
    
                target.mkdir(parents=True, exist_ok=True)
    
            else:
    
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)

    elapsed = time.perf_counter() - start

    print(f'Completed in {elapsed:.2f} seconds')
    print(f'Dense checkpoint: {output}')


if __name__ == '__main__':
    main()