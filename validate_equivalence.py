import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer
from gptqmodel.utils.model_dequant import dequantize_model


MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'

PROMPTS = [
    'What is 12 times 8? Explain briefly.',
    'What is 144 divided by 12?',
    'John has 15 apples and gives away 6. How many remain?',
    'A train travels 60 miles per hour for 3 hours. How far does it travel?',
    'What is 25 percent of 80?',
    'Solve for x: 3x + 5 = 20.',
    'Explain why the sky is blue.',
    'What is the capital of France?',
    'Write a Python function to add two numbers.',
    'Solve 15 + 27. Respond in JSON with reasoning and answer fields.'
]

DTYPES = {
    torch.bfloat16: 'bf16',
    torch.float16: 'fp16'
}


def prepare_inputs():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    inputs = []

    for prompt in PROMPTS:

        text = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False,
            add_generation_prompt=True
        )

        batch = tokenizer(text, return_tensors='pt', add_special_tokens=False)
        inputs.append(batch)

    return inputs


def cleanup():

    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def collect_logits(path, dtype, inputs):

    print(f'Loading: {path}')

    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        dtype=dtype,
        device_map='auto'
    ).eval()

    outputs = []

    for batch in inputs:

        batch = {k: v.to(model.device) for k, v in batch.items()}
        logits = model(**batch, use_cache=False).logits
        outputs.append(logits[0].float().cpu())

    actual_dtype = model.dtype

    del model
    cleanup()

    return torch.cat(outputs, dim=0), actual_dtype


def compare(reference, candidate):

    assert reference.shape == candidate.shape
    assert torch.isfinite(reference).all()
    assert torch.isfinite(candidate).all()

    diff = (reference - candidate).abs()

    ref_top5 = reference.topk(5, dim=-1).indices
    cand_top5 = candidate.topk(5, dim=-1).indices

    overlap = (
        ref_top5.unsqueeze(-1) == cand_top5.unsqueeze(-2)
    ).any(dim=-1).float().mean()

    cosine = F.cosine_similarity(reference, candidate, dim=-1).mean()

    relative_l2 = (
        torch.linalg.vector_norm(reference - candidate)
        / torch.linalg.vector_norm(reference)
    )

    top1 = (
        reference.argmax(dim=-1) == candidate.argmax(dim=-1)
    ).float().mean()

    return {
        'token_positions': reference.shape[0],
        'cosine_similarity': cosine.item(),
        'mean_absolute_error': diff.mean().item(),
        'max_absolute_error': diff.max().item(),
        'relative_l2_error': relative_l2.item(),
        'top1_agreement_pct': top1.item() * 100,
        'top5_overlap_pct': overlap.item() * 100
    }


def main():

    inputs = prepare_inputs()
    results = []

    for method in ('gptq', 'awq'):

        for bits in (4, 3):

            print(f'\n{method.upper()} {bits}-bit')

            source = Path(f'checkpoints/tiny_{method}{bits}_n16_s512')

            packed_logits, packed_dtype = collect_logits(
                source, torch.bfloat16, inputs
            )

            dtypes = list(dict.fromkeys([
                packed_dtype,
                torch.bfloat16,
                torch.float16
            ]))

            for dtype in dtypes:

                suffix = DTYPES[dtype]
                dense_path = source.with_name(f'{source.name}_dense_{suffix}')

                if not dense_path.exists():

                    print(f'Reconstructing {dense_path}')

                    dequantize_model(
                        model_path=source,
                        output_path=dense_path,
                        target_dtype=dtype
                    )

                dense_logits, dense_dtype = collect_logits(
                    dense_path, dtype, inputs
                )

                metrics = compare(packed_logits, dense_logits)

                result = {
                    'method': method,
                    'bits': bits,
                    'packed_dtype': str(packed_dtype),
                    'dense_dtype': str(dense_dtype),
                    **metrics
                }

                results.append(result)

                print(json.dumps(result, indent=2))

                del dense_logits

            del packed_logits
            cleanup()

    output = Path('analysis_results/dense_equivalence.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))

    print(f'\nSaved validation results to {output}')


if __name__ == '__main__':
    main()