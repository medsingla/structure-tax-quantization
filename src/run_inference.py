import argparse
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import gsm8k_sample
from src.evaluation import evaluate
from src.prompts import CONDITIONS, make_messages


PROTOCOL = 'v3_system_user_numeric'
PRECISIONS = {
    'bf16': torch.bfloat16,
    'fp16': torch.float16
}


def load_completed(path, args):

    completed = set()

    if not path.exists():

        return completed

    expected = {
        'model': args.model,
        'precision': args.precision,
        'seed': args.seed,
        'max_new_tokens': args.max_new_tokens,
        'protocol': PROTOCOL
    }

    with path.open() as f:

        for line in f:

            if not line.strip():

                continue

            row = json.loads(line)

            if any(row.get(k) != v for k, v in expected.items()):

                raise ValueError('Existing results use a different configuration')

            completed.add((row['id'], row['condition']))

    return completed


def adapt_messages(messages, is_gemma):

    if is_gemma:

        return [{
            'role': 'user',
            'content': messages[0]['content'] + '\n\n' + messages[1]['content']
        }]

    return messages


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--precision', choices=PRECISIONS, required=True)
    parser.add_argument('--n', type=int, default=1319)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    questions = gsm8k_sample(args.n, args.seed)
    path = args.output
    path.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed(path, args)

    print(f'Resuming: {len(completed)} generations already complete')

    if all((item['id'], c) in completed for item in questions for c in args.conditions):

        print('All requested generations already complete')
        return

    is_gemma = 'gemma' in args.model.lower()
    tokenizer_model = 'google/gemma-2-9b-it' if is_gemma else args.model

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_model)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=PRECISIONS[args.precision],
        device_map='auto'
    )

    model.eval()

    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(tokenizer.eos_token_id)

    with path.open('a') as f:

        for i, item in enumerate(questions, 1):

            for condition in args.conditions:

                if (item['id'], condition) in completed:

                    continue

                messages = make_messages(item['question'], condition)
                chat_messages = adapt_messages(messages, is_gemma)

                encoded = tokenizer.apply_chat_template(
                    chat_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors='pt'
                )

                encoded = {k: v.to(model.device) for k, v in encoded.items()}

                with torch.inference_mode():

                    generated = model.generate(
                        **encoded,
                        do_sample=False,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id
                    )

                new_tokens = generated[0, encoded['input_ids'].shape[-1]:]
                response = tokenizer.decode(new_tokens, skip_special_tokens=True)

                metrics = evaluate(response, item['reference'], condition)

                metrics['truncated'] = (
                    len(new_tokens) >= args.max_new_tokens
                    and new_tokens[-1].item() not in eos
                )

                row = {
                    **item,
                    'model': args.model,
                    'precision': args.precision,
                    'protocol': PROTOCOL,
                    'condition': condition,
                    'seed': args.seed,
                    'max_new_tokens': args.max_new_tokens,
                    'prompt': messages,
                    'response': response,
                    'generated_tokens': len(new_tokens),
                    'metrics': metrics
                }

                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()

                print(
                    f'[{i}/{args.n}] {condition}: '
                    f'correct={metrics["correct"]} '
                    f'parse={metrics["parseable"]} '
                    f'order={metrics["correct_order"]} '
                    f'trunc={metrics["truncated"]}',
                    flush=True
                )

    print(f'Saved {path}')


if __name__ == '__main__':
    main()