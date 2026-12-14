import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest


METRICS = (
    'correct',
    'parseable',
    'has_required_fields',
    'correct_order',
    'valid_format',
    'order_compliant_correct',
    'end_to_end_success'
)

GAP_METRICS = (
    'correct',
    'order_compliant_correct',
    'valid_format'
)

COMPARISON_METRICS = (
    'correct',
    'correct_order',
    'valid_format',
    'order_compliant_correct',
    'end_to_end_success'
)

CONDITIONS = ('json_ra', 'json_ar')
CONFIGURATIONS = ('awq4', 'awq3', 'gptq4', 'gptq3')

BASELINES = {
    'gemma': 'gemma2_9b_bf16_gsm8k_v3_full.jsonl',
    'qwen': 'qwen25_7b_bf16_gsm8k_v3_full.jsonl'
}


def load(path):
    rows = {}

    for line in path.read_text().splitlines():
        
        if not line.strip():
            
            continue

        row = json.loads(line)
        key = (row['id'], row['condition'])

        if key in rows:
            
            raise ValueError(f'{path}: duplicate {key}')

        rows[key] = row

    return rows


def load_datasets(input_dir, n):

    names = {}

    for model, baseline in BASELINES.items():
        
        names[model, 'bf16'] = baseline

        for config in CONFIGURATIONS:
            
            names[model, config] = f'{model}_{config}_dense_fp16_full.jsonl'

    datasets = {}

    for key, name in names.items():
        
        datasets[key] = load(input_dir / name)

    reference = datasets['gemma', 'bf16']
    ids = sorted({i for i, _ in reference})

    if len(ids) != n:
        
        raise ValueError(f'Expected {n} questions, found {len(ids)}')

    expected = set()

    for i in ids:
        
        for c in CONDITIONS:
            
            expected.add((i, c))

    arrays = {}

    for key, rows in datasets.items():

        if set(rows) != expected:
            
            raise ValueError(f'{key}: inconsistent question-condition pairs')

        arrays[key] = {}

        for metric in METRICS:
            
            values = []

            for i in ids:
                
                question_values = [rows[i, c]['metrics'][metric] for c in CONDITIONS]
                values.append(question_values)

            arrays[key][metric] = np.array(values, dtype=np.int8)

        print(f'Loaded {key}: {len(rows)} generations')

    return arrays


def bootstrap(values, rng, iterations):
    
    n = len(values)
    samples = np.empty(iterations)

    for start in range(0, iterations, 256):
        
        stop = min(start + 256, iterations)
        indices = rng.integers(0, n, size=(stop - start, n))
        samples[start:stop] = values[indices].mean(axis=1)

    return np.percentile(samples, [2.5, 97.5])


def mcnemar(a, b):
    
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    total = wins + losses

    return binomtest(wins, total, 0.5).pvalue if total else 1.0


def holm(records, field):
    
    order = sorted(records, key=lambda row: row[field])
    previous = 0.0

    for rank, row in enumerate(order):
        
        adjusted = min(1.0, (len(order) - rank) * row[field])
        previous = max(previous, adjusted)
        row[field + '_holm'] = previous


def save(path, rows):
    
    with path.open('w', newline='') as f:
        
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(arrays, n, iterations, seed):
    
    summary, gaps, changes, tests = [], [], [], []

    def ci(values):
        
        return bootstrap(values, np.random.default_rng(seed), iterations)

    for (model, config), metrics in arrays.items():
        
        for metric, values in metrics.items():
            
            ra, ar = values.T
            gap = (ra - ar) * 100.0

            summary.append(dict(
                model=model,
                configuration=config,
                metric=metric,
                n=n,
                ra_pct=ra.mean() * 100,
                ar_pct=ar.mean() * 100,
                gap_pp=gap.mean()
            ))

            if metric in GAP_METRICS:
                
                lo, hi = ci(gap)

                gaps.append(dict(
                    model=model,
                    configuration=config,
                    metric=metric,
                    n=n,
                    gap_pp=gap.mean(),
                    ci_low=lo,
                    ci_high=hi,
                    mcnemar_p=mcnemar(ra, ar)
                ))

            if config == 'bf16':
                
                continue

            baseline = arrays[model, 'bf16'][metric]

            if metric in GAP_METRICS:
                
                baseline_gap = (baseline[:, 0] - baseline[:, 1]) * 100.0
                delta = gap - baseline_gap
                lo, hi = ci(delta)

                changes.append(dict(
                    model=model,
                    configuration=config,
                    metric=metric,
                    n=n,
                    change_pp=delta.mean(),
                    ci_low=lo,
                    ci_high=hi
                ))

            if metric in COMPARISON_METRICS:
                
                for j, condition in enumerate(CONDITIONS):
                    
                    delta = (values[:, j] - baseline[:, j]) * 100.0
                    lo, hi = ci(delta)

                    tests.append(dict(
                        model=model,
                        configuration=config,
                        metric=metric,
                        condition=condition,
                        change_pp=delta.mean(),
                        ci_low=lo,
                        ci_high=hi,
                        mcnemar_p=mcnemar(values[:, j], baseline[:, j])
                    ))

    for metric in GAP_METRICS:
        
        holm([r for r in gaps if r['metric'] == metric], 'mcnemar_p')

    for metric in COMPARISON_METRICS:
        
        holm([r for r in tests if r['metric'] == metric], 'mcnemar_p')

    return summary, gaps, changes, tests

def analyze_failures(arrays):

    failures = []

    for (model, config), metrics in arrays.items():

        for j, condition in enumerate(CONDITIONS):

            counts = {
                'json': 0,
                'fields': 0,
                'order': 0,
                'schema': 0,
                'valid': 0
            }

            n = len(metrics['parseable'])

            for i in range(n):

                if not metrics['parseable'][i, j]:

                    counts['json'] += 1

                elif not metrics['has_required_fields'][i, j]:

                    counts['fields'] += 1

                elif not metrics['correct_order'][i, j]:

                    counts['order'] += 1

                elif not metrics['valid_format'][i, j]:

                    counts['schema'] += 1

                else:

                    counts['valid'] += 1

            failures.append({
                'model': model,
                'configuration': config,
                'condition': condition,
                'n': n,
                **counts
            })

    return failures

def main():
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('results'))
    parser.add_argument('--output', type=Path, default=Path('analysis_results'))
    parser.add_argument('--iterations', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n', type=int, default=1319)
    args = parser.parse_args()

    arrays = load_datasets(args.input, args.n)
    summary, gaps, changes, tests = analyze(arrays, args.n, args.iterations, args.seed)
    failures = analyze_failures(arrays)

    args.output.mkdir(parents=True, exist_ok=True)

    outputs = {
        'summary.csv': summary,
        'gaps.csv': gaps,
        'gap_changes.csv': changes,
        'baseline_comparisons.csv': tests,
        'structural_failures.csv': failures
    }

    for filename, records in outputs.items():
        
        save(args.output / filename, records)

    print(f'Saved analysis results to {args.output}')


if __name__ == '__main__':
    main()