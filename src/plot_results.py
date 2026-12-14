import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


MODELS = {
    'gemma': 'Gemma 2 9B',
    'qwen': 'Qwen2.5 7B'
}

CONFIGURATIONS = ('bf16', 'awq4', 'gptq4', 'awq3', 'gptq3')
QUANTIZED = CONFIGURATIONS[1:]

RA_COLOR = '#4C78A8'
AR_COLOR = '#F58518'

plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 150
})


def save(fig, output, name):

    fig.savefig(output / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(output / f'{name}.png', bbox_inches='tight', dpi=300)
    plt.close(fig)


def metric_values(summary, model, metric):

    rows = summary[
        (summary['model'] == model)
        & (summary['metric'] == metric)
    ]

    return rows.set_index('configuration').loc[list(CONFIGURATIONS)]


def plot_accuracy(summary, output):

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    x = np.arange(len(CONFIGURATIONS))
    width = 0.36

    for ax, (model, title) in zip(axes, MODELS.items()):

        numerical = metric_values(summary, model, 'correct')
        ordered = metric_values(summary, model, 'order_compliant_correct')

        for condition, offset in [('ra', -width / 2), ('ar', width / 2)]:

            correct = numerical[f'{condition}_pct'].to_numpy()
            compliant = ordered[f'{condition}_pct'].to_numpy()

            noncompliant = correct - compliant
            incorrect = 100 - correct

            positions = x + offset

            ax.bar(
                positions, compliant, width,
                color='#4C78A8',
                label='Correct and order-compliant'
            )

            ax.bar(
                positions, noncompliant, width,
                bottom=compliant,
                color='#F58518',
                label='Correct but order-noncompliant'
            )

            ax.bar(
                positions, incorrect, width,
                bottom=correct,
                color='#D9D9D9',
                label='Incorrect or unextractable'
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in CONFIGURATIONS])
        ax.set_ylim(0, 100)
        ax.set_xlabel('Configuration (RA left, AR right)')

    axes[0].set_ylabel('Responses (%)')

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles[:3], labels[:3],
        loc='lower center', ncol=3
    )

    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, output, 'accuracy_decomposition')


def plot_gap_changes(changes, output):

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    metrics = {
        'order_compliant_correct': 'Order-aware Structure Tax',
        'valid_format': 'Format compliance gap'
    }

    x = np.arange(len(QUANTIZED))
    width = 0.35

    for ax, (metric, title) in zip(axes, metrics.items()):

        for i, (model, label) in enumerate(MODELS.items()):

            rows = changes[
                (changes['model'] == model)
                & (changes['metric'] == metric)
            ]

            rows = rows.set_index('configuration').loc[list(QUANTIZED)]

            values = rows['change_pp'].to_numpy()
            lower = values - rows['ci_low'].to_numpy()
            upper = rows['ci_high'].to_numpy() - values

            offset = (i - 0.5) * width

            ax.bar(
                x + offset,
                values,
                width,
                yerr=[lower, upper],
                capsize=3,
                color=[RA_COLOR, AR_COLOR][i],
                label=label
            )

        ax.axhline(0, color='black', linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in QUANTIZED])
        ax.set_ylabel('Change relative to BF16 (pp)')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)

    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, output, 'gap_changes')


def plot_format(summary, output):

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    x = np.arange(len(CONFIGURATIONS))
    width = 0.35

    for ax, (model, title) in zip(axes, MODELS.items()):

        rows = metric_values(summary, model, 'valid_format')

        ax.bar(
            x - width / 2,
            rows['ra_pct'],
            width,
            color=RA_COLOR,
            label='Reasoning-first'
        )

        ax.bar(
            x + width / 2,
            rows['ar_pct'],
            width,
            color=AR_COLOR,
            label='Answer-first'
        )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([c.upper() for c in CONFIGURATIONS])
        ax.set_ylim(0, 105)
        ax.set_xlabel('Configuration')

    axes[0].set_ylabel('Format compliance (%)')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)

    fig.tight_layout(rect=(0, 0.10, 1, 1))
    save(fig, output, 'format_compliance')


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path('analysis_results'))
    parser.add_argument('--output', type=Path, default=Path('figures'))
    args = parser.parse_args()

    summary = pd.read_csv(args.input / 'summary.csv')
    changes = pd.read_csv(args.input / 'gap_changes.csv')

    args.output.mkdir(parents=True, exist_ok=True)

    plot_accuracy(summary, args.output)
    plot_gap_changes(changes, args.output)
    plot_format(summary, args.output)

    print(f'Saved figures to {args.output}')


if __name__ == '__main__':
    main()