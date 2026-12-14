import json
from pathlib import Path

from datasets import load_dataset


SEED = 123
N_SAMPLES = 128
OUTPUT = Path('data/calibration_c4_128.json')


def main():

    if OUTPUT.exists():

        print(f'Calibration dataset already exists: {OUTPUT}')
        return

    dataset = load_dataset('allenai/c4', 'en', split='train', streaming=True)
    dataset = dataset.shuffle(seed=SEED, buffer_size=10000)

    texts = []

    for row in dataset:

        text = row['text'].strip()

        if len(text.split()) < 512:

            continue

        texts.append(text)

        if len(texts) == N_SAMPLES:

            break

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(texts, indent=2))

    print(f'Saved {len(texts)} calibration samples to {OUTPUT}')


if __name__ == '__main__':
    main()