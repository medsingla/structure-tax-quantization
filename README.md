# Characterizing Reasoning-Order Sensitivity Under Post-Training Quantization

This project investigates how post-training quantization impacts 
mathematical correctness, reasoning-order sensitivty, 
and structure compliance in large language models.

We evaluate Qwen2.5-7B-Instruct and Gemma-2-9B-IT under quantized 
3 and 4-bit versions using GPTQ and AWQ, alongside their 
unquantized baselines. Each model configiruation is evaluated on the 
GSM8K test split using reasoning-first and answer-first JSON generation.

All 26,380 generated responses, calibration data,
evaluation metrics, statistical results, and figures are included
in this repository.

## Repository Structure

```text
.
├── data/
├── results/
├── analysis_results/
├── figures/
├── src/
│   ├── data.py
│   ├── prompts.py
│   ├── evaluation.py
│   ├── run_inference.py
│   ├── analyze_results.py
│   └── plot_results.py
├── prepare_calibration.py
├── quantize_model.py
├── dequantize_model.py
├── validate_equivalence.py
├── pyproject.toml
└── uv.lock
```

## Environment Setup

The experimental pipeline uses Python 3.12, PyTorch, Hugging Face
Transformers, and GPTQModel. Dependencies are managed using uv.

```bash
export UV_PROJECT_ENVIRONMENT=/opt/structure-tax-venv
export UV_CACHE_DIR=/opt/uv-cache
export UV_LINK_MODE=copy
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$HOME/.local/bin:$PATH"

uv python install 3.12
uv venv --python 3.12 "$UV_PROJECT_ENVIRONMENT"

uv pip install \
    --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
    torch==2.15.0 numpy==2.5.5 setuptools wheel packaging ninja
```

Install the remaining locked dependencies using a local copy of
the project configuration.

```bash
SETUP=$(mktemp -d /opt/structure-tax-setup.XXXXXX)

cp pyproject.toml uv.lock "$SETUP/"

uv sync --locked --project "$SETUP"

uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
```
Access to Gemma checkpoints may require Hugging Face authentication
and acceptance of the model license.

## Reproducing Analysis

All experimental results are included in `results/`, totalling
26,380 generated responses across the model configurations.

In order to reproduce the metrics and figures from the paper:

```bash
python src/analyze_results.py
python src/plot_results.py
```

The generated statistical outputs are saved in `analysis_results/`,
and the figures are saved in `figures/`.

## Calibration Data

The calibration dataset contains 128 documents sampled from
the English training split of C4 on a fixed seed of 123.

The calibration data is included in the repository. To generate
the dataset if desired:

```bash
python prepare_calibration.py
```

## Quantization

Quantize a model using GPTQ or AWQ:

```bash
python quantize_model.py \
    --model qwen \
    --method gptq \
    --bits 4 \
    --samples 128 \
    --seq-len 512
```

Supported models are `qwen`, `gemma`, and `tiny`.

Supported quantization methods are `gptq` and `awq`, with
bit widths of 3 and 4.

## Weight Reconstruction

Reconstruct the quantized weights into dense FP16 representations:

```bash
python dequantize_model.py \
    --checkpoint checkpoints/qwen_gptq4_n128_s512 \
    --dtype fp16 \
    --device cpu
```

## Inference

Run an unquantized baseline:

```bash
python -m src.run_inference \
    --model Qwen/Qwen2.5-7B-Instruct \
    --precision bf16 \
    --output reproduced_results/qwen25_7b_bf16_gsm8k_v3_full.jsonl
```

Run inference using reconstructed quantized weights:

```bash
python -m src.run_inference \
    --model checkpoints/qwen_gptq4_n128_s512_dense_fp16 \
    --precision fp16 \
    --output reproduced_results/qwen_gptq4_dense_fp16_full.jsonl
```

The default inference configuration uses:

- 1,319 GSM8K test questions
- Seed 123
- Maximum generation length of 512 tokens
- Greedy decoding
- Reasoning-first and answer-first generation

Inference is resumable using existing output files.

To reproduce the complete experiment, repeat the quantization,
reconstruction, and inference steps for both model families and
all four quantization configurations. Use the filenames in
`results/` for the corresponding reproduced outputs.

After completing all ten configurations:

```bash
python src/analyze_results.py --input reproduced_results
python src/plot_results.py
```

## Reconstruction Validation

Generate the validation checkpoints:

```bash
for method in gptq awq; do
    for bits in 4 3; do
        python quantize_model.py \
            --model tiny \
            --method "$method" \
            --bits "$bits" \
            --samples 16

        for dtype in bf16 fp16; do
            python dequantize_model.py \
                --checkpoint "checkpoints/tiny_${method}${bits}_n16_s512" \
                --dtype "$dtype" \
                --device cpu
        done
    done
done
```

Run the validation:

```bash
python validate_equivalence.py
```

The validation compares native quantized and reconstructed
checkpoints using logit cosine similarity, absolute error,
relative L2 error, top-1 agreement, and top-5 overlap.

## Datasets

- GSM8K: https://huggingface.co/datasets/openai/gsm8k
- C4: https://huggingface.co/datasets/allenai/c4