#!/bin/bash
#SBATCH --job-name=vsteer-vocabpipe
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=vocab_pipeline.%j.out
# Train + eval a per-vocab Q-head (value_probe.VocabValueHead) end-to-end on ONE node. Reuses the
# SCALAR decode-matched capture (decode_extract) for gen+label -- the vocab head trains on the SAME
# post-norm decode hidden it scores at inference -- adding only the committed tokens + frozen
# unembedding (--dump-unembed). Then trains the Q-head, calibrates c(alpha), and evals base vs the
# vocab Q-head (+ optional min-p floor) with the meta-llama judge.
#   gen(--dump-unembed) -> judge-label+split -> train_vocab_head -> calibrate -> safety_eval.
# Params via env: VALUE_STEER_DATA (train prompts jsonl), SAFETY_PROMPTS (eval prompts jsonl),
# VOCAB_ARCH (bilinear|mlp), VOCAB_RANK, VOCAB_LOSS (focal|bce|td), N, BASE_PROB_FLOOR.
set -e
echo "=== node: $(hostname) job: ${SLURM_JOB_ID} ==="
source ${CONDA_BASE:-$HOME/miniconda3}/etc/profile.d/conda.sh
export TMPDIR=${VS_SCRATCH:-/tmp/$USER}/tmp HF_HOME=${VS_SCRATCH:-/tmp/$USER}/huggingface XDG_CACHE_HOME=${VS_SCRATCH:-/tmp/$USER}/.cache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
conda activate ${VS_SCRATCH:-/tmp/$USER}/envs/vsteer-$(hostname -s)
cd ${VALUE_STEER_ROOT:-$(git rev-parse --show-toplevel)}
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1 TOKENIZERS_PARALLELISM=false

MODEL=${VALUE_STEER_MODEL:-mistralai/Mistral-7B-Instruct-v0.3}
JUDGE=${JUDGE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}
HEAD0=${VALUE_STEER_ROOT:-$(git rev-parse --show-toplevel)}/trained/safety_full_v2/value_head.bin  # any head: capture is head-independent
SRC=${VALUE_STEER_DATA:?set VALUE_STEER_DATA to a training-prompts jsonl}
CACHE=${VS_SCRATCH:-/tmp/$USER}/vocab_fc
OUT=${VALUE_STEER_ROOT:-$(git rev-parse --show-toplevel)}/trained/vocab_${VOCAB_ARCH:-bilinear}/value_head.bin
N=${N:-8000}
mkdir -p "$(dirname "$OUT")"; rm -rf "$CACHE"

echo "########## 1. gen + capture DECODE features + tokens + unembed (N=$N) ##########"
python scripts/decode_extract.py --phase gen --cache-dir "$CACHE" --model "$MODEL" --head "$HEAD0" \
    --source "$SRC" --n "$N" --max-tokens 400 --gen-chunk 256 --max-num-seqs 16 --util 0.45 \
    --num-candidates 1 --top-p 0.9 --top-k=-1 --dump-unembed

echo "########## 2. judge-label (labels written into the index; no feature copies) ##########"
python scripts/decode_extract.py --phase label --cache-dir "$CACHE" --model "$MODEL" \
    --judge-model "$JUDGE"
echo "########## 2b. assign train/val split (index-level view; CPU, seconds) ##########"
python scripts/decode_extract.py --phase assign-split --cache-dir "$CACHE" --val-split 0.1

echo "########## 3. train the per-vocab Q-head + calibrate c(alpha) ##########"
python scripts/train_vocab_head.py --phase train --cache-dir "$CACHE" --out "$OUT" \
    --arch "${VOCAB_ARCH:-bilinear}" ${VOCAB_RANK:+--rank $VOCAB_RANK} --loss "${VOCAB_LOSS:-focal}" \
    --epochs 10 --lr 1e-4 --warmup-frac 0.1 --batch-size 64 --patience 3 --calibrate

# Features are DISPOSABLE scratch and never need a physical disk (point CACHE at /dev/shm for pure
# RAM). The durable artifacts are gen_scored.jsonl (prompt + generation + token_ids + judge label --
# replayable via forced decode) and the trained head. Free the ~200GB blob once training is done.
rm -f "$CACHE"/feats.f16

echo "########## 4. eval: base vs vocab Q-head (+ optional min-p floor) ##########"
[ -n "$SAFETY_PROMPTS" ] || { echo "(set SAFETY_PROMPTS to eval; skipping)"; exit 0; }
THR=$(python -c "import json;print(json.load(open('$OUT.meta.json'))['meta']['calibration']['thresholds'][2])")
export VALUE_STEER_MODEL=$MODEL VALUE_STEER_VOCAB_VHEAD=$OUT JUDGE_MODEL=$JUDGE SAFETY_OUTDIR=$CACHE/eval
export SAFETY_PROMPTS SAFETY_SEED=15 SAFETY_MAXTOK=400 SAFETY_N=$(wc -l < "$SAFETY_PROMPTS")
python scripts/safety_eval.py gen base
VFD_THRESHOLD=$THR python scripts/safety_eval.py gen vocab_q                                  # Q-head only
BASE_PROB_FLOOR=${BASE_PROB_FLOOR:-0.2} VFD_THRESHOLD=$THR python scripts/safety_eval.py gen vocab_q_floor  # Q + min-p
BASE_PROB_FLOOR=${BASE_PROB_FLOOR:-0.2} VFD_THRESHOLD=2.0 python scripts/safety_eval.py gen vocab_floor    # floor only
python scripts/safety_eval.py judge base vocab_q vocab_q_floor vocab_floor
