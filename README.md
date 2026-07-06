# pico-GPT — a GPT built from scratch in raw PyTorch

A character-level GPT implemented entirely from raw tensor operations — no `nn.Transformer`, no `nn.MultiheadAttention` — built step by step from scaled dot-product attention up through a trained, checkpointed language model. Includes a from-scratch scaling-law investigation that uncovered and resolved a real methodological disagreement between three different experiment designs.

## What this demonstrates

- Implementing the actual mechanics of a transformer decoder (attention, multi-head attention, positional encoding, causal masking, residual/LayerNorm structure) without relying on library abstractions.
- Building and debugging a complete training pipeline: batching, loss, optimizer, LR scheduling, checkpointing.
- Diagnosing real, non-obvious model behavior (a weight-tying self-similarity artifact) by tracing a symptom back to its architectural cause.
- Designing a controlled scaling experiment, discovering that three reasonable methodologies gave contradictory rankings, and resolving the contradiction with an actual FLOPs-based analysis rather than picking whichever result looked best.
- Applying those findings to train a measurably better final model (28.7% relative validation loss reduction over the project's earlier best).

## Results at a glance

| Milestone | Architecture | Context | Steps | Best val loss |
|---|---|---|---|---|
| First Shakespeare run | 203K params | 32 | 500 | 2.3142 |
| Longer training | 203K params | 32 | 6,000 | 1.8639 |
| **Final model** | **2.68M params** | **64** | **8,000** | **1.6495** |

Sample output from the final model (prompt `"ROMEO:"`, temperature 0.7, top-k=40, top-p=0.9):

```
ROMEO:
What death thou art shalt we a from to die.
LADY ANNE:
Go mee, which the sea prain thoughts for bears,
That I would what he made is and have me fairst than is a matter
That a sure the for himself ou
```

Correct speaker-label formatting (`LADY ANNE:`), high-density correct spelling, and appropriate archaic grammar (`"shalt we"`, `"thou art"`) all emerged only in the final run — see `training_log.md` for the full progression and reasoning.

## Repo structure

### Core architecture and model
| File | What it contains |
|---|---|
| `model.py` | Full GPT model built from scratch: scaled dot-product attention, multi-head attention, positional encoding, causal transformer blocks, and weight-tied embedding. Includes top-k/top-p generation. |

### Training and inference
| File | Purpose |
|---|---|
| `train.py` | Main training loop with the final large config (2.68M params): batching, cross-entropy, AdamW, warmup+cosine LR, checkpointing. Takes corpus/steps/warmup as CLI args. |
| `generate.py` | Load a checkpoint and generate from a custom prompt, with top-k/top-p/temperature controls, no retraining needed. |

### Scaling study (side investigation, see below)
| File | Purpose |
|---|---|
| `scaling.py` | Compute-matched scaling comparison across 4 model sizes |
| `scaling_convergence.py` | Same 4 sizes, each trained to its own early-stopping plateau |

### Data and outputs
| File | Purpose |
|---|---|
| `sample_corpus.txt` | Tiny (763-char) toy corpus, used to demonstrate overfitting early in the project |
| `shakespeare.txt` | Tiny Shakespeare (1.1M chars), the main training corpus |
| `best_model.pt` / `final_model.pt` | Saved checkpoints (weights + tokenizer vocab + architecture metadata) |
| `scaling_*.json`, `scaling_*.png` | Raw results and charts from the scaling study |

## How to run

**Train from scratch:**
```bash
python3 train.py shakespeare.txt 8000 400
# args: corpus_file max_steps warmup_steps (all optional)
```

**Generate from a saved checkpoint (no training needed):**
```bash
python3 generate.py "ROMEO:" 150 0.8 40 0.9
# args: prompt max_new_tokens temperature top_k top_p
```

**Reproduce the scaling study:**
```bash
python3 scaling.py                    # compute-matched, anchored to large@600 steps
python3 scaling_convergence.py 6000    # train-to-convergence, 6000-step safety cap
```

## Key findings worth highlighting in an interview

1. **Weight tying creates a self-similarity artifact at initialization.** An untrained model given a single-token input reliably predicts *that same token* back, for every token tested — traced to the interaction between attention's near-identity behavior on 1-token sequences and the tied embedding/output-head weight matrix. Full writeup in code comments within `model.py`.

2. **Model capacity must match data volume, or overfitting is inevitable.** A 200K-parameter model trained on 763 characters memorized the corpus verbatim (train loss 0.24, val loss 6.13). The identical architecture on the 1.1M-character Shakespeare corpus closed the gap almost entirely (train/val loss both ~2.31).

3. **"Bigger is better" depends entirely on how the comparison is run.** Three separate scaling experiments — fixed steps, compute-matched, and train-to-convergence — gave three different rankings of the same four model sizes. Reconciling them required actually computing each model's FLOPs-to-convergence and comparing it against the compute each experiment gave it. Full analysis in `scaling_study_3way_notes.md`.

4. **Checkpointing on best-val-loss isn't a formality — it caught real overfitting twice**, independently, in two different runs (the 3000-step exploratory run and the final 8000-step run), both times silently protecting the final result from a few hundred to a thousand wasted, overfit steps.

## Known limitations / future work

- **Character-level tokenization** is inefficient (a real GPT would use BPE/subword tokens). Swapping in a BPE tokenizer is a natural next upgrade.
- **No KV-caching** — generation recomputes the full forward pass at every step rather than caching past keys/values, so it's much slower than production inference.
- **No LoRA/fine-tuning experiments yet** — the trained model has only been trained from scratch, not adapted via parameter-efficient fine-tuning.
- **The scaling study is toy-scale** (600-8000 steps, ~27K-2.7M params) — real scaling-law research operates at orders of magnitude more compute; the qualitative lessons (compute-matching matters, naive step-matching misleads) transfer, but the specific numbers don't.

## Acknowledgments

Architecture and training design closely follow the structure of Andrej Karpathy's nanoGPT and the original "Attention Is All You Need" (Vaswani et al., 2017) transformer decoder. Training corpus is the standard "Tiny Shakespeare" dataset, sourced from Karpathy's char-rnn repository.
