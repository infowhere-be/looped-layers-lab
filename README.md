# Looped layers lab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/infowhere-be/looped-layers-lab/blob/main/looped_layers_experiment.ipynb)

A small, didactic experiment: **does passing twice through the middle layers of a language model help it chain facts?**

> Ana is the mother of Bia. Bia is the mother of Carla. The grandmother of Carla is → **Ana**

**Download:** [looped_layers_experiment.ipynb](https://raw.githubusercontent.com/infowhere-be/looped-layers-lab/main/looped_layers_experiment.ipynb) (right-click, "Save link as").

## Origin

- Video: [We Just Got Looped DeepSeek V4.1 Flash!](https://www.youtube.com/watch?v=TVuA6UjVU0A) (RepoChad)
- Developer write-up: [Looped DeepSeek V4.1: recurrent depth](https://blog.tiltastech.com/projects/looped-deepseek-v41-recurrent-depth/)

**This notebook does not test DeepSeek.** It neither reproduces, confirms nor refutes that work. It tests only the
general idea, on a small frozen model (Qwen3), with a much simpler loop and a synthetic task.

## What it does

- The base model is frozen.
- A block of middle layers (from about 60 % to 90 % of the depth) can be run a second time with the same weights.
- A gate, one value per hidden dimension, starting at zero, mixes the two passes:
  `output = 1st pass + gate × (2nd pass − 1st pass)`.
- Rank-8 LoRA adapters go on the attention and feed-forward projections of those layers and of the two layers after them.
- The task is a family chain in English. Names used for testing never appear in training. Scoring is multiple choice
  among the names in the text.
- The difficulty level is chosen before training, using only the original model on training names (closest to 55 %).

## Groups

| Group | What it is | Question |
|---|---|---|
| A | original model | where do we start from? |
| B | middle layers repeated, no training | does repeating alone help? |
| C | gate and LoRA trained with the loop | does the proposal work? |
| C1 | the weights of C, used without the loop | does re-reading add anything at test time? |
| D | same LoRA, same training, without the loop | was it the loop or was it the training? |

## Verdict rule (fixed before running)

There is evidence in favor of the loop only if **C beats both A and D** on names never seen in training, over
**5 seeds**, with the lower bound of the 95 % confidence interval (Student t) of the difference above zero. Any other
outcome reads as "we saw no effect". The rule is not changed after looking at the numbers.

## How to run

1. Open `looped_layers_experiment.ipynb` in Google Colab (button above).
2. _Runtime → Change runtime type → GPU_.
3. _Runtime → Run all_.

`QUICK = True` (default) uses Qwen3-0.6B, 1 seed, 60 training steps and 200 questions. It takes a few minutes and only
shows that everything works; it never gives a verdict.

`QUICK = False` uses Qwen3-1.7B-Base, 5 seeds, 600 steps and 1000 questions. On a T4, the one seed we timed took
29.5 minutes, so expect a few hours for all five.

The run writes `run-diary.md` (the narration) and `results.json` (the numbers) to the Colab file panel.

## Measured results (2026-12-05, Google Colab, T4)

Accuracy on test questions. Both runs were first made with the original, non-English edition of the notebook; this English
edition keeps the same logic, hyperparameters, seeds, names and prompts. **The quick run was repeated with this English
edition, loaded from this repository into Colab (T4), on 2026-12-05, and gave the same five numbers.** The larger run
has not been repeated with the English edition.

| Run | A | B | C | C1 | D |
|---|---|---|---|---|---|
| Quick: Qwen3-0.6B, 1 seed, 60 steps, 200 questions | 28 % | 24 % | 68 % | 69 % | 69 % |
| Larger: Qwen3-1.7B-Base, seed 1 of 5 planned, 600 steps, 1000 questions | 39.2 % | 35.2 % | 99.9 % | 99.9 % | 99.8 % |

- In both runs the chosen level was 2 links and 2 families.
- Mean absolute gate at the end of training C: 0.064 (quick), 0.081 (larger).
- The larger run was stopped after the first seed because of a **ceiling effect**: training alone nearly solves the
  task, so this design cannot tell C from D.

**No verdict.** The fixed rule requires 5 seeds. The correct reading is "this test cannot distinguish them", not
"the loop does not work". In these runs, training helped a lot and we measured no clear gain from the loop.

## Limitations

- One seed per run; with 200 questions, differences of a few points may be chance.
- The larger run hit the ceiling. A next design would need a harder task or less training, with its rule written
  before running.
- One synthetic task, in English, with short chains and multiple-choice scoring.
- Small frozen models only; nothing here transfers automatically to large models or to DeepSeek.
- The loop is much simpler than the one in the write-up: one extra pass, no separate short-term memory (KV cache) for
  the second pass, no LoopCD, and a plain per-dimension gate.
- The sanity check compares accuracy on 32 questions, not the outputs bit by bit.
- Library versions are not pinned (`transformers>=4.51`) and GPU training is not fully deterministic, so a rerun may
  not give exactly the same numbers, even with the same seeds.
