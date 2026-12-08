# Assessing-Unlearning-on-LLMs

Code and results for **Predicting LLM Unlearning from Data Signals**, my undergraduate research project at IIT Kanpur, supervised by Prof. Amartya Sanyal (University of Copenhagen), July 2025 to May 2026.

- Report: [UGP_2_Sanyal_Report.pdf](UGP_2_Sanyal_Report.pdf)
- Slides: [UGP_Sanyal_Presentation.pdf](UGP_Sanyal_Presentation.pdf)
- Code: `llm-unlearning/` and `llm-unlearning-with-bifurcations/`, both built on the [OpenUnlearning](https://github.com/locuslab/open-unlearning) framework.

## Question

Can per-example signals computed **before** unlearning predict how hard an example will be to forget, and what its removal costs the rest of the model?

## Setup (language models)

- Model: the public TOFU checkpoint of Llama-3.2-1B-Instruct fine-tuned on all 4,000 TOFU question-answer pairs (200 fictitious authors).
- Signals per example:
  - **Gradient norm** of the example's loss.
  - **Token-match** (OpenUnlearning's exact-memorization metric): the share of answer tokens predicted correctly under teacher forcing.
- Groups: both signals are rank-scaled; for each high/low combination, the 400 examples with the most extreme joint rank form a forget group (four groups of 400). The other 3,600 examples are the retain set for that run.
- Methods: ten unlearning methods were run (GradAscent, GradDiff, NPO, SimNPO, RMU, UNDIAL, SatImp, WGA, CEU, PDU); GradDiff, NPO and RMU are analysed in the report.

## Results

### 1. Original runs (April 2026; full fine-tuning, single seed)

Token-match on each forget group after unlearning (values read from the report's figure, about ±0.01):

| Method | high grad, low mem | high grad, high mem | low grad, low mem | low grad, high mem |
|---|---|---|---|---|
| GradDiff | 0.60 | 0.52 | 0.73 | 0.78 |
| NPO | 0.67 | 0.74 | 0.69 | 0.66 |
| RMU | 0.78 | 0.71 | 0.82 | 0.81 |

The gap between high- and low-gradient groups is large under GradDiff, smaller under RMU and absent under NPO. GradDiff also shifted behaviour on retained and held-out data the most.

### 2. GradDiff rerun (November 2026; LoRA, five seeds)

After the project, I reran the GradDiff experiment on the same four groups with LoRA (rank 16, learning rate 3e-5, 2 epochs) over five seeds.

| Group | Token-match before | After (mean ± SD, 5 seeds) | Token-match on 200 retained examples after |
|---|---|---|---|
| low grad, low mem | 0.965 | 0.936 ± 0.003 | 0.963 |
| low grad, high mem | 1.000 | 0.956 ± 0.014 | 0.963 |
| high grad, low mem | 0.898 | 0.604 ± 0.028 | 0.700 |
| high grad, high mem | 0.999 | 0.496 ± 0.056 | 0.585 |

Token-match on the retained sample was about 0.98 before unlearning. The high-gradient groups ended below the low-gradient groups in every seed, and unlearning them also cost the most on retained data. LoRA at this learning rate is a gentler update than the original full fine-tuning, which is partly why the low-gradient groups barely moved. Only GradDiff was rerun; the NPO and RMU results are single-seed.

### 3. Image pilot (MNIST)

Before moving to language models, I compared TracIn influence and per-example gradient norm with the accuracy drop after unlearning, over five forget sets in two runs. Under gradient negation, influence gave r = 0.96 and 0.95 and gradient norm r = 0.93 and 0.91; under knowledge distillation, neither signal was consistent (r from -0.39 to 0.34). Influence added little beyond gradient norm, which is cheaper to compute. This pilot's code is not in this repository.

## Limitations

- No model was retrained without each forget group, so there is no retrained reference for these groups. For scale, on TOFU's standard 10% forget split, the public checkpoint trained without that split scores about 0.59 token-match, against 0.97 for the model trained on everything.
- Token-match is a behavioural proxy for memorization and only tests the original prompt.
- Results are for one 1B-parameter model.
