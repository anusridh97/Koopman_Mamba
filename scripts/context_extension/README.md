# How far can Koopman Mamba read?

Run the completed 1.5B Koopman checkpoint and the two released Mamba-3 1.5B models on identical continuation windows. Measure how much a distant fact still changes an answer and whether actual documents benefit. The setting with the longest successful forward pass is a capacity measurement. A context-length claim needs held-out quality evidence.

Start with the [launch guide](RUN.md). The [CUDA methods](METHODS.md) and [JAX/TPU guide](tpu/README.md) cover the individual workers. The driver performs no work on accelerators unless passed `--execute`.

## Baselines and design

| Checkpoint | Trainable parameters | Archived 2K PPL ↓ | Historical Avg-7 ↑ |
| --- | ---: | ---: | ---: |
| Koopman Mamba, f02e4a8f final | 1,501,551,805 | 9.8835 | 57.75 |
| Mamba-3 MIMO | 1,497,082,880 | 9.7044 | 56.71 |
| Mamba-3 SISO | 1,494,723,584 | 10.0578 | 56.44 |

These values are [historical references](https://github.com/anusridh97/Koopman_Mamba/blob/b26798db74b8c9985b29e85a1cb25a3ce6b9b263/docs/HANDOFF-2026-12-26-mamba3-matched.md). All three pretrained at 2,048 tokens on roughly 100B tokens. The experiment compares adaptation of existing checkpoints. Differences in data order and original optimization remain possible confounders. The separate 30B diagnostic snapshot and 1.688B peer are excluded.

For each model start a fresh AdamW for each of three arms. All arms get the same 524,288 next-token labels per update, including the labels at reset boundaries. Every fourth update is 2K replay. The remaining updates use the following windows.

| Updates | Matched reset | Direct | Progressive | Development lengths through |
| --- | ---: | ---: | ---: | ---: |
| 1–16 | 2K | 8K | 4K | 16K |
| 17–64 | 2K | 8K | 8K | 32K |
| 65–128 | 2K | 16K if selected | 16K if selected | 64K |
| 129–256 | 2K | 32K if selected | 32K if selected | 128K |
| 257–512 | 2K | 64K if selected | 64K if selected | 256K |

Split one continuous 8,193-token document into aligned inputs and labels before partitioning time. This gives four, two or one sequence during the first comparison. Use full gradients through all timesteps, including across computational tiles. Use LR 2e-5, eight warmup steps, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.1 with the branch exclusions, and global gradient clipping at 1.0. The fixed trajectory tapers to 10% of peak over steps 481–512. Shorter runs use the corresponding prefix. These are experimental defaults. The driver applies the [prespecified selection and advancement rules](RUN.md#decisions-recovery-and-results) across all three models together.

## Read the evidence

1. **Stability.** Compare absolute next-token loss on the same last 256 labels at every length and check the frozen 2K validation set. Extra history can help even when recall is weak. Inspect absolute loss if the short baseline worsens.
2. **Natural evidence.** Measure the loss with half the history minus full-history loss. Also exchange the first halves of adjacent domain-matched documents. Require a positive lower 95% bound for both the half-history gain and the swapped-prefix gain at a claimed length. Compare with a fresh 2K suffix on the same labels.
3. **Retrieval.** Insert eight account codes in real text and exchange the requested code with a foil. Both prompts share the same suffix. Score eight-way accuracy, both twins correct, exact greedy matches and the signed change in log odds. A tie counts as a miss. Inspect 5%, 25% and 45% depth and the actual lag. A 128K input at 45% depth tests about 70K tokens of retention. Repeat on dev with query-first and 32 competing records.
4. **Horizon.** Use the base checkpoint's 2K accuracy A₀ as a fixed anchor for each architecture. If A₀ is below 50%, report raw accuracy and mark the format uncalibrated. Otherwise retain consecutive doublings from 2K with accuracy A ≥ 50%, (A − 0.125)/(A₀ − 0.125) ≥ 0.8 and a positive lower 95% bound on the counterfactual margin. Report the longest passing length for base, reset and selected arms. The last tested length is a censored endpoint if it passes. Quote a multiplier only with those qualifications.
5. **Mechanism.** Split before the final 2K and independently reset the ten SKA branches, the Mamba-2 branches, SKA at indices 37 and 40, or both types. Check that resetting both reproduces the fresh suffix within numerical tolerance. Earlier layers can route information between branches, so interpret these as interventions on the trained network.

The primary final comparison is the change versus the matched reset in far-half gain for Koopman minus the same change for MIMO, at the selected training length. The driver saves the endpoint before test scoring and resamples whole document pairs 5,000 times. SISO and other lengths are secondary. A positive point estimate alone is inconclusive. For confirmation use three independent post-training document orders with a prespecified endpoint, a common held-out cohort and per-seed reporting. Bootstrap intervals across documents do not capture training-seed variability.

## Follow-up experiments

Keep external HELMET-style document QA or cloze transfer and matched RULER tasks separate. The account-code probe is a diagnostic. Require a positive causal far-evidence effect on real tasks before generalizing. A single driver run covers one data order. The optional Avg-7 hook checks short skills. It does not implement long-document QA.

If loss collapses even with unrelated prefixes, inspect recurrent precision and boundary continuity. Compare adjacent-segment state passing separately because detaching a carried state removes the gradient to an earlier write. If loss stays stable but recall drops, test competing record count, query order and a separate equal-budget arm with one in eight long updates containing supervised dependencies from held-out template families. Keep the main arms untouched.

For SKA at K=1, a fixed-feature coefficient can scale like 1/t when both moments grow linearly and the Gram matrix stays well conditioned. Test this hypothesis against changes to the output. The computational block size places no hard cutoff on the prefix. Keep γ at 1.05. The branch diagnostics for write gates, conditioning, LayerScale and factor repairs are separate from the behavioral experiment.

## Research behind the choices

- [Mamba-3, Table 4 and Figure 4](https://arxiv.org/abs/2603.15569) motivates measuring multiple retrieval difficulties. [Selection timing](https://arxiv.org/abs/2610.19709) motivates query-order controls.
- [State passing and continued training](https://arxiv.org/abs/2507.02782) and [Stuffed Mamba](https://arxiv.org/abs/2410.07145) motivate short adaptation pilots and the distinction between stability and memory capacity.
- [Long-document selection](https://arxiv.org/abs/2610.24469) and [Nemotron 3 Ultra, §2.5](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf) suggest follow-ups on document quality and short replay. Transfer to these models is unproven.
- [Oscillatory dynamics](https://arxiv.org/abs/2610.13341), [recurrent precision](https://arxiv.org/abs/2612.29580) and [HELMET](https://arxiv.org/abs/2410.02694) inform precision checks and downstream controls. The schedule, thresholds and arm selection above are proposals for this study.
