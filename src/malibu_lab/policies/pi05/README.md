# `malibu_lab.policies.pi05`: pi0.5

Our own PyTorch implementation of pi0.5, built from Hugging Face's SigLIP and Gemma modules. It
loads the public [`lerobot/pi05_base`](https://huggingface.co/lerobot/pi05_base) weights and
implements the `Policy` interface (`../base.py`) the trainer uses: `compute_loss(batch)`.
Training lives in [`../../training/`](../../training/README.md).

## Data flow

```
front image ─┐                                         ┌──────────── backbone (frozen) ─────────────┐
wrist image ─┼─► SigLIP ─► projector ─► 2 × 256 tokens ┤                                            │
             │                                         │  Gemma 2B: 18 layers, bidirectional over   │
prompt ──────┴─► tokenizer ─► embed × √2048 ─► T tokens┤  the prefix; keeps every layer's K and V   │
"Task: put the red cube in the box, State: 12 200 …;   └──────────────────┬─────────────────────────┘
 \nAction: "                                                              │ K/V cache, per layer
                                                                          ▼
noisy action chunk x_t (50 × 32) ─► action_in_proj ─► 50 tokens ─► action expert (Gemma 300M, 18
                                                                   layers, attends to cache + itself)
time t ─► sinusoid ─► time MLP ─► c ──── modulates every expert norm ──┘          │
                                                                                  ▼
                                                      action_out_proj ─► velocity v (50 × 32)
```

## Components

| Part | Size | Trained? |
| --- | --- | --- |
| SigLIP vision encoder: 224 px image → 256 patch tokens of width 1152 (27 layers) | 412M | frozen |
| Projector: 1152 → 2048 | 2M | frozen |
| Gemma 2B language model: 18 layers, width 2048, 8 query heads sharing 1 key/value head | 2.5B (incl. 527M embedding) | frozen |
| Action expert: 18 layers, width 1024, same head layout, adaptive norms | 428M | **trained** |
| `action_in_proj`, `action_out_proj`, `time_mlp_in`, `time_mlp_out` | 2M | **trained** |

The robot state is not a separate input: it is normalised to `[-1, 1]`, binned into 256 levels and
written into the prompt as numbers (`tokenizer.py`). Images are resized to 224 px and scaled to
`[-1, 1]`; state and actions are normalised with per-dimension 1st/99th percentiles
(`normalize.py`).

## Flow matching (the training objective)

Think of it as a diffusion model with a straight-line noise path. For a clean action chunk `a`,
noise `ε ~ N(0, I)` and a time `t ∈ (0, 1]`:

- input: `x_t = t·ε + (1 − t)·a` (t = 1 is pure noise, t = 0 the clean chunk);
- target: the velocity `ε − a`, constant along that line;
- loss: `MSE(v_θ(x_t, t, observation), ε − a)` over the real action dimensions.

`t` is drawn from `Beta(1.5, 1)`, skewed toward the noisy end where the task is hardest. At
inference (a later step) the policy starts from noise at `t = 1` and takes 10 Euler steps
`x ← x − 0.1·v` down to `t = 0`, giving a chunk of 50 actions (2.5 s at 20 Hz).

## Attention and the K/V cache

All 18 layers attend jointly: each layer concatenates the backbone's and the expert's queries, keys
and values. The mask is block-shaped:

- prefix tokens (images + prompt) see every real prefix token, but never the actions;
- action tokens see every real prefix token and all 50 action tokens.

Because the prefix never looks at the actions and the backbone is frozen, the backbone's keys and
values do not depend on the actions at all. So `encode_prefix` runs the backbone once, under
`torch.no_grad()`, and keeps them (`PrefixCache`); the expert then attends to
`[cached prefix K/V ; its own K/V]`. This is exactly equal to joint attention
(`tests/test_pi05_model.py` checks it against a naive joint implementation). It stores no
activations for 2.6B parameters, and it is the same cache inference reuses across the 10
denoising steps. Rotary positions continue across the boundary: the first action token's position
is the number of real prefix tokens.

## Adaptive RMSNorm and gated residuals

The expert's norms are FiLM-style. A dense layer maps the time embedding `c` to
`[scale, shift, gate]`:

```
h, gate = rms_norm(x) · (1 + scale) + shift,  gate
x       = x + attention(h) · gate        (same pattern around the MLP)
```

So the noise level `t` modulates every layer: early in denoising (large `t`) the expert can act
very differently from the final refinement steps.

## Module tree and weight loading

Attribute paths mirror the checkpoint's tensor names, so loading is a name-for-name copy
(`weights.py`, streamed tensor by tensor to keep peak RAM near the model size):

```
Pi05Policy
├── paligemma_with_expert            PaliGemmaWithExpert (backbone.py)
│   ├── paligemma                    stock HF PaliGemmaForConditionalGeneration
│   │   ├── model.vision_tower       SigLIP
│   │   ├── model.multi_modal_projector.linear
│   │   ├── model.language_model     Gemma 2B
│   │   └── lm_head                  tied to embed_tokens; never called
│   └── gemma_expert.model           ExpertTransformer (expert.py): layers, norm
├── action_in_proj, action_out_proj
└── time_mlp_in, time_mlp_out
```

The file has one tensor we skip (`gemma_expert.lm_head`, unused) and stores the tied text
embedding only as `paligemma.lm_head.weight`.

## Stock transformers vs ours

| From `transformers` (weights and modules) | Written here |
| --- | --- |
| SigLIP encoder, PaliGemma projector | Calling them without stock PaliGemma's `÷√2048` on image tokens |
| Gemma embedding, attention projections, gated MLP, RMSNorm, rotary embedding | The layer loop with the prefix K/V cache (stock Gemma would scale *all* inputs by √2048) |
| | `AdaRMSNorm`, gated residuals, expert layers, joint attention (`layers.py`, `expert.py`) |
| | Time embedding, flow-matching loss, prompt and normalisation |

LeRobot's own pi05 needs openpi's *patched* transformers for the adaptive norms; ours runs on
stock transformers. `tests/test_pi05_parity.py` compares the two on the real weights (it needs a
reference file from `scripts/pi05_reference.py`, run on the GPU machine).
