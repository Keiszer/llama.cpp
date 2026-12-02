# Inkling-2-Mini on Hexagon v81

This checkpoint is based on upstream `b12919`. It adds an HVX fast path for short FP32 depth-mixing products and two opt-in Inkling changes. For one HTP0 session, FP16 KV, and a compatible GGUF, run the built executable with the matching patched v81 DSP library.

```bash
export GGML_HEXAGON_DEVICES=1 GGML_HEXAGON_OPBATCH=1024
export GGML_HEXAGON_VMEM=3072M GGML_HEXAGON_OPLOWER=0
export LLAMA_INKLING_HTP_SMALL_KV=1 LLAMA_INKLING_HTP_STATIC_BIAS=1
llama-cli -m "$MODEL" --device HTP0 -ngl all --no-host --fit off \
  -c 1024 -b 64 -ub 64 -ctk f16 -ctv f16 -fa off --spec-type none
```

For the larger Q3_K gate/up expert variants on Hexagon v81, set `GGML_HEXAGON_MBUF=128M,508M` and `GGML_HEXAGON_DMA64=1` before launching. These values select a 128 MiB compute-buffer target and a 508 MiB static-buffer target. On the tested Glymur system, the patched DSP registered 76 extended weight mappings and six ordinary buffers in one session. The gate-only and attention-plus-gate variants completed short decode tests without additional host maps or unmaps between tokens. This requires the matching patched v81 DSP library.

Small KV buckets round the active cache span to 32 positions. Static bias preparation copies each eligible FP32 relative-position table once at model load and appends its zero sentinel. The input token embedding lookup used the CPU on the tested mixed-quant Inkling-2-Mini-Ora GGUF.

On one Fedora Snapdragon system, both changes together reproduced the prior short-dot build's full-vocabulary logits at 60 teacher-forced positions through position 518 and throughout a 160-token greedy run. Three chat prompts (creative writing, arithmetic, and Python) also matched all 96 greedy token IDs each. The new build decoded at 12.38–12.71 tokens/s on those prompts versus 11.16–11.55 tokens/s for the short-dot build. These measurements cover a 1,024-token configured context.

## Experimental Flash Attention checkpoint

Use the settings above with `LLAMA_INKLING_HTP_FLASH_BIAS=1`, `GGML_HEXAGON_FA_SELECT=2`, and `-fa on`. This graph rewrite gathers relative-position biases into a per-head mask, combines them with the attention mask, converts the result to contiguous FP16, and passes the softmax sink separately. The measured short-prompt decode trace placed all 48 Flash Attention operations on HTP0.

On the same three chat prompts this path decoded at 14.30–14.75 tokens/s. The 96-token poem matched the non-flash build. The arithmetic and Python prompts first differed at generated tokens 34 and 49. At 60 teacher-forced positions the greedy next tokens matched, but the largest measured KL divergence from the non-flash distribution was 0.025 nats. Use the non-flash branch to reproduce the reference logits on the tested inputs.
