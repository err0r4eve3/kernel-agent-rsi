---
id: zoo-online-softmax-attention
title: Kernel Zoo — Online Softmax Flash-Style Attention
backend: generic
tags: [attention, softmax, flash, online-softmax, causal, kv-tile]
card_type: technique-card
status: measured
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not apply online softmax rescaling when attention logits are masked entirely to -inf without an empty-row guard."
when_guard: "op_class in ['attention', 'other']"
---

# Kernel Zoo: Online Softmax Attention

Canonical fused attention skeleton:
1. Keep running `(m_i, l_i, acc_i)` in registers per query row in FP32.
2. Stream K/V tiles (`BLOCK_N`) through shared memory / SRAM without materializing the full `[S, S]` score matrix in HBM.
3. Rescale `acc_i *= exp(m_prev - m_new)` and update `l_i = l_i * exp(m_prev - m_new) + sum(p_ij)`.
4. Divide `acc_i / l_i` once at epilogue.
5. Oracle check: always include high-variance `scale=1.0` probes, `NaN`-poisoned output buffers, and algebraic `V -> -V` linearity checks.
