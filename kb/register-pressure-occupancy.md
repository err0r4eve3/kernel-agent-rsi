---
id: register-pressure-occupancy
title: Register Pressure, Spill Elimination, and 3-Limit Occupancy
backend: generic
tags: [registers, spill, lmem, occupancy, ptxas, waves]
card_type: technique-card
status: validated
verified: 2026-12-26
portable_scope: dsl_portable
boundary: "Do not cap registers aggressively when it introduces local-memory spill traffic on latency-bound loops."
---

# Register Pressure and Occupancy

Check `ptxas -v` before chasing occupancy:
- Any non-zero `spill stores` / `spill loads` (`lmem > 0`) hurts much more than moderate occupancy loss.
- First eliminate spills by shrinking tile accumulator dimensions, narrowing loop-carried temporaries, or splitting stages.
- Next evaluate the 3-limit resident CTA count (`threads`, `registers`, `shared_memory`) and the single-wave criterion (`waves = grid_ctas / (num_cus * resident_ctas_per_cu)`).
- Avoid adding `__launch_bounds__` blindly; forcing fewer registers often induces silent local-memory spilling.
