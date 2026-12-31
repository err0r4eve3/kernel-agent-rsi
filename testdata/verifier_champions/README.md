# Kernels with a known result on a GPU

`kernels.jsonl` tells the T0 linter what a real GPU said. T0 must report the errors in `errors` for each kernel, and no
others. `TestT0AgreesWithKnownGPUResults` checks this, and a new evolved rule goes live only if it rejects none of the
faster kernels.

| Rows | Content |
| --- | --- |
| 60 with `GAIN` or `PASS_FASTER` | The fastest kernel of each operator and chip (58), and two faster kernels with a real defect that their cases do not reach |
| 6 with `COMPILE_ERROR`-class or `INCORRECT`-class verdicts | Kernels that failed on the GPU for the reason that T0 names now |

| Field | Meaning |
| --- | --- |
| `operator`, `arch`, `step_id` | Operator, chip and submission in the shared dataset |
| `verdict`, `speedup` | Result on the GPU against the baseline of the campaign |
| `data_dependent_shapes` | The baseline sizes its output from input values, for example with `torch.nonzero` |
| `errors` | T0 error (rule ID and head of the message) and why it is right |

When the test fails after a change to a rule, read the kernel at the reported line. If the kernel is right, fix the
rule. If the kernel has a defect, add the error to `errors` with the reason.

`rsi harvest` lints all faster kernels of the dataset in the same way and lists in `t0_audit` those that T0 rejects
without a reason in this file.
