# What your table needs

- **Numbers only.** Encode text and categories as numbers first, or leave those columns out with `columns=[...]`.
- **No missing values.** Drop or fill them first. The model has no notion of a missing value, so they are refused rather than guessed.
- **A limited number of columns.** `model.max_features` is the most columns, besides the outcome, that the loaded weights can read.
- **At least 10 rows.** More evidence gives steadier answers.
- **Pushes within range.** A push larger than `model.bound` standard deviations of its column is refused.

Columns that hold only 0s and 1s can be spread into continuous values before asking, with `dokernel.to_continuous(table)`. This is optional and is never applied for you.

## How a table is prepared

Before the model sees a table, each column is standardized, clipped, rounded to one decimal place and padded to the model's width. The released weights were trained on tables prepared in exactly this way, so the steps are fixed by a written contract in [`dokernel/preprocessing/contract.py`](https://github.com/CausalKernelLabs/DoKernel/blob/main/dokernel/preprocessing/contract.py) and guarded by tests that fail if the output ever changes. See [CONTRIBUTING.md](https://github.com/CausalKernelLabs/DoKernel/blob/main/CONTRIBUTING.md) before touching that code.

## Limits

DoKernel gives estimates, not proofs. It reads only the columns you give it, so a cause that is not in the table cannot be accounted for. Check its answers against what you know about your system, and against an experiment where the decision matters.
