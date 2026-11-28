---
license: cc-by-nc-4.0
library_name: dokernel
tags:
  - causal-inference
  - tabular
  - interventions
  - foundation-model
---

# DoKernel

A foundation model for cause and effect in tables.

DoKernel reads a table of data and answers questions about an outcome column that you choose. It needs no training on your data: the table itself is the context.

- **What will a change do?** It predicts how the outcome moves when one column is pushed up or down.
- **What could have caused a result?** It reports how large a push on each column would produce a given change in the outcome.

## How to use

Install the inference code from GitHub. It needs Python 3.11 or newer.

```bash
pip install git+https://github.com/CausalKernelLabs/DoKernel.git
```

```python
import pandas as pd
from dokernel import DoKernel

table = pd.read_csv("machines.csv")      # numeric columns, no missing values
model = DoKernel.from_pretrained()       # downloads these weights

effect = model.intervene(table, outcome="breakdowns", column="temperature", change=5.0)
causes = model.attribute(table, outcome="breakdowns", change=-0.05)   # a 5% drop
```

The code and its documentation are at <https://github.com/CausalKernelLabs/DoKernel>.

## Files

| File | Contents |
|---|---|
| `model.safetensors` | The weights. The file holds numbers only; loading it cannot run code. |
| `config.json` | The shape of the network, the number of columns it reads, and the version of the preprocessing contract the weights were trained under. |

## What the model reads

- Numeric columns only. Text and categories must be encoded as numbers first.
- No missing values.
- A limited number of columns besides the outcome: `max_features` in `config.json`.

Before the model sees a table, each column is standardized, clipped, rounded to one decimal place and padded. The weights depend on exactly this preparation. `config.json` records its version, and the code refuses to load weights made for another version.

## Limits

- The model gives estimates, not proofs. Check its answers against what you know about your system, and against an experiment where the decision matters.
- It reads only the columns you give it. A cause that is not in the table cannot be accounted for.
- Effects are total effects: they include whatever the pushed column moves on its way to the outcome.
- The attribution answer names columns that can produce a change. One table does not show which column actually moved, so it cannot say which one did.

## Training

The model was trained on synthetic tables. The data generator and the training code are not part of this release.

## Licence

These weights are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use only, with credit to CausalKernelLabs. Commercial use needs a separate agreement.

The inference code on GitHub is licensed separately, under the Apache License 2.0. That licence does not extend to these weights.
