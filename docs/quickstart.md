# Quickstart

## Install

DoKernel needs Python 3.11 or newer.

```bash
pip install git+https://github.com/CausalKernelLabs/DoKernel.git
```

This installs PyTorch, NumPy, pandas, safetensors and huggingface_hub if they are missing.

## The two questions

```python
import pandas as pd
from dokernel import DoKernel

table = pd.read_csv("machines.csv")      # one row per machine, numeric columns
model = DoKernel.from_pretrained()       # downloads the weights on first use

# What will a change do?
effect = model.intervene(table, outcome="breakdowns", column="temperature", change=5.0)
print(effect)            # the predicted move of `breakdowns`, in its own units
print(effect.effect, effect.spread)

# What could have caused a result?
causes = model.attribute(table, outcome="breakdowns", change=-0.05)   # a 5% drop
print(causes)            # one row per column, the likeliest candidates first
```

To load weights from a folder on disk instead of downloading them, pass the folder: `DoKernel.from_pretrained("path/to/release")`.

To try it without data of your own, run [`examples/quickstart.py`](https://github.com/CausalKernelLabs/DoKernel/blob/main/examples/quickstart.py). It asks the same two questions of a small simulated table, where the true effects are known and printed next to the model's answers:

```bash
python examples/quickstart.py
```
