<div align="center">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CausalKernelLabs/.github/HEAD/profile/assets/mark_on_dark.svg">
<img src="https://raw.githubusercontent.com/CausalKernelLabs/.github/HEAD/profile/assets/mark.svg" width="96" height="96" alt="DoKernel">
</picture>
<h1>DoKernel</h1>
<p>A foundation model for cause and effect in tables.</p>
</div>

DoKernel reads a table of your data and answers questions about an outcome column that you choose. It needs no training on your data: the table itself is the context.

This repository holds the inference code. The trained weights are published separately on Hugging Face.

## What it answers

**What will a change do?**
"What happens to the breakdown rate if we raise the temperature setting by 5?"
`intervene()` predicts how the outcome moves when one column is pushed up or down.

**What could have caused a result?**
"What could cause a 5% drop in breakdowns?"
`attribute()` pushes every other column in turn and reports how large a push on each one would produce that change.

## Install

DoKernel needs Python 3.11 or newer.

```bash
pip install git+https://github.com/CausalKernelLabs/DoKernel.git
```

This installs PyTorch, NumPy, pandas, safetensors and huggingface_hub if they are missing.

## Quickstart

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

To try it without data of your own, run [`examples/quickstart.py`](examples/quickstart.py). It asks the same two questions of a small simulated table, where the true effects are known and printed next to the model's answers:

```bash
python examples/quickstart.py
```

## The sheet and the `dok` command

DoKernel also runs as a spreadsheet on your own machine, and as a command for your shell:

```bash
dok serve examples/machines.csv     # opens the sheet in your browser
dok do temperature=75               # the same question from a shell
```

Select a column in the sheet and choose **Intervene** to see what setting it does to the outcome, or **Suppress** to leave it out. [docs/app.md](docs/app.md) explains each number.

## Ask in plain language, through any AI model

`dokernel.ask` lets a user ask in their own words. An AI model of your choice turns the question into a fixed query schema, DoKernel answers the query, and the AI model can put the answer back into a sentence.

```python
from dokernel import DoKernel, ask

query, answer, sentence = ask.run(
    "What caused the 10% reduction in productivity on line 4 last month?",
    table, "productivity", llm=llm, model=DoKernel.from_pretrained(),
)
```

`llm` is one function you write, which sends a prompt to your AI model: `llm(system, user, schema) -> str`. Nothing in DoKernel imports an AI provider's library, so any model that can return JSON for a schema will do. The AI model sees a data dictionary of your table, never its rows.

The schema names five kinds of question. The released model answers `intervention` and `attribution`; for `direction`, `counterfactual` and `forecast` it abstains and says so instead of guessing. See [docs/ask.md](docs/ask.md) for the schema, a worked example and how each answer is computed.

## How a question is asked

Both functions put the question to the model in the same way:

1. Up to `max_rows` rows of your table (512 by default) are drawn as the pool.
2. A share of the pool (`hide`, 20% by default) has its outcome hidden. Those rows are asked; the rest are the evidence the model reads.
3. The asked rows are answered twice: as they are, and under the push `do(column += change)`.
4. The difference between the two answers, averaged over the asked rows, is the effect of the push.

The question is repeated on fresh draws (`repeats`, 3 by default) and the answers are averaged. `spread` reports how much they disagree. Pass `seed` to make a run repeatable.

The effect is the model's estimate of the **total effect**: it includes whatever the pushed column moves on its way to the outcome.

## Reading `attribute()`

`attribute()` returns one row per column:

| Field | Meaning |
|---|---|
| `needed_change` | The push on this column, in its own units, that moves the outcome by the requested amount |
| `needed_change_sd` | The same push in the column's standard deviations |
| `reachable` | Whether any tried push reaches the requested change |
| `effect_per_unit` | The outcome's move per unit of the column |
| `effect_per_sd` | The outcome's move per standard deviation of the column |
| `largest_move` | The largest move toward the request that any tried push produced |
| `spread` | How much `effect_per_sd` varies across the repeats |

Columns are ranked by the smallest push needed. A column that reaches the change with a small, ordinary move is a likelier explanation than one that needs an extreme one.

Read the result for what it is:

- **It finds candidates, not culprits.** It says which columns *can* produce the change according to the model. One table does not show which column actually moved, so it cannot say which one *did*.
- **Chains share credit.** Effects are total effects. If column A acts on the outcome through column B, both appear, for the same underlying path.
- **A relative change is a share of the mean.** `change=-0.05` asks for a move of -5% of the outcome's mean. For an outcome whose mean is zero, give the change in the outcome's own units with `relative=False`.

## What your table needs

- **Numbers only.** Encode text and categories as numbers first, or leave those columns out with `columns=[...]`.
- **No missing values.** Drop or fill them first. The model has no notion of a missing value, so they are refused rather than guessed.
- **A limited number of columns.** `model.max_features` is the most columns, besides the outcome, that the loaded weights can read.
- **At least 10 rows.** More evidence gives steadier answers.
- **Pushes within range.** A push larger than `model.bound` standard deviations of its column is refused.

Columns that hold only 0s and 1s can be spread into continuous values before asking, with `dokernel.to_continuous(table)`. This is optional and is never applied for you.

## How a table is prepared

Before the model sees a table, each column is standardized, clipped, rounded to one decimal place and padded to the model's width. The released weights were trained on tables prepared in exactly this way, so the steps are fixed by a written contract in [`dokernel/preprocessing/contract.py`](dokernel/preprocessing/contract.py) and guarded by tests that fail if the output ever changes. See [CONTRIBUTING.md](CONTRIBUTING.md) before touching that code.

## Limits

DoKernel gives estimates, not proofs. It reads only the columns you give it, so a cause that is not in the table cannot be accounted for. Check its answers against what you know about your system, and against an experiment where the decision matters.

## Tests

```bash
pip install -e ".[test]"
python -m pytest
```

The tests run on small untrained networks and need neither weights nor a network connection.

## Benchmarks

The folder [`benchmarks/`](benchmarks/README.md) scores the weights on public datasets where the effect of an intervention is known, next to standard baselines. The benchmarks run on this package, so they are also how to show that a change to the code improves the answers.

## Licences

| What | Licence |
|---|---|
| The code in this repository | [Apache License 2.0](LICENSE) |
| The trained weights | [CC BY-NC 4.0](WEIGHTS_LICENSE.md): non-commercial use only |

The two are separate on purpose. You may use and change the code for any purpose. The weights may not be used commercially without a separate agreement.

## Contributing

Contributions to the inference code, the benchmarks, the tests and the documentation are welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md). Training code and training data are not part of this repository.
