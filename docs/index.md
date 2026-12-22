# DoKernel

A foundation model for cause and effect in tables.

DoKernel reads a table of data and answers questions about an outcome column that you choose. It needs no training on your data, and runs inference in a single forward pass.

![The sheet with the column temperature set to 75.14. A column named expected shows the predicted outcome of each row. The Effect window shows the expected mean of breakdowns, 47.53, its change, +2.56, two curves and a slider.](images/sheet_intervention.png)

## What it answers

**What will a change do?**
`intervene()` predicts how the outcome moves when one column is pushed up or down.

**What could have caused a result?**
`attribute()` pushes every other column in turn and reports how large a push on each one would produce that change.

The two questions are the same in each industry:


| Industry      | What will a change do?                                                               | What could have caused a result?                  |
| ------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------- |
| Finance       | "What happens to the default rate if we raise the interest rate by one point?"       | "What caused a 2% rise in the default rate?"      |
| Biotech       | "What happens to cell viability if we raise the dose by 10 mg?"                      | "What caused a 15% drop in cell viability?"       |
| Oil and gas   | "What happens to the output of a well if we raise the injection pressure by 50 psi?" | "What caused an 8% fall in the output of a well?" |
| Manufacturing | "What happens to the breakdown rate if we raise the temperature setting by 5?"       | "What caused a 5% drop in breakdowns?"            |
| Retail        | "What happens to weekly sales if we lower the price by 2?"                           | "What caused a 10% drop in weekly sales?"         |

## Architecture

![A transformer trains on synthetic data. With the weights frozen, it answers on real datasets that it did not see in training.](images/architecture.svg)

DoKernel is a transformer that was trained on synthetic tables only. When you use it, the weights are frozen: the model reads a real table that it did not see in training.

Each cell of the table is one token. The layers pass information between the columns of a row and between the rows of a column. For each row that it is asked about, the model returns a distribution of the outcome under a push on one column, `p(Y | X, do(X += dx))`. [How an intervention runs](intervention.md) shows how that distribution becomes an effect.

## Where to go next

- [Quickstart](quickstart.md): install DoKernel and ask the two questions.
- [How an intervention runs](intervention.md): how a question is put to the model.
- [Reading `attribute()`](attribute.md): the fields of the result.
- [What your table needs](table.md): the rules for a table, how it is prepared, and the limits.
- [The sheet and the `dok` command](app.md): DoKernel as a spreadsheet on your own machine.
- [Ask in plain language](ask.md): questions in your own words, through any AI model.
- [Model card](model_card.md): the published weights.

## Licences

| What                | Licence                                                                                                            |
| ------------------- | ------------------------------------------------------------------------------------------------------------------ |
| The code            | [Apache License 2.0](https://github.com/CausalKernelLabs/DoKernel/blob/main/LICENSE)                               |
| The trained weights | [CC BY-NC 4.0](https://github.com/CausalKernelLabs/DoKernel/blob/main/WEIGHTS_LICENSE.md): non-commercial use only |

The two are separate on purpose. You may use and change the code for any purpose. The weights may not be used commercially without a separate agreement.
