# Reading `attribute()`

`attribute()` returns one row per column:


| Field              | Meaning                                                                                   |
| ------------------ | ----------------------------------------------------------------------------------------- |
| `needed_change`    | The push on this column, in its own units, that moves the outcome by the requested amount |
| `needed_change_sd` | The same push in the column's standard deviations                                         |
| `reachable`        | Whether any tried push reaches the requested change                                       |
| `effect_per_unit`  | The outcome's move per unit of the column                                                 |
| `effect_per_sd`    | The outcome's move per standard deviation of the column                                   |
| `largest_move`     | The largest move toward the request that any tried push produced                          |
| `spread`           | How much `effect_per_sd` varies across the repeats                                        |


Columns are ranked by the smallest push needed. A column that reaches the change with a small, ordinary move is a likelier explanation than one that needs an extreme one.

Read the result for what it is:

- **It finds candidates, not culprits.** It says which columns *can* produce the change according to the model. One table does not show which column actually moved, so it cannot say which one *did*.
- **Chains share credit.** Effects are total effects. If column A acts on the outcome through column B, both appear, for the same underlying path.
- **A relative change is a share of the mean.** `change=-0.05` asks for a move of -5% of the outcome's mean. For an outcome whose mean is zero, give the change in the outcome's own units with `relative=False`.
