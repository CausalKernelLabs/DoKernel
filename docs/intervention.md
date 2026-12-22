# How an intervention runs

![Rows of a table are split into evidence rows, which keep their outcome, and asked rows, whose outcome is hidden. DoKernel reads the evidence and answers the asked rows two times: as they are, and with one column pushed. The difference between the two answers is the effect.](images/intervention.svg)

`intervene()` and `attribute()` put the question to the model in the same way:

1. Up to `max_rows` rows of your table (512 by default) are drawn as the pool.
2. A share of the pool (`hide`, 20% by default) has its outcome hidden. Those rows are asked; the rest are the evidence the model reads.
3. The asked rows are answered twice: as they are, and under the push `do(column += change)`.
4. The difference between the two answers, averaged over the asked rows, is the effect of the push.

The question is repeated on fresh draws (`repeats`, 3 by default) and the answers are averaged. `spread` reports how much they disagree. Pass `seed` to make a run repeatable.

The effect is the model's estimate of the **total effect**: it includes whatever the pushed column moves on its way to the outcome.

The sheet and `dok do` set a column to a value instead of pushing it by an amount. For the model that is the same question: asked rows with similar values are pushed together, by the distance from their mean value to the set value.
