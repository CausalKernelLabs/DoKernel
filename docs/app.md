# DoKernel app

DoKernel comes with a small app that runs on your own machine, where a spreadsheet like interface can use to perform interventions, and effect attribution analysis

## To start

```bash
pip install git+https://github.com/CausalKernelLabs/DoKernel.git
dok serve examples/your_data.csv
```

`dok serve` starts a server on `127.0.0.1` and opens the sheet in your browser. The weights are downloaded on first use from hugging face. Press Ctrl+C in the shell to stop it.


| Option                             | Meaning                                                                                   |
| ---------------------------------- | ----------------------------------------------------------------------------------------- |
| `--weights <folder or repository>` | Weights to load. Default: the published weights. The variable `DOK_WEIGHTS` does the same |
| `--device cpu`                     | Where the model runs. Default: the fastest device found                                   |
| `--port 8765`                      | The port of the server                                                                    |
| `--no-browser`                     | Do not open a browser                                                                     |




## The table

Open a CSV file with named columns. You can also drop a CSV on the sheet.

- **The outcome** is the last numeric column, or the one you name: `dok open machines.csv --outcome breakdowns`.
- **Numeric columns** are read by the model.
- **Text columns** are shown but not read. Encode them as numbers first if the model should use them.
- **Rows with a missing value** in a column the model reads are left out, and the answer says how many.



## Questions that can be asked


| In the sheet                                    | In a shell              | What you get                                                                |
| ----------------------------------------------- | ----------------------- | --------------------------------------------------------------------------- |
| Row 2, under the column names                   | `dok influence`         | For each column, what one standard deviation more of it does to the outcome |
| Select a column, **Intervene**, move the slider | `dok do temperature=75` | What setting the column to that value does to the outcome                   |
| Select a column, **Suppress**                   | `dok suppress humidity` | The same questions, with that column left out of what the model reads       |
| Drag over rows, **Explain shift**               | not in `dok` yet        | Which columns moved the outcome in those rows, compared with all other rows |


`dok restore humidity` puts a column back. **Reset** in the sheet clears the intervention and restores every column.

## Explain a shift

Use this when the outcome is different in a part of the table, for example lower in the rows of last month, and you want to know which columns moved it.

1. Select the rows: drag over their cells or their row numbers, or press the first row and then press the last row with Shift held down.
2. Choose **Explain shift**. All other rows become the baseline.

The **Shift** window shows the mean of the outcome in the selected rows and its change from the baseline rows. Below that, each column gets its part of the change:

- The small number beside a column's name is the column's own change: its mean in the selected rows minus its mean in the baseline rows.
- The number on the right is what the model says that change does to the outcome. The model is asked on the baseline rows, one column at a time. The percentage is that part as a share of the change.
- **Not explained** is what is left of the change when every part is taken away. A cause that is not a column in the table ends up here.

Row 2 of the sheet shows the same parts as bars. While the command is on, a new selection gives a new answer, and **Suppress** leaves a column out of the question. Press **Explain shift** again, or Escape on a row number, to go back.

Three things to keep in mind:

- A column that acts through another column shares its part with it, so the parts need not add up to the change.
- Rows taken by chance also differ from the rest. The window says by how much, and says so when the change is no larger than that. Shares are not shown for a change that small.
- At least 10 baseline rows are needed.

From Python, `dokernel.ask` answers the same question for a time window against a baseline period.

## Reading the numbers

- **The big number** in the Effect window is the expected mean of the outcome with the column set. The pill next to it is the change from the observed mean.
- **"Across repeats"** is a band, not a confidence interval. The question is asked three times on different draws of the rows; the band is two standard deviations of those answers either side.
- **The two curves** presented are the model's predicted spread of the outcome for the rows it was asked about.
- **The** `expected` **column** holds, for each row on screen, the outcome the model predicts for that row with the column set. The small number beside it is the move from what the model predicts for the row as it is.
- **Influence** is in standard deviations of the outcome, so columns can be compared. The width of each curve is the spread across repeats.

These are the model's estimates, not proofs. They read only the columns in the table, so a cause that is missing cannot be accounted for.

## `#ABSTAIN`

The model answers `#ABSTAIN` when it cannot be asked, and says why:

- the column is text,
- the value lies outside the column's data,
- the table has fewer than 10 usable rows,
- the value is further from some rows than the model can read,
- the model cannot tell which of the column and the outcome moves the other.

For the last reason the model is asked two questions on the same rows: a push of the column, and the same push of the outcome. If one of the two moves the other, only one answer is a true move. A model that reads only the link between the two columns gives about the same size to both. So when the larger answer is less than 1.5 times the smaller, the sheet does not give an effect. The message shows the two answers. The two answers do not depend on the value that you set, so a column that abstains for this reason abstains for every value, until the outcome or the suppressed columns change. The Influence list uses the same check: such a column shows `#ABSTAIN` there and has no curve. From Python, `DoKernel.two_way()` gives the two answers and the verdict for one column, and `DoKernel.two_ways()` for several.

In a shell, `dok` then exits with code 3, so a script can branch on it. A mistake in the command (an unknown column, a missing value) exits with code 2.

## Where things are kept

`dok` remembers the open file, the outcome, the suppressed columns and the last intervention in `~/.dokernel/session.json`, so separate commands continue from one another and the sheet opens where you left off. A dropped file is saved under `~/.dokernel/files/`. Set `DOK_HOME` to use another folder.

The server answers only requests from the machine it runs on.

## Limits

- The sheet is read-only: cells cannot be edited and formulas cannot be typed yet.
- The Influence and Compare tabs are not built yet.
- **Explain shift** is in the sheet only: `dok` has no command for it yet.
- A sheet that is open does not follow a `dok` command run in a shell until it is reloaded.
- A table can have at most as many numeric columns, besides the outcome, as the weights read (59 for the published weights). Further columns are not read.

