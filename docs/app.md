# The sheet and the `dok` command

DoKernel comes with a small app that runs on your own machine: a spreadsheet page, a terminal page, and a `dok` command for your shell. All three ask the same model the same questions. Your table and the model stay on your machine.

## Start it

```bash
pip install git+https://github.com/CausalKernelLabs/DoKernel.git
dok serve examples/machines.csv
```

`dok serve` starts a server on `127.0.0.1` and opens the sheet in your browser. The weights are downloaded on first use. Press Ctrl+C in the shell to stop it.

| Option | Meaning |
|---|---|
| `--weights <folder or repository>` | Weights to load. Default: the published weights. The variable `DOK_WEIGHTS` does the same |
| `--device cpu` | Where the model runs. Default: the fastest device found |
| `--port 8765` | The port of the server |
| `--no-browser` | Do not open a browser |

## The table

Open a CSV file with named columns. You can also drop a CSV on the sheet.

- **The outcome** is the last numeric column, or the one you name: `dok open machines.csv --outcome breakdowns`.
- **Numeric columns** are read by the model.
- **Text columns** are shown but not read. Encode them as numbers first if the model should use them.
- **Rows with a missing value** in a column the model reads are left out, and the answer says how many.

## The three questions

| In the sheet | In a shell | What you get |
|---|---|---|
| Row 2, under the column names | `dok influence` | For each column, what one standard deviation more of it does to the outcome |
| Select a column, **Intervene**, move the slider | `dok do temperature=75` | What setting the column to that value does to the outcome |
| Select a column, **Suppress** | `dok suppress humidity` | The same questions, with that column left out of what the model reads |

`dok restore humidity` puts a column back. **Reset** in the sheet clears the intervention and restores every column.

## Reading the numbers

- **The big number** in the Effect window is the expected mean of the outcome with the column set. The pill next to it is the change from the observed mean.
- **"Across repeats"** is a band, not a confidence interval. The question is asked three times on different draws of the rows; the band is two standard deviations of those answers either side.
- **The two curves** are the model's predicted spread of the outcome for the rows it was asked about, as they are and with the column set.
- **The `expected` column** holds, for each row on screen, the outcome the model predicts for that row with the column set. The small number beside it is the move from what the model predicts for the row as it is.
- **Influence** is in standard deviations of the outcome, so columns can be compared. The width of each curve is the spread across repeats.

These are the model's estimates, not proofs. They read only the columns in the table, so a cause that is missing cannot be accounted for.

## `#ABSTAIN`

The model answers `#ABSTAIN` when it cannot be asked, and says why:

- the column is text,
- the value lies outside the column's data,
- the table has fewer than 10 usable rows,
- the value is further from some rows than the model can read.

In a shell, `dok` then exits with code 3, so a script can branch on it. A mistake in the command (an unknown column, a missing value) exits with code 2.

## Where things are kept

`dok` remembers the open file, the outcome, the suppressed columns and the last intervention in `~/.dokernel/session.json`, so separate commands continue from one another and the sheet opens where you left off. A dropped file is saved under `~/.dokernel/files/`. Set `DOK_HOME` to use another folder.

The server answers only requests from the machine it runs on.

## Limits

- The sheet is read-only: cells cannot be edited and formulas cannot be typed yet.
- The Influence and Compare tabs are not built yet.
- A sheet that is open does not follow a `dok` command run in a shell until it is reloaded.
- A table can have at most as many numeric columns, besides the outcome, as the weights read (59 for the published weights). Further columns are not read.
