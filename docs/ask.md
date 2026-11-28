# Asking DoKernel in plain language

`dokernel.ask` connects a question in plain language to the model, through any AI model of choice.

```
question --(AI model)--> CausalQuery --(DoKernel)--> Answer --(AI model)--> sentence
```

1. A user asks: *"What caused the 10% reduction in productivity on line 4 last month?"*
2. An AI model turns the question into a `CausalQuery`, a fixed schema.
3. DoKernel answers the query and returns an `Answer`.
4. The AI model can turn the `Answer` back into a sentence.

The AI model is prohibited from seeing the rows of the table. It is shown a data dictionary only: column names, types, ranges and a few sample values.

## It works with any AI model

Nothing in `dokernel.ask` imports an AI provider's library. The contract is three pieces of plain data:

| Piece | What it is |
|---|---|
| `ask.SYSTEM` | The instructions: the rules for filling in a query, and eleven worked examples |
| `ask.user_turn(...)` | What changes per question: today's date, the table's data dictionary, the question |
| `ask.query_schema()` | The JSON Schema the reply must follow |

Supply one function that sends a prompt to your AI model and returns its reply as text:

```python
def llm(system: str, user: str, schema: dict | None) -> str:
    ...
```

When `schema` is given, the reply must be JSON that follows it: hand the schema to your provider's structured-output option, or include it in the prompt. When `schema` is `None`, the reply is ordinary prose.

Then:

```python
import pandas as pd
from dokernel import DoKernel, ask

table = pd.read_csv("plant.csv")
model = DoKernel.from_pretrained()

query, answer, sentence = ask.run(
    "What caused the 10% reduction in productivity on line 4 last month?",
    table, "productivity", llm=llm, model=model,
)
print(query.paraphrase)        # the question as the AI model understood it
print(query.clarifications)    # every assumption it made
print(answer)                  # DoKernel's answer
print(sentence)                # the answer in plain words
```

Each step is also available on its own: `ask.ask()` translates, `model.answer()` answers, `ask.narrate()` puts the answer into words.

### Check your AI model before relying on it

`ask.selftest(llm)` sends the eleven example questions through your AI model and compares the queries it returns with the expected ones. Run it once when you connect a new model.

```python
ask.selftest(llm)    # prints one line per example, returns True when all match
```

### Example: Claude

```python
import anthropic

client = anthropic.Anthropic()    # reads ANTHROPIC_API_KEY, or an `ant auth login` profile

def llm(system: str, user: str, schema: dict | None) -> str:
    extra = {"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}
    response = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",    # if a request is declined, the API retries it on a fallback model
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        **extra,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("the AI model declined the request")
    return next(block.text for block in response.content if block.type == "text")
```

The instructions doesn't change between questions, so marking them for caching makes repeated questions cheaper.

### Other AI models

Write the same three-argument function for your provider. Pass `schema` to whatever it calls structured output or JSON-schema mode. If your model has no such mode, add the schema to the prompt as text: `ask.parse_query()` checks the reply either way, tolerates a code fence around the JSON, and raises an error that names the fields at fault.

### Without any code

```bash
python -m dokernel.ask prompt plant.csv --y productivity "what caused the 10% drop on line 4 last month"
```

This prints the instructions, the question with the data dictionary, and the reply schema. Paste them into any AI model, save its reply as `query.json`, then:

```bash
python -m dokernel.ask answer plant.csv query.json
```

## What DoKernel answers

The schema names five kinds of question, so that every question is classified for what it is. The released model answers two of them.

| Task | Answered | How |
|---|---|---|
| `intervention` | Yes | The change is put to the model as a push on the treatment column |
| `attribution` | Yes | Against a baseline period, or by probing; see below |
| `direction` | Not yet | DoKernel abstains |
| `counterfactual` | Not yet | DoKernel abstains |
| `forecast` | Not yet | DoKernel abstains |

When DoKernel abstains, the `Answer` has `abstained=True` and `notes` says why. It also abstains when the query names a column the table lacks, or when too few rows match the question. It never returns a number it does not have.

### Intervention

The query's `scope` and time window pick the rows. The `intervention` becomes one change applied to every one of them:

| `kind` | The change applied |
|---|---|
| `absolute` | The magnitude, in the column's units |
| `relative` | The magnitude times the column's mean (`0.02` is 2% of the mean) |
| `set` | The magnitude minus the column's mean |
| `baseline` | The column's mean in the baseline period minus its mean in the window |

`Answer.estimate` is the predicted change in the outcome's mean, or in its total over the rows in scope when the query asks for a sum. `Answer.interval` is two standard deviations of the answer across repeated draws of the rows. It shows how steady the answer is; it is not a confidence interval.

### Attribution

**When the question gives a baseline period** ("last month", compared with the month before), DoKernel compares the two periods:

1. It measures how much the outcome changed between the baseline rows and the window rows.
2. It measures how much each candidate cause itself changed.
3. It asks the model, one column at a time, what that column's own change does to the outcome.

Each cause comes back with its `change`, its `contribution` to the outcome and its `share` of the observed change. `Answer.unexplained_share` is what the candidates leave unaccounted for.

**When the question gives no baseline period** but states the size of the change, DoKernel cannot see which column moved. It ranks the candidates by `needed_change`: how large a change in each would produce the stated change in the outcome. This names the columns that *can* produce the change, not the one that did.

In both cases, effects are total effects. A column that acts on the outcome through another column shares its credit with it, so shares need not add to 1.

## What the model does not use

- `exogenous` and `forbidden_edges`: the model takes no hints about structure. A note in the answer says when a query's hints went unused.
- Text columns: the model reads numbers only. Text covariates and text candidate causes are left out, and the answer says which.
- `RankedCause.probability`: the released model does not give a probability that a column is a cause, so the field is null.

## Changing the schema

`CausalQuery` is a public contract: every AI-model integration depends on its field names. Adding an optional field to `Answer` is safe. Renaming or removing a field of `CausalQuery`, or changing what one means, breaks existing integrations and needs a new version.
