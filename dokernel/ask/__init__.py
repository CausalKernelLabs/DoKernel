"""Ask DoKernel in plain language, through any AI model.

A user asks a question about their table. An AI model of choice turns the
question into a CausalQuery, a fixed schema. DoKernel answers the query. The AI
model can then put the answer back into a sentence.

    question --(AI model)--> CausalQuery --(DoKernel)--> Answer --(AI model)--> sentence

The contract with the AI model is three pieces of plain data, which you can
hand to any of them:

    SYSTEM            the rules and eleven worked examples
    user_turn(...)    today's date, the table's data dictionary, the question
    query_schema()    the JSON Schema the reply must follow

and a function, which sends a prompt to your AI model:

    def llm(system: str, user: str, schema: dict | None) -> str: ...

    from dokernel import DoKernel, ask
    query, answer, sentence = ask.run("What happens to revenue if we raise ad spend by 2%?",
                                      table, "revenue", llm=llm, model=DoKernel.from_pretrained())

Without an AI model at hand, `python -m dokernel.ask prompt ...` prints the
three pieces to paste into any chat, and `python -m dokernel.ask answer ...`
runs the query it returns.
"""

from .prompt import EXAMPLES, RULES, SYSTEM, Example, describe, user_turn
from .run import LLM, NARRATOR, answer, ask, in_period, in_scope, narrate, narration, parse_query, run, selftest
from .schema import ANSWERED, Answer, CausalQuery, Edge, Filter, Intervention, RankedCause, TimeScope, query_schema

__all__ = [
    "ANSWERED",
    "Answer",
    "CausalQuery",
    "EXAMPLES",
    "Edge",
    "Example",
    "Filter",
    "Intervention",
    "LLM",
    "NARRATOR",
    "RULES",
    "RankedCause",
    "SYSTEM",
    "TimeScope",
    "answer",
    "ask",
    "describe",
    "in_period",
    "in_scope",
    "narrate",
    "narration",
    "parse_query",
    "query_schema",
    "run",
    "selftest",
    "user_turn",
]
