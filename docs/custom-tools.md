# Test your own tools

Put your tools and questions in a folder, called a pack. All five frameworks then run them, and you see the same
time, token and cost breakdown as for the built-in questions.

**Use test data.** Every question runs at least once per framework, so a tool that sends an email would send five.
The check command and the server's start-up also call your tools. Loading a pack runs its `tools.py` on your
computer, so only load packs you trust.

## 1. Copy the example

```bash
cp -r packs/shop packs/mine         # Windows: xcopy /E /I packs\shop packs\mine
```

## 2. Write your tools in `tools.py`

```python
SYSTEM_PROMPT = "You are a support assistant for an online shop."   # optional

def get_order(order_id: str) -> dict:
    """Look up one order.

    Args:
        order_id: The order number, e.g. A17
    """
    return ORDERS[order_id]
```

- Every function whose name doesn't start with `_` becomes a tool. Imported functions don't.
- Each tool needs a docstring, and a type hint on every parameter. That is what the model sees.
- Results that aren't text are turned into JSON, the same way for every framework.
- The file is loaded again for every run. Data kept in it starts fresh each time; files and databases don't.
- `async` functions aren't supported yet.

## 3. Write your questions in `questions.json`

```json
[
  {
    "text": "Order B02 arrived broken. Refund it in full and tell me the amount.",
    "expected": "refunds 45.25 dollars for B02",
    "checks": [
      {"type": "tool_called", "tool": "refund_order", "args": {"order_id": "B02", "amount": 45.25}},
      {"type": "contains_number", "value": 45.25, "tolerance": 0.005}
    ],
    "example": {
      "calls": [
        {"tool": "get_order", "args": {"order_id": "B02"}, "returns": "45.25"},
        {"tool": "refund_order", "args": {"order_id": "B02", "amount": 45.25}, "returns": "refunded"}
      ],
      "answer": "I refunded order B02 in full: $45.25."
    }
  }
]
```

`example` is one good way to answer the question. It tests your tools and your checks, and it is what the dry run
replays. The model never sees it, and it may solve the question another way.

- `returns`: text the result must contain (optional).
- `raises`: use this instead when the tool should fail, with text the error must contain.

| Check | Passes when |
|---|---|
| `contains_number` with `value`, `tolerance` | the answer has a number within the tolerance |
| `contains_text` with `any` | the answer has at least one of the texts; upper and lower case are the same |
| `regex` with `pattern` | the pattern is found in the answer |
| `tool_called` with `tool`, optional `args` | that tool ran without an error, with those arguments |
| `no_tool` | no tool was used |
| `min_words` with `value` | the answer has at least that many words |
| `not_truncated` | the answer wasn't cut off by `max_tokens` |
| `no_crash` | the framework finished the run |

If a tool raises an exception, the framework gets it as it is, as it would in your app. To send the model an error
text instead, add `"raise_tool_errors": false` to the question.

## 4. Check it for free

```bash
python check_pack.py packs/mine
```

This makes no API calls. It reports mistakes with their line number, runs your example calls, shows what the model
will see, and does a dry run in all five frameworks. It also refuses checks that an empty answer would pass.

## 5. Run it

```bash
python request_diff.py --pack packs/mine
```

Your questions are selected as "Your pack". When a run fails, the page says why:

| Label | Meaning |
|---|---|
| Tool error | your tool raised an exception and the framework stopped |
| Framework error | the framework itself failed |
| API error | the request to Claude failed, for example because of a wrong key |
| Cut off | the answer hit the framework's `max_tokens` |
| Wrong answer | the run finished, but a check failed |
