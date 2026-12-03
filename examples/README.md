# Examples for `itemtriage run`

| file | what it is |
|---|---|
| `items.jsonl` | 20 hand-written multiple-choice items in 4 strata, schema version 1 |
| `panel.local.yaml` | a confidential panel: two local models on your own GPU, so no item leaves the machine |
| `panel.fake.yaml` | a test-only panel for a CPU smoke run. Its fake provider treats an option whose text is "right" as true, so on these items its ranking means nothing |

`key` is the 0-based index into `options`.

## Planted wrong keys

Two items carry a wrong key on purpose, so a run has something real to find:

- `chem-04` asks how many protons a carbon atom has. Its key is 3, which points to "12". The answer is 6, at
  index 1.
- `math-05` asks for 15% of 200. Its key is 0, which points to "15". The answer is 30, at index 2.

The other 18 keys are correct.

## Outcome

<!-- outcome:start -->
Measured on one real run of `panel.local.yaml`, committed in `examples/output/`. With 20 items and a 10% budget, the run flags 2 items.

- `chem-04` was flagged at rank 1. qwen2.5-1.5b picked "4", phi-3.5-mini picked "4".
- `math-05` was flagged at rank 2. qwen2.5-1.5b picked "45", phi-3.5-mini picked "30".

Flagging means the panel rejects the key. It does not mean the panel found the right answer, so the reviewer still decides.
<!-- outcome:end -->

To run it yourself (it needs a GPU and the two model downloads):

```bash
python3 -m itemtriage.cli run --items examples/items.jsonl --panel examples/panel.local.yaml --out run1
```
