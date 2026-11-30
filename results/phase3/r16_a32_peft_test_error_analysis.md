## Error analysis (why the metrics look the way they do)

| Finding | Value |
|---|---|
| Verdicts the model uses on answerable questions | Conditional 7, Yes 14, InsufficientEvidence 3, No 8, NotApplicable 3 |
| Verdicts given / correct | 32 / 12 |
| Informational questions answered NotApplicable | 3 of 10 |
| False refusals (total / by gate / by model) | 3 / 2 / 1 |
| False refusals with the gold section in the context | 1 of 3 |
| Answerable questions with the gold section in the top-k context | 26 of 35 |
| Strict invented-id rate | 1 of 29 = 3.4% |
| ...of which only bracket formatting | 0 |
| Invented-id rate after removing brackets | 1 of 29 = 3.4% |
| Schema failures (by rule) | 1 ({'malformed_citation_id': 1}) |
| Answers degraded to the fallback by the schema check | 1 |
| Unanswerable questions that passed the gate | t-036 (sim 0.729, model said InsufficientEvidence), t-038 (sim 0.722, model said InsufficientEvidence), t-039 (sim 0.726, model said InsufficientEvidence), t-040 (sim 0.699, model said InsufficientEvidence) |
