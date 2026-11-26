## Error analysis (why the metrics look the way they do)

| Finding | Value |
|---|---|
| Verdicts the model uses on answerable questions | InsufficientEvidence 15, Yes 20 |
| Verdicts given / correct | 20 / 4 |
| Informational questions answered NotApplicable | 0 of 10 |
| False refusals (total / by gate / by model) | 15 / 2 / 13 |
| False refusals with the gold section in the context | 9 of 15 |
| Answerable questions with the gold section in the top-k context | 26 of 35 |
| Strict invented-id rate | 12 of 37 = 32.4% |
| ...of which only bracket formatting | 10 |
| Invented-id rate after removing brackets | 2 of 37 = 5.4% |
| Schema failures (by rule) | 9 ({'malformed_citation_id': 9}) |
| Answers degraded to the fallback by the schema check | 9 |
| Unanswerable questions that passed the gate | t-036 (sim 0.729, model said Yes), t-038 (sim 0.722, model said InsufficientEvidence), t-039 (sim 0.726, model said Yes), t-040 (sim 0.699, model said InsufficientEvidence) |
