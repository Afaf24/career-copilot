| Configuration | n | Page Hit@5 | Page MRR | Phrase Hit@5 | Phrase P@5 | Avg sec |
|---|---|---|---|---|---|---|
| fixed 600/100 | hybrid+rerank | rewrite | 18 | 0.72 | 0.53 | 0.83 | 0.36 | 4.0 |
| recursive 1000/150 | hybrid+rerank | rewrite | 18 | 0.78 | 0.62 | 0.94 | 0.41 | 3.3 |
| recursive | dense only | rewrite | 18 | 0.89 | 0.64 | 0.94 | 0.41 | 1.9 |
| recursive | hybrid, no rerank | rewrite | 18 | 0.89 | 0.70 | 0.94 | 0.38 | 1.6 |
| recursive | dense + rerank | rewrite | 18 | 0.78 | 0.62 | 0.94 | 0.41 | 3.2 |
| recursive | hybrid+rerank | NO rewrite | 18 | 0.83 | 0.70 | 0.94 | 0.44 | 4.0 |