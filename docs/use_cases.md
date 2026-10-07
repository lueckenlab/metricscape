# Use cases

Each use case forces a series of datasets that differ in one dataset characteristic (or two), scores integrations of
known quality and the OpenProblems controls with the scIB metrics ({mod}`metricscape.metrics`, requires
`pip install metricscape[scib]`), and asks how the metrics behave across that search space. The questions follow the
literature on scIB metric limitations; the results are from the executed notebooks.

| Use case | Characteristic varied | Main finding |
|---|---|---|
| [Batch-size imbalance](notebooks/use_case_batch_imbalance) | Gini coefficient of batch sizes | iLISI of perfect integrations falls from 0.9 to 0.05; kBET of unintegrated data rises; BRAS and batch ASW are robust |
| [Nested batch effects](notebooks/use_case_nested_batches) | strength of a site effect over nested batches | batch ASW cannot tell within-site-only integration from perfect integration; BRAS, kBET, sBEE, PCR can |
| [Partial cell-type overlap](notebooks/use_case_partial_overlap) | fraction of cell types per batch | kBET, iLISI and PCR penalise perfect integrations; PCR prefers overcorrection; sBEE, BRAS, batch ASW are robust |
| [Overcorrection and annotation granularity](notebooks/use_case_overcorrection) | separation of sub-types within cell types | coarse-label metrics reward erasing sub-types; no label metric detects rearranged cell types |
| [A two-dimensional search space](notebooks/use_case_search_space) | imbalance × overlap | characteristics interact; metric redundancy and control scaling depend on what varies |

```{toctree}
:hidden: true
:maxdepth: 1

notebooks/use_case_batch_imbalance
notebooks/use_case_nested_batches
notebooks/use_case_partial_overlap
notebooks/use_case_overcorrection
notebooks/use_case_search_space
```
