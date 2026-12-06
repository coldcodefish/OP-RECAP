# Release-candidate validation — 1.1.1

This is a standalone software test, not new environmental validation.

| Check | Result |
|---|---|
| Built and installed wheel from this toolkit (existing local dependency environment) | Passed |
| Original numerical, isolation and CLI unit/integration tests | 57 passed; 0 failed |
| Complete synthetic demo: all ten analysis commands | Passed |
| Train on 48 synthetic waters in six groups; predict 12 independent unlabeled synthetic waters | Passed |
| Fixed panel and model-based selections | 3 of 12 future samples each, as requested |
| Algorithm files compared byte-for-byte to archived 1.1.0 | 6 identical files |
| Citation metadata YAML parsed | Passed |
| Third-party research data and manuscript archive | Excluded from toolkit |

Executed in the local Python 3.13.5 environment. Exact installed dependency versions are recorded in `requirements-tested-py313.txt`. The repository's CI configuration targets Python 3.10 and 3.12 on Linux and Windows; those remote jobs have not yet been run. No claims of universal field prediction or new independent environmental validation are made. The full manuscript reproduction archive remains separate; those historical analyses were not rerun for this toolkit packaging task.

See `verification/tests.txt`, `verification/demo.txt`, `verification/demo_summary.json` and `verification/algorithm_integrity.json` for test records.
