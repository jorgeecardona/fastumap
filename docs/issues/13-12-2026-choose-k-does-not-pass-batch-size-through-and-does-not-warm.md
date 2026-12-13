---
title: choose_k does not pass batch_size through and does not warm-start candidate k+1
status: open
area: capability
owner: null
filed: 2026-12-13
needs:
  - CL-6
scope: M
verify: test
---

From GitLab #30. The fix left two speed items out:

1. `choose_k` does not accept `batch_size`, so a caller cannot ask for mini-batch on its candidate fits.
2. Each candidate k starts from fresh k-means++ seeds. Starting k+1 from the fitted k centroids plus one new seed would cut iterations. It changes the inertia curve, so check it against the #30 repro (7 blobs, k=7 at seeds 42, 0 and 7) before keeping it.

Proof: a test that `choose_k` over 17 candidates on 100k points finishes in under 2 s on 8 cores (CL-6), and the #30 repro still picks k=7.