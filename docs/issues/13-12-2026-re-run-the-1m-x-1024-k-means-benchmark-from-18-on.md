---
title: "Re-run the 1M x 1024 k-means benchmark from #18 on the current release"
status: open
area: production
owner: null
filed: 2026-12-13
needs:
  - CL-7
scope: S
verify: probe
---

In the #18 comment the 1M x 1024 float32 run was promised again after the kernel changes (always-on kernel, sparse centroid product, empty-cluster re-seeding). It has not been re-run. Run `bench/minibatch_1m.py` on a quiet machine and on a 1 vCPU ECS task, and write the wall time and the iteration count in the issue. The 24k x 768 run with `pca_dim=64` (about 2 s) was also measured on a loaded machine only (load 10 to 27).