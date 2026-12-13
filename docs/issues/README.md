# docs/issues — follow-ups with an owner-shaped edge

One file per follow-up, self-contained, with YAML front matter. This folder is for work that is
**known, scoped, and not being done right now** — the residue a session leaves behind when it lands
its main change. Without a home, that residue lives in a chat log nobody re-reads, and "we should
fix X" decays into nobody having ever owned X.

**The files are the store.** No database, no second copy — an issue is markdown in git, readable and
editable by hand. Everything derived (the index below above all) is *generated from* the files and
is never authoritative. A duplicate store is a fault dimension; the way to avoid one is not to
create it.

## The rules that make one worth writing

1. **Answerable cold.** Assume the reader has none of the author's context and no access to the
   session that found it. Concrete instances, file:line, the actual commands.
2. **Say what is MEASURED and what is INFERRED.** Separately, and in those words. An issue that
   states an inference as a finding sends the next person to fix the wrong thing, and they will
   believe you because you wrote it down.
3. **Define done.** Not "improve X" — the specific observation that will be true afterwards, and
   how to make it. `verify:` says which kind of evidence closes it, because they are different
   claims: `test` (a red-then-green test is enough), `probe` (only sensing the real thing counts),
   `inspect` (the artifact itself is the evidence).
4. **Name what you deliberately did NOT do,** with the reason. Silence reads as an oversight and
   gets re-litigated.
5. **Close by marking it done,** with `fixed_in:` naming the sha that landed the fix. A register
   that cannot say what fixed something has stopped being evidence.

## The format

```yaml
---
title: One line — the finding, not the fix
status: open          # open | in-progress (name an owner) | blocked | done (needs fixed_in)
scope: M              # XS | S | M | L | ?
owner: null           # a handle, or null when unowned
filed: 2026-08-22     # when it was filed; it never changes
area: <one of the areas above>
verify: probe         # test | probe | inspect — see rule 3
blocked_by: null      # slug(s) of issues that must close first
fixed_in: null        # the sha on the mainline; required once status is done
---
```

**`blocked_by` is what makes the board honest.** `status: blocked` names a *person* who can unblock
something; `blocked_by` names the *work* it waits on. Only the second can be computed, which is why
"what can I pick up cold right now" is answerable at all.

**Naming:** `DD-MM-YYYY-short-kebab-summary.md` — the date it was filed, then a slug.

## Tooling — the folder checks itself

Managed by `cabildo issues`. The CLI, the `issues` MCP server, and any pre-commit gate are one
module, so the tool an agent calls and the gate that grades it cannot disagree.
`docs/issues/config.toml` holds this folder's specifics.

```bash
cabildo issues                # what's ready, what's yours, what everything else waits on
cabildo issues check          # the invariants; non-zero on problems
cabildo issues reindex        # regenerate the index below
cabildo issues show <slug>
```

## Open now

<!-- BEGIN GENERATED INDEX: `prodc issue reindex` -->
| Issue | Area | Scope | Verify | Status | Waiting on |
|---|---|---|---|---|---|
| [k-means does not report iterations and copies float32 input to float64](11-11-2026-kmeans-iterations-and-float32-input.md) | capability | M | test | open | — |
| [An explicit n_iter=50 is replaced by 100 on the mini-batch path](11-11-2026-minibatch-n-iter-50-sentinel.md) | capability | S | test | open | — |
| [choose_k does not pass batch_size through and does not warm-start candidate k+1](13-12-2026-choose-k-does-not-pass-batch-size-through-and-does-not-warm.md) | capability | M | test | open | — |
| [Build and publish a docs site](25-08-2026-build-and-publish-a-docs-site.md) | harness | M | inspect | in-progress · @bronze-sentinel-79061 | — |
| [Re-run the 1M x 1024 k-means benchmark from #18 on the current release](13-12-2026-re-run-the-1m-x-1024-k-means-benchmark-from-18-on.md) | production | S | probe | open | — |
| [hdbscan condensed tree rows are a bare tuple](11-11-2026-condense-rows-dataclass.md) | quality | XS | test | open | — |
| [layout.py still checks _accel_optimize is not None](11-11-2026-layout-accel-none-check.md) | quality | XS | test | open | — |
| [pca_reduce lives in projection.py but clustering uses it too](11-11-2026-pca-reduce-lives-in-projection.md) | quality | XS | inspect | open | — |
| [Confirm the determinism guarantee on macOS in CI](25-08-2026-confirm-the-determinism-guarantee-on-macos-in-ci.md) | quality | S | test | open | — |

_9 open — 8 open, 1 in-progress; 40 done. Generated; edit the files, then `prodc issue reindex`._
<!-- END GENERATED INDEX -->
