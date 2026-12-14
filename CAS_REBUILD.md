# To fix structurally in our own CAS kernel builder

A running list of things the current pipeline gets wrong, or gets right only by a
patch, that a kernel builder of our own should get right by design: one written in
a typed functional language, with typed Python bindings and HVC's graph as the core.
For each item: what happens now, the patch in place (if any), and what the rebuild
should do instead.

## Rewriting (equality saturation)

- **Terms are unshared behind our back.** egglog-experimental's `extract` command
  prints the term it extracts as a tree. That term is a DAG, and a few thousand
  steps of maxima and minima, each reading its operand twice, are about `10**15`
  steps as a tree. The full-force raise's zonal-mean target (1,851 steps, 776
  selects) took that print past 14.5 GB on homebox-core (2026-12-13), which has
  13 GB. The e-graph itself never passed 21,000 e-nodes. The arm's blocks were
  already printing hundreds of MB per extraction. *Patch:* HVC 0.7.1 builds
  egglog's core `Extract` command directly, so nothing is printed.
  *Rebuild:* never let anything walk a DAG as a tree: printing, costing, hashing
  or comparing.
- **Memory is not bounded.** egglog's e-graph has no memory budget. `max_size` and
  `growth` only count e-nodes, and the next round's growth is guessed before it
  runs. A Rust allocation failure aborts the whole process, so Python cannot fall
  back to the plain C. *Rebuild:* an e-graph that knows its size in bytes and runs
  to a byte budget, and that fails with a result rather than an abort. Rewrite
  large blocks in parts (by output, or by subgraphs cut where a value is shared)
  rather than skipping them.
- **Extraction loses sharing.** Tree extraction prices each e-class as if nothing
  were shared, and egglog's DAG extractor takes memory that grows with the square
  of the e-graph. *Patch:* a cost guard keeps the plain block when the rewrite is
  not cheaper. *Rebuild:* extraction that prices sharing between outputs.
- **The cost model is not ours.** egglog prices extraction by the `:cost` of its
  constructors, plus costs of its own for literals. A cost model written in Python
  (egglog's `Extractor`) took 3–4 times as long on the arm's largest blocks
  (2026-12-14), all of it spent in the callbacks. *Rebuild:* a native cost model
  that we define, one that can price rounding, registers and vector width.
- **Rewrites change rounding.** Every rewrite is exact in real arithmetic but
  reorders rounding. Sharing reciprocals moved the last bits enough to put a
  jerk-limited move's barrier route onto its fallback. *Patch:* reciprocal sharing
  is off, and every result is checked against the original at random inputs.
  *Rebuild:* rewrites that carry an error bound, and a cost that includes it.
- **egglog only runs on Python 3.12 or later**, so on 3.11 nothing is rewritten.
  *Rebuild:* no dependency on the host Python's version.
- **Rewriting is slow.** A cold build of the arm takes about 277 s longer with
  rewriting. *Rebuild:* rewriting cheap enough to leave on for every build.
