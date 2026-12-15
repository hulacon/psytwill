# psytwill-space rules

The rules a psytwill-space fit, projection and release follow, from psytwill-space 0.3.0 on.
The code cites them by number ("rule 5.4", "rules 6.1-6.10"), and the numbers here are those
numbers. Gaps in the numbering (5.8, 10.3, 10.5) are build-plan items, not rules.

**What a rule is.** Each rule states what a member declares or what a fit, projection or
release checks. Its **default** is a declaration: a different value is a dated deviation that
the release records, never a silent setting. **Where it lives** names the command or module
that carries the rule out. "Prereg" means the rule is applied by writing it down before any
number it judges, not by code.

**Words used throughout.**
- **Member:** one extractor model's columns in a block.
- **Block:** a private space fitted over members of one modality (V, A, L, D).
- **Corpus:** a fit corpus (`psytwill.fitcorpus`).
- **The consumer:** the dataset that reads a release, with its own stimuli and brains.
- **Gate class:** a pattern of which gated members are present on a row (rule 5.4).
- **k:** a block's dimensionality. **k′** is a smaller read-time or placement k.

---

## 1. Aim and read types

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 1.1 | The stored basis (coordinates + labels) and the metric are separate products. The metric is a declared read-time view. | — | `space view` (`psytwill.views`) |
| 1.2 | Every bar names its read type: fitted, hybrid (metric-sensitive on both sides) or metric. | — | prereg; release card |
| 1.3 | A general tool is developed and barred on external, renewable data. The consumer's own held-out data is a confirmation tier, read once per major release and never spent on development. | — | prereg; registry `read_by` (`psytwill.registry`) |
| 1.4 | Brain reads that decide membership run on external brain data only. A modality with no external brain set gets no brain leg. | — | membership prereg |

## 2. Corpora and registry

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 2.1 | A corpus enters for a named gap, read or gate, never for size. | — | the corpus's entry note |
| 2.2 | Every corpus declares in `fitcorpus.CorpusSpec`: roles per product and split; licence; media route; per-member training-set overlap (none / present (split) / undisclosed / unchecked); and the `member-training` role where a detector was calibrated on it. The consumer declares, in its own usage file, its overlap with each corpus by grain (recording / stimulus / item / concept) and each split's `read_by` history. | — | `psytwill.fitcorpus`; the consumer's usage file (`psytwill.registry`) |
| 2.3 | The registry is bookkeeping, not permission. A release records the table. `release verify` **warns** on matrix conflicts and on declared-but-unused roles. Fit, relate, bench and membership do **not** refuse on it. | warn | `space release verify` |
| 2.4 | The rules that do refuse belong to their own sections: the consumer's data is never in a relation fit; one gate split per relation (7.1); tune and bar on different sets (9.2). | — | their sections |
| 2.5 | A fresh gate is drawn from the fit corpus's own source pool, outside its fit rows, matched on measured properties. Seed and ids are pinned in the registry before extraction. | — | registry |
| 2.6 | Corpus weights in every block are tempered: w_c = n_c^e / Σ n^e. Natural and equal weights are recorded as diagnostics. | e = 0.3 | `space fit --corpus-weights tempered --corpus-weight-exponent` (`space.CORPUS_WEIGHTINGS`) |
| 2.7 | One extraction pass per release, with a pass manifest listing every (corpus × member × version) cell and the decision behind it. A cell added later needs a dated deviation. | — | `psytwill.passmanifest`; `scripts/fitcorpus/extract.py` |

## 3. Per-row input contract

### 3a. Framing (V, D)

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 3a.1 | Stage 0, the active picture: square the pixels (SAR), then crop bars with **one box per file**, from a framing table written before extraction. A file missing from the table is a loud error. | detector ≥ 1 frame/s + luma threshold; every box removing > 30 % of a frame is reviewed on a contact sheet, as is every file of the consumer's own stimuli | viz2psy `--framing-table` |
| 3a.2 | The framing recipe: crop bars by the table's box, square the pixels, squash the active picture to the model's input, give spatial models the whole active picture, score decoded frames directly, apply the long-axis rule to portrait video. | — | viz2psy |
| 3a.3 | Every V / D cell declares stage 0. Stills pass the same reader with an identity box. | — | sidecar `input.framing` |
| 3a.4 | Fit ↔ projection parity on framing compares `stage0_version` + recipe + **that file's box**. The framing table's version and sha are recorded, not compared. | — | `psytwill.parity` (box check); `psytwill.features` and `space fit` compare stage 0 only and record the table shas (`input_framing.framing_table_sha256s`) |

### 3b. Windows, edges, alignment (A)

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 3b.1 | One extraction file holds exactly one recording (a clip, chapter, episode, track, movement, word or film). Packing recordings into one file is not allowed. | — | `scripts/fitcorpus/stage.py` (per recording) |
| 3b.2 | The producer clamps windowed members at the file's edges. Edge rows carry clamped values: defined, placed and counted, never absent or dropped for edge reasons. | — | the *2psy producers |
| 3b.3 | The store is centred: a windowed value is labelled at its window's centre. Causal (the value moved to t + w/2, so the first w/2 of each clip is absent) is a declared read-time view on every projection path. Causal-absent lead rows are placed at their pattern's stable k′, never dropped. | centred | `space project --causal`; `space release project --causal` |
| 3b.4 | Centre rule: a row whose centre lies outside every item is a `structural` row (3d): dropped in a fit, flagged at projection. | — | `extract.py centre-rule` (`psytwill.windows`) |
| 3b.5 | Sidecars record the alignment. Parity on `windows` compares labels + alignment + the segments' sha. | — | `psytwill.parity` |
| 3b.6 | Separate audio and video files declare their clocks: a frame at video time t sits at t + video_start_s − audio_start_s on the audio clock. Consumers pairing V and A rows apply it. | — | the corpus's `inputs/ids.csv` |

### 3c. Gates and detectors

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 3c.1 | One detector per gate, on every register, with no exceptions. A register that needs another detector changes the rule for all. | speech: diarized turns, coverage < .25 of the model's window; faces: YuNet at 540 px, score ≥ .80 | the *2psy gates; parity |
| 3c.2 | The output parity key, per model, is checkpoint + preprocessing + gate (with its minimum and window) + window_sec + framing stage 0. The package version is recorded, not compared. A producer that changes a model's output without changing these fields breaches Contract B. | — | `psytwill.parity` (`cell_key`) |
| 3c.3 | A version bump alone does not force re-extraction. A member re-extracts when its output-parity check fails. | fails = r < .999 on any column | a parity read on the producer's change (no command) |

### 3d. Exclusions

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 3d.1 | Every row removal is a sha-pinned list, named by content, not by block version. Its sidecar declares, **per reason**, a `kind` (`holdout` / `sampling` / `structural` / `quality`), the rule and its `rules_version`; one list may hold several kinds, and each row is applied by its reason's kind. An id list declares one reason for all its lines, with per-id exceptions. `release write` refuses a list that does not declare every reason it holds. | — | `space exclusions declare` / `show` (`psytwill.exclusions`); `space release write` |
| 3d.2 | `space fit`, `space project`, `relate` and every score or pooled table record each list they applied (path + sha). The release pins every list that any pinned artefact names. | — | sidecars; `space release write` |
| 3d.3 | `release verify` checks the row arithmetic per artefact: source − removed − counted = kept. It works from the counts the writers record (source, removed per list and per reason, kept), not by re-reading tables. Unplaced rows are kept as NaN and counted beside, never subtracted. | — | `space release verify` (`exclusions.check_accounting`) |
| 3d.4 | At projection, `holdout` and `sampling` lists never apply. `structural` and `quality` rows are projected and flagged, never dropped. Readers mask. | — | `space project`; `space release project` |

### 3e. Missing rows and presence

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 3e.1 | Store: least-squares placement on the present members, at the row's gate-class k′ (5.4). No value is created. Unplaced rows are NaN and counted. Each stored row carries its gate class. | — | block placement; `space release project` |
| 3e.2 | Views: g = 0 for absent members, fixed once per read over the rows compared, never per row. A member's slice is never reconstructed from the block. | — | `space view apply` |
| 3e.3 | Fitted consumer designs use the nested gate as the one absence rule: present rows centred over present rows, 0 where absent, plus **one presence column per member**. Columns are matched across compared arms. Unplaced rows enter the same way and are never dropped. | — | the consumer's encoding harness |
| 3e.4 | The presence band is **mandatory** in any fitted read that pools rows across gate classes. | — | the consumer's encoding harness |

## 4. Basis and views

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 4.1 | The stored product is the `pr` block: member whitening, then a pairwise-complete block PCA. Scores S, components V_k and member eigenvalues Λ are stored. | `pr` | `space fit` |
| 4.2 | The metric is a read-time view Y = S·V_k·g·Λ^((1−α)/2), exact at full rank. For pair-distance reads it reduces to M = V_k·diag(g²Λ^(1−α))·V_kᵀ. | — | `space view` (`psytwill.views`) |
| 4.3 | Every metric-sensitive read declares α, g and k′. "Distance in the space" is never left unstated. | — | the bench sidecar's `view` field |
| 4.4 | Read-time k′ ≤ k (nested components) is a third view knob. | — | `space view` |

## 5. k, coverage, placement

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 5.1 | k = the smallest k at which **every non-deferred member keeps at least the floor of its variance** in the block's reconstruction (S·V_k on the member's columns, at the member's own scale, α 0). It is scored on held-out fold rows, in the worst fold, pooled **and** per corpus. k is read at integer resolution: the schedule brackets it, then every integer between the last failing step and the first passing one is scored. The schedule's first step is its floor. A step coarser than one acts as an unstated, uneven threshold on rule 5.3's moves, so the resolution is integer and the threshold is stated in 5.3. | floor .80; 5 folds, grouped where the corpus declares groups; integer resolution | `space fit --criterion` (`--var-kept-floor`, `--k-resolution`) |
| 5.2 | A (member, corpus) cell is skipped when the member's within-corpus variance is below a share of its pooled variance. Cells below a minimum row count are not scored. | .10; 10 rows | `space fit` criterion |
| 5.3 | Binding members: the manifest names the member that sets k and records k with and without it, its column width and the move's net gain (k with − k without − width). A binding member of whitened rank ≤ 2 moves automatically to the attached tier (its columns stored beside the block, exactly), repeatedly, with each move and its k cost recorded. **A move must shrink what ships**: the block is the walk with the least shipped width, k plus the attached members' columns, the earliest on a tie. Later moves are recorded as considered, not kept. A binder of rank ≥ 3 stays in the block. Its numbers, including whether its move would be material (net gain > 0), are recorded, but it is not a decision: a member that passes the rules stays. `--fixed-k` is never the release k; it serves matched-k baselines only. | rank ≤ 2 | `space fit` criterion + manifest |
| 5.4 | **Placement contract by gate class.** Gate classes are declared from the members' gates, never from a dataset. Per class, k′ = the largest k ≤ the block's k at which (i) the present members' whitened ranks sum to ≥ k (existence) and (ii) cond(V[present, :k]) ≤ c (stability). k′ is computed from the fit alone and written as `k_prime_stable`, with what each member keeps at that k′. A row with no member present is the class `none` (k′ 0, unplaced) when every member is gated, since the declared gates then reach it; with an ungated member it is an undeclared pattern. | c = 2.3 | `space placement`; `space fit` |
| 5.5 | Each projection grain declares its input gate class and is written at that class's k′. Gated rows are re-projected at k′ from member features, never truncated from k. | — | `space project --k` |
| 5.6 | No dataset sets k. Fit-corpus placement is reported per corpus. A consumer checks its own grains against its class declarations. | ≥ .95 of rows placed at the declared class's k′ | the consumer; the release card |
| 5.7 | The k is the product. The attach list is recorded at the declared fold count and is not compared across fold counts. | — | manifest |

## 6. Membership and candidate entry

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 6.1 | One declared membership pass per release. One prereg, written before any number, covers incumbents and candidates alike. Nothing is amended mid-pass. Dispositions and their evidence go into the manifest. | — | `space membership plan --prereg` / `decide` |
| 6.2 | Order: V0 validity (new members only) → redundancy → keep-if-unique → AND-rule entry → attached tier. | — | `space membership decide` |
| 6.3 | **V0 validity gate**, on relative criteria only: above a permutation null, at item level (not category), and beyond the nearest existing member. The prereg fixes how column p-values are made family-wise: Holm, or max-T (single-step Westfall–Young) where Holm's smallest threshold can't be resolved by the permutations. A candidate with no construct to validate (an opaque embedding) may have its V0 waived, with the reason declared in the prereg; it is then judged on coverage and gap gain alone. | family-wise .01 over columns | prereg |
| 6.4 | **Covered:** the block without m recovers at least the floor of m's variance. The read is an unpenalised least-squares map from the reduced block's scores (at the base block's k, or the reduced block's rank where that is lower) to m's whitened coordinates, fit per training fold and scored held-out at m's own scale (α 0) on rows where m is present: worst fold, pooled and per corpus, with 5.2's skips. A row where m is present but the reduced block cannot place it recovers nothing (it is predicted by m's training mean), and the placed share is recorded. The map is fitted only with enough placed training rows per parameter; a thinner fold is unscoreable. An unscoreable incumbent is kept and an unscoreable candidate declined. | floor .80; 10 placed rows per parameter | `space membership` |
| 6.5 | **Nameable guard:** a nameable member is covered only if the *nameable* rest of the block recovers it at the floor. A nameable member pruned this way keeps its name as an axis-glossary label. Labels come from Contract B `interpretability`. The guard reads at the **place-all k**: the smallest stable k′ (5.4) over the presence patterns of the rows the member is scored on, so the rest places every such row. At the base k, a thinly present gated member in the rest would leave most rows unplaced, and the guard would protect the member because of a gate rather than missing content. | — | `space membership` (`space fit --fixed-k-rule place-all`) |
| 6.6 | **Keep-if-unique:** a covered member stays only on a positive add-one brain read on external data, with the read's rule fixed in the prereg. With no external set for a modality, there is no rescue. | one-sided Holm p < .025 in ≥ 2/3 subjects, and median ΔR² ≥ .002 | the consumer's encoding harness; evidence filed to `space membership decide` |
| 6.7 | **Entry (AND rule):** a candidate enters when it is not covered **and** shows a measured gain in its declared gap register. The gain is read by register: a held-out relation gate where the gap is a relation register, otherwise ΔR² on the register's development rows, tested against a **permutation null with refit** (the grouping unit's candidate columns deranged across groups, both arms refitted). A bootstrap of fixed out-of-fold predictions is a confidence interval, not a test that the candidate adds information: it can pass on noise. On an external brain register the gain is read in rule 6.6's form, per declared section: one-sided p, Holm over the sections within each subject, the subject share, and the median ΔR² floor in the same section. The floor is what stops a pass on noise. A candidate for a block with no relation (7.8) names an **external register**: data outside the fit corpora in which the gap was measured or is expected. There the gain is read over every block of the candidate's modality together, not its own block alone. A narrow block cannot cover a wide candidate, so against its own block the candidate could enter on content another block already holds. | .05 over targets | prereg |
| 6.8 | **Attached tier:** `bar`, the 5.3 auto-move, or `decided`. Attached columns ship beside the block. | — | manifest; release |
| 6.9 | Battery size is not a goal: no member budget, and no "unused by any read" lever. | — | — |
| 6.10 | **Candidate declaration** (the entry path reads it): construct; block and grain; window; columns; validity reference; named gap and its register; gates; `interpretability`. A candidate whose validity reference is new still needs a written V0. | — | `space membership` |
| 6.11 | Candidates are extracted in two stages: screens on **pinned screen subsets**, then one top-up extraction on the block's rows for admitted members only. Until admitted, a candidate is pinned but in no block, and only a pass cell that names it can extract it. | — | `battery.CANDIDATES`; pass manifest |
| 6.12 | Probes over a cached frozen backbone are one member family. A backbone is stored once; adding a probe costs a CPU fit, not a GPU pass. | — | `battery.BACKBONES`, `BatteryModel.backbone`; `extract.py` |
| 6.13 | One shot per candidate per release. Earlier screens carry forward as evidence, not as rescreens. A candidate fitted as split members (`space.MEMBER_SPLITS`) is **one** candidate: one declaration, one V0 and one gap read over all its columns. Coverage is read per member, and the members shown not covered enter together when the candidate passes. | — | prereg (`members`) |

## 7. Relations and grains

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 7.1 | k = the leading run of components with held-out r ≥ a floor **and** above the null's upper quantile, on **one declared gate split per relation**. Stored beside it: the development-CV prefix, other held-out splits (reported only), the null quantile, and the r ≥ .5 count (a diagnostic). | r ≥ √.5; null q99 over 1,000 permutations | `space relate fit` / `check` |
| 7.2 | Sides enter at the largest **stably** placed k: the block's k, or the k′ of the rows' declared gate class (5.4). There is no further cap. Relation k is recorded as conditional on the side k; reading a side at a smaller k′ is refused. | — | `space relate` |
| 7.3 | Relations are view-blind whenever every g > 0, so `view` is provenance. A view with g = 0 is a member ablation, read as such, never as a relation fit. | — | — |
| 7.4 | Grain = the corpus's declared pairing unit (join key + pooling). Other grains and corpora are `fit: false` coupling-only registers, reported. There is no pooled multi-grain layer. | — | `space relate registers` |
| 7.5 | Registers are keyed by corpus + gate class. | — | `space relate` |
| 7.6 | Labels: each release reads the member-pair share of a relation (embedding vs nameable members), by member ablation, never residualisation. | — | a standard post-release read |
| 7.7 | Before a relation corpus is added: a member-pair inherited-alignment check, a fresh gate split, gate-class coverage, one role per corpus per relation, and none of the consumer's data. | — | the corpus's entry note |
| 7.8 | The D block (motion) has no relation. | — | — |

## 8. Release, projection, parity, versioning

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 8.1 | Parity **warns, never refuses**. The key (3a.4, 3b.5, 3c.2) is computed from cell-sidecar fields, never from text: fit inputs at `release write`, projection inputs at `release project`, both at `release verify`. There are two kinds of warning, `undeclared` (a field missing on one side) and `differs`. Every warning is printed and appears on the card. | warn | `psytwill.parity`; `space release write` / `project` / `verify` |
| 8.2 | Versioning. **Patch** (x.y.z+1): a pinned value, declaration or list changed under the same rules, including a member added by a later membership pass. **Minor** (x.y+1): a rule change. **Erratum**: provenance or caution only, never a value change, filed as an unpinned file named in the next release's `supersedes`. Consumers record the version they read; nothing is re-scored by default. | — | `space release write` (`supersedes`) |
| 8.3 | The release card is generated by `release write` from the manifests. It carries: declarations copied up; k′ per gate class, cond and placement per grain; E3 (per direction, the share of its loadings at member scale from columns at each declared window value; a CSV beside the card, summarised on it); per-relation k, r and labels; exclusions by kind, with the row arithmetic; registry and parity warnings; attached members; the pass manifest; tier status. | — | `psytwill.card` |
| 8.4 | Carried from earlier releases: sha pins and immutability; exclusion lists under `data_root`; member windows; a projected family's previous store table archived when a new release replaces it; one release live per `pspace_*` stem. | — | `space release`; `psytwill features` (archive) |
| 8.5 | Standard post-release reads (frontier arms with matched draws, member-pair shares, template viability) are separate version-keyed files. | — | the consumer's drivers |

## 9. Reads, tiers, bars

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 9.1 | Tiers. **D** (development): re-readable; all α / g / k′ tuning happens here. **B** (release bars): unread external data, used whole. **C** (confirmation): the consumer's held-out data, read once per major release. | — | registry `read_by`; prereg |
| 9.2 | Tune on one dataset and bar on another of the same modality and read type. Follow a benchmark's own split where it has one; a within-set split is a labelled fallback. | — | prereg |
| 9.3 | Bar form: (P − chance) / (E − chance) at or above the bar on the point estimate; brain bars also need the subject count; CIs are reported. Each bar line names its view. The ratio counts only where E's own 95 % CI lies above chance: near chance its denominator is noise. Otherwise the bar passes when P's 95 % CI lies above chance and P ≥ E. | .80; brain ≥ 2/3 subjects | bar prereg |
| 9.4 | Metric reads default to each block's `similarity` view: (α, g) learned on the block's D set. Fitted reads use stored coordinates. A block without a large D set ships presence g, flagged in its manifest. | learned (α, g) | `space view add`; manifest flag |
| 9.5 | Every bench read records (α, g, k′) in a sidecar `view` field. | — | `space view apply`; `psytwill bench` |
| 9.6 | A release is written on the B bars. The C tier runs later as a version-keyed confirmation file; a C failure is handled by 8.2 (erratum or patch). | — | release card |
| 9.7 | A learned view ships only if it beats presence g on a held-out, item-split half of its D set, under a pre-registered check. Otherwise the block ships presence g, flagged. Required where the D set is small; recommended everywhere. | disjoint items, 50 / 50. Where the D set ships as separate stimulus groups, split by group in both directions: fit on one group, check on the other, then swap | prereg; manifest flag |

## 10. Process and compute

| # | Rule | Default | Where it lives |
|---|---|---|---|
| 10.1 | Verdict rules are written down before any number they judge. Deviations are dated. | — | prereg |
| 10.2 | Stage-0 row cache: each (fit-corpus table × model) pivot is stored once, as float64 arrays plus row keys. Its key is the table's content sha256, model, key, window, loader version and the numpy / pandas / pyarrow versions (the gate is in the table's bytes). Exclusions, member splits, selection and alignment run fresh after reload; presence masks and fold labels are derived from the reloaded rows. A cache miss means the contract changed. A reload must reproduce the fold maps bit-identically. | float64 | `space fit --row-cache` (`psytwill.rowcache`) |
| 10.4 | Inherited defaults are declared in the manifest, never left implicit. | 5 splits; grouped folds where the corpus declares groups | `space fit` manifest (`fold_defaults`) |
