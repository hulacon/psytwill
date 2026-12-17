# Changelog

Releases before 0.47.0 are recorded in the commit history (`git log`), one
commit per version.

## Unreleased

## 0.103.0 — 2026-12-17

### Added
- **`space subspaces --read-members M,M,...`** (`shared_unique.block_subspaces(read_members=)`). Every object reads
  the named members only, on the fit rows, both half fits and any projected row. It is for a corpus where gated
  members are undefined on most rows: without it every unique object, and the reference spans, are unplaced there,
  and `S` reads members they cannot. `S` keeps the block's own directions, is solved at the read members' stable
  depth (rule 5.4) and refused if that depth does not reach it; a row that cannot be solved stably is left
  unplaced. `S:all` (`S` from every member a row has, at the same depth) is written beside it. Without the flag
  nothing changes. Subspaces schema 1.2: objects record `place_k`, the manifest `read_members`.

### Changed
- **Space rule 9.3 has a validity condition** (docs only). The retention ratio (P − chance) / (E − chance) counts only
  where the comparator E is itself above chance. Otherwise a bar passes when P is above chance and at least equals E.

## 0.102.1 — 2026-12-14

### Fixed
- `space view add --weights` takes inline JSON of any length. It used to stat the argument as a path first, and a
  string longer than the file-name limit raised `OSError: File name too long`. An argument starting with `{` is
  read as JSON; anything else is a file.

## 0.102.0 — 2026-12-14

### Added
- **THINGS reference images as a staged stills read set.** `stage.py things` stages one reference image per
  concept (1,854, `<concept>_01<letter>.jpg`, linked by hand into `<scratch>/things/reference_images`) as 425 px
  stills keyed `ext-things-<concept>`. The concept is the key the THINGS triplets name. `extract.py` has a
  `things/image` source with the same V models as every other stills set. THINGS is a read set (no fit or
  register role), so it stages only into a held-out root. A short or misnamed set is refused.

## 0.101.0 — 2026-12-14

### Added
- **A measured absence may name its relation (release schema 1.10).** `release write --absent 'NAME@X,Y: evidence'`
  records a relation measured at k = 0 under its own name. Two relations can share a block pair in different
  scopes (say, two corpus domains), so one scope can be absent while another is a released relation. A named
  absence is refused when a released relation has the same name, when the name is given twice, or when an unnamed
  absence covers the same pair. An unnamed absence (`X,Y: evidence`) still means the whole pair shares nothing, and
  it is still refused on a pair with a relation; the refusal now says how to name the scope. The card lists a
  named absence as `NAME (X ↔ Y): evidence`.

## 0.100.0 — 2026-12-14

### Fixed
- **A relation side read below its block's k (rule 7.2).** A relation side may be fitted on the block's first K
  components (its score table from `space project --k K`; K is the side's `block_k`), e.g. the k' of its rows'
  declared gate class. `release project` used to feed every side the block's full-k coordinates. For a side with
  K < k, that is a shape error. It now feeds the side the first K coordinates of each row placed through K
  (own k' >= K), exactly as `relate project` reads a `space project --k K` table. Rows placed short of K get no
  relation coordinates (declared `undefined`). The sidecar's relation `leak_guard` records the side's `block_k`
  and `n_rows_placed`.
- `release write` refuses a relation side whose `block_k` is outside its pinned block's 1..k.

## 0.99.0 — 2026-12-12

### Changed
- **Battery 0.9: the class-6 candidates' dispositions (rule 6.11).** `moten` and `vjepa2` are admitted: they move
  from `CANDIDATES` to `BATTERY` with their pins and floors unchanged, so the fit-corpus driver runs them like any
  member and `aggregate` puts them in the group tables. `pose` and `oasis` are declined and move to `NOT_ADMITTED`
  with their reasons. `CANDIDATES` is now empty. Pins and dims are unchanged, so there is no re-clamp.
- `space fit --members` refuses a declined model (or one of its split members) by name.
- `extract.py plan` reads a declined model in a past screen cell as `declined (NOT_ADMITTED)`, not as unknown.

## 0.98.0 — 2026-12-12

### Changed
- **A `top-up` pass cell may follow the `screen` cell of the same model (rule 6.11).** The manifest declared each
  (corpus, source, model) once, so an admitted candidate's top-up could not be written where its screen had run.
  Now one screen cell and one top-up cell may share a model, and the top-up cell governs (`cell_for`): `run`
  extracts on its units and `plan` reports its progress. Any other repeat is still refused, including a pass cell
  after a screen.

## 0.97.1 — 2026-12-11

### Changed
- **A binder of rank ≥ 3 stays in the block and is not a decision (rule 5.3).** Its record (`material`, `net_gain`,
  `k_without`) is unchanged, but `space fit` reports it as staying rather than as a class-6 decision to make: a
  member that passes the rules stays. `criterion.attach_rule` says so. No fit number changes.

## 0.97.0 — 2026-12-11

### Changed
- **k is read at integer resolution (rule 5.1).** The variance-kept walk still steps the schedule, but once a step
  passes it scores every integer between the last failing step and that one, and k is the first integer that
  passes. The schedule's first step stays its floor. The extra steps cost seconds each (the fold maps are fitted
  once per walk). `space fit --k-resolution schedule` keeps the step-resolution walk, and `--like` re-walks a
  manifest from before space schema 1.27 at step resolution. A coarse step had acted as an unstated materiality
  threshold for rule 5.3: a binder whose cost fell inside one step was never seen.
- **A rule 5.3 move must shrink what ships (the net-width rule).** The block is now the walk with the least shipped
  width, k plus the columns of the members its moves attached, the earliest walk on a tie. Before, it was the
  earliest walk at the lowest k, so a move that saved fewer dimensions than the columns it attached was kept. A
  binder of rank ≥ 3 is flagged as a membership decision only when moving it would ship fewer columns
  (`binding.material`). `binding` and every move record the member's `width` and `net_gain`, and the binding's
  `k_without` is read at integer resolution too. Space schema 1.27 (`criterion.k_resolution`,
  `criterion.attach_rule`, `k_walks[].shipped_width`).

## 0.96.0 — 2026-12-10

### Fixed
- **Rows with every gate off are a declared class, not undeclared (rule 5.4 census).** When every member of a block
  is gated, a row with no member present is reachable by the declared gates (all off), but `gate_classes` drops
  that class because it places nothing, so the fit-row census filed those rows as an undeclared pattern. In a
  one-member gated block (e.g. `motion` under `motion_energy`) every gated row was reported that way, which reads
  as a gate-audit failure. The census now counts them as the class `none` (k′ 0, unplaced), and
  `release project` names their `<prefix>_gate_class` `none`. With an ungated member the all-absent pattern stays
  undeclared. The card reads older manifests the same way (from their `member_gates`). No fit number changes.
  Space schema 1.26.

## 0.95.0 — 2026-12-10

### Added
- **Declared sets are enforced (rule 6.1).** A candidate's `columns` list and its gap `targets`, and the new
  optional `[rescue] targets`, must equal the evidence's columns and targets: `decide` refuses evidence read on
  more, fewer or other names, since a family read on fewer than the prereg named loosens its correction. Unknown
  `gap` keys are refused (`name`, `register`, `form`, `targets`, `note`).

### Fixed
- **A one-member block** (e.g. a block whose only member is one model) no longer gets a leave-one-out fit with an
  empty block. `plan` writes none and `decide` keeps the member as `sole_member`. Candidate coverage fits are
  unchanged. Membership schema 1.2.

## 0.94.0 — 2026-12-10

### Added
- **Guard k (rule 6.5): `space fit --fixed-k-rule place-all`.** The fixed k is lowered to the place-all k: the
  smallest stable k′ (rule 5.4), over the folds, of the presence patterns of the rows an outside target is scored
  on. Every such row is placed, unless no member is present on it. Recorded as `fixed_k_place_all`, with the
  pattern that binds. `space membership plan` gives every guard this rule. Leave-one-out and candidate fits keep the
  base k.
- **Candidates with split members (rule 6.13).** A prereg candidate may declare `members`, its own split members
  (e.g. `pose` → `pose_people`, `pose_person`, `pose_pair`). It is one candidate, with one V0 and one gap read. Its
  coverage fit scores each member. `decide` admits the members shown not covered (`members_admitted`;
  `admitted_members` in `membership.json`), and an unscoreable member can't show it.
- **`validity_waived`** (a candidate with no construct to validate, reason declared) and **`[validity]
  adjustment`** (`holm` | `max_t`; max-T evidence is not Holm-adjusted again, and evidence must match the prereg).
- **Gap form (rule 6.7).** A candidate's `gap` declares `form`. `feature`: Holm over targets on permutation p-values.
  `brain`: rule 6.6's form per target section, read by the new `brain_target_verdict` with `[entry] brain_*`
  thresholds (Holm over sections within each subject, the subject share, and the median ΔR² floor in the same
  section). Rescue evidence may use the same per-ROI `targets` form.

### Changed
- Membership schema 1.1. `docs/space-rules.md` 6.3, 6.5, 6.7 and 6.13 state the rules generically. 6.7's
  "grouped bootstrap" is replaced by a permutation null with refit: a bootstrap of fixed predictions can pass on
  noise.

## 0.93.0 — 2026-12-10

### Added
- **Unit splits** (`CorpusSpec.unit_splits`). A corpus whose staged root holds units of more than one split
  declares it, and its `inputs/unit_splits.csv` (`unit,split`) names each unit's split. `extract.py aggregate`
  builds the group tables a block fit reads from the `fit` roles' split only; every other split gets its own
  tables under `<corpus>/groups/<split>/`, checked complete against that split's units. A unit missing from the
  file, a split no role declares, a missing file, or a file for a corpus that does not declare it is refused.
  The registry refuses a `unit_splits` corpus whose fit roles do not name exactly one split other than `all`.

### Changed
- `friends` declares `unit_splits`, and its fit roles name `fit-episodes` (its brain roles already named
  `dev-episodes`), so a rebuilt friends group table cannot take in the development episodes.

## 0.92.1 — 2026-12-09

### Fixed
- `fetch.py semeval-2022 --articles`: a rerun asks for links never asked before those that went unanswered. Each unanswered link can spend ~25 min per request in retries, so a rerun in hash order could spend its whole time limit on the same few dead links.

## 0.92.0 — 2026-12-08

### Added
- **Candidates** (battery 0.8, rule 6.11). `battery.CANDIDATES` pins models proposed for a block and not yet
  admitted: `moten`, `vjepa2` and `pose` (D), `oasis` (V), from viz2psy 0.25.0. Their sidecars pass
  `battery --check`; they are in no block, no group table and no pass cell's `"*"`, and `space fit --members`
  refuses them. `extract.py run --model <candidate>` scores one on the units a pass cell pins, `plan` shows each
  screen cell's progress and the unit positions left, and `aggregate --model <candidate>` writes its own table
  under `<corpus>/groups/candidates/`.
- `pose` is fitted as three members by where its columns are defined (`pose_people`, `pose_person`, `pose_pair`),
  with gates `person_facing` and `pair_facing`.
- Rule 6.7 covers a block with no relation: the candidate names an external register, and its gain is read over
  every block of its modality.
- **SemEval-2022 Task 8, the L metric development set.** The record holds links and ratings only.
  `fetch.py semeval-2022 --articles` gets each English article's page from the Internet Archive (the capture nearest
  New Year 2020; one request at a time, resumable, never the live site). `article_text.py` turns the pages into text
  (needs trafilatura), dropping the sentences a site repeats under three or more headlines (paywall and copyright
  notices, menus) before its length floor. `stage.py semeval-2022` stages the articles and `inputs/pairs.csv`, reading no rating;
  `extract.py` has `text` and `sentence` sources. Articles are keyed by link: the source's own ids repeat.
- **SemEval-2026 Task 4, the L metric set.** `stage.py semeval-2026 --split dev|test` stages the Track A stories
  (id = a hash of the text, so a story shared by two triples or two splits has one id) and `inputs/triples.csv`.
  It reads no label. `extract.py` scores them whole (`text`) and one sentence per chunk (`sentence`).
- **VidOR, the V-A gate.** `draw.py probe` tabulates a video directory (duration, audio stream, mean volume);
  `draw.py match` pins a draw whose joint distribution over quantile bins follows a reference table, or writes
  nothing. `stage.py vidor` stages a pinned draw's soundtracks and, with `--media-root`, copies its videos;
  `extract.py` scores them as `vidor/audio` and `vidor/video`, through the same video path as AVCaps.
- **Fit-corpus scripts for the 0.3.0 read sets, registers and TVC.**
  - `fetch.py`: Song Describer, VidOR, Peterson et al. 2018, TVC, SemEval-2022 Task 8 (pair tables),
    SemEval-2026 Task 4, the Expresso / EARS recordings ParaSpeechCaps cites (EARS by HTTP range, Expresso
    streamed once), and a pinned COCO draw. Each source is pinned to a record, revision or commit and checked
    against its published digest where there is one.
  - `draw.py coco`: disjoint draws of COCO images outside the fit set, stratified on the joint supercategory
    flags; refuses a draw off the fit set's prevalences and never overwrites a written one.
  - `stage.py`: `giordano`, `envisounds`, `song-describer`, `paraspeechcaps` (one recording per unit, captions
    where they exist), `coco` and `peterson` (stills: central square at 425 px, the V fit grain), `tvc`
    (captions keyed by episode, so grouped folds keep an episode together). A corpus with no fit or register
    role is staged only into a `HELDOUT` root.
  - `extract.py`: the matching `image`, `audio`, `audiocap`, `humancap` and `caption` sources. Caption shards of
    the new corpora never split one stimulus.
- **Clotho validation, held out.** `stage.py clotho --split validation` stages the AL gate
  split alone into a durable root holding a `HELDOUT` marker (ids `ext-clotho-val-<hash>`),
  as the LibriSpeech held-out splits are. A validation clip that also ships in development is
  dropped, as eval's is. Without `--split`, clotho stages the fit root's development + evaluation
  as before, and never into a `HELDOUT` root.
- **LibriSpeech dev splits in the fit-corpus scripts.** `stage.py --split` takes
  `dev-clean` and `dev-other`, and `fetch.py librispeech --subset` takes `dev-other`
  (it already took `dev-clean`). They are staged like test-clean / test-other: only
  into a durable root holding a `HELDOUT` marker. The registry already declares them
  (ALs gate dev-other, bar dev-clean).

### Fixed
- **`viz movies` replaces its files instead of writing into them.** A rebuild no longer
  changes copies of the bundle that are hard-linked into another tree.

### Docs
- **`docs/space-rules.md`**: the psytwill-space rules (from 0.3.0), numbered as
  the code cites them (`rule 5.4`, `rules 6.1-6.10`), each with its declared
  default and the command or module that carries it out. Linked from the README.

## 0.91.0 — 2026-12-04

Minor: the framing table's sha256 is recorded, not compared (space rule 3a.4).

### Changed
- **`sidecar.FRAMING_RULE_KEYS`** is now `stage0` + `stage0_version`. The
  table sha moves to the new `FRAMING_RECORDED_KEYS`: `input_framing_rule`
  still reads it, and `framing_rule_key` no longer compares it. So
  `build_features` stacks, and `space fit` / `space project` load together,
  video inputs framed under different framing tables (a table extended with
  a new corpus's rows, or a corpus framed under its own reviewed table). A
  different stage 0 or stage-0 version is still refused, as is mixing a
  declared input with a pre-0.17.0 one. Rule 3a.4 already said this, and the
  fit-corpus driver's `framing_current` and `psytwill.parity` already worked
  this way. Whether a file's box matches its table row is their per-file
  check, not this one.
- **A features table's `input_framing`** gains `framing_table_sha256s`, every
  table its video inputs were framed under, sorted. `framing_table_sha256`
  keeps the single sha when there is one and is `null` when there are several.
  Each input's own sha is still in its `inputs` entry.

## 0.90.0 — 2026-12-03

Minor: version floors in the battery. Battery 0.7.

### Added
- **`BatteryModel.min_version`**: the oldest extractor version whose output a
  pin accepts. It is for a model whose output changed while its checkpoint
  string did not, which the checkpoint check cannot see. `check_sidecar` reports
  an older sidecar, or one that records no `extractor_version`, as
  `version_below_floor`. Group sidecars are checked input by input. `_validate`
  refuses a floor that is not a version or is above the clamp. `to_records`
  carries `min_version`; `battery.version_key()` parses a version.
- **`faces` floor: viz2psy 0.21.0.** From 0.21.0 YuNet detects at a 540 px
  short side with score >= 0.8 (psytwill-space rule 3c.1, one detector per
  gate). Before that it ran at score >= 0.9 on the native size, under the same
  checkpoint. Faces sidecars older than 0.21.0 now fail the check, so
  `fitcorpus/extract.py` counts them as todo and `verify` lists them. The
  earlier done-check passed them because the checkpoint matched.

## 0.89.0 — 2026-12-02

Minor: the probe family (psytwill-space 0.3.0 rule 6.12). A probe head reads a
stored backbone table on CPU instead of re-running the backbone per head, so
adding a probe costs a CPU pass, not a GPU one. Battery 0.6.

### Added
- **Backbones** (`battery.BACKBONES`: `vitl14`, CLIP ViT-L-14 / OpenAI, 768).
  A backbone is pinned like a member, so its sidecars pass `check_sidecar` and
  `check_registry` counts it in both directions, but it is never a block
  member, never attached and never aggregated. `vitl14` leaves `NOT_ADMITTED`.
- **`BatteryModel.backbone`**: the backbone a model is a head on
  (`aesthetics`, `context_affect`, `experiential` read `vitl14`). Validation
  refuses a head on an unknown backbone, in another extractor, or whose
  checkpoint does not read `<backbone>+<head>`. `battery.heads_on()`;
  `psytwill battery` lists each backbone and its heads; `to_records` carries
  `backbone`.
- **`fitcorpus/extract.py` stores the backbone and applies heads from it.**
  - Every viz2psy source declares `vitl14` just before its first head, so a
    pass cell's `*` extracts it.
  - A head cell runs `viz2psy head <model> <unit>/vitl14.csv` (viz2psy >=
    0.24.0) and is skipped while that table is not done.
  - A head written from a backbone is done only while the table's sha256
    equals the one its sidecar records. A head scored on images (no
    `backbone` block) is carried as before.
  - `run --model <head>` is a CPU-only job over units whose backbone exists.
  - Backbones are never aggregated into group tables.

### Changed
- **Battery 0.6, re-clamped 2026-12-02** against the releases current that
  day: viz2psy 0.24.0 (the first with `viz2psy head`), aud2psy 0.24.0,
  word2psy 0.14.0. No member, pin, gate or inventory changes.


Minor: projected families are labelled, and a release's store tables are
archived instead of overwritten (psytwill-space 0.3.0 rule 8 / 8.4).

### Added
- **Contract B labels on every projected model** (`release project`). Block
  and relation coordinates are `opaque` / `embedding`; `<prefix>_k_prime` and
  `<prefix>_gate_class` are `opaque` / `bookkeeping`, so no label-based
  selection sweeps them into a space. The family sidecar is schema 1.4.
- **Window labels by the widest member** (Contract B 1.4). A direction's
  loadings are dense, so on a block whose members declare windows every
  projected column declares the widest: `event` if any member column is, else
  the most seconds with `window_align` (the members' `centred` on a centred
  table, `trailing` on a `--causal` table), else `grid`. A block keyed without
  time declares none; one undeclared column leaves the block undeclared. A
  centred table over a block mixing centred and trailing windows is refused,
  and so is a family where one model would carry different window labels in
  two tables (labels are per model; write such tables as separate families).
- **A BIDS-style column sidecar per family table** (`<table>.json`): every
  labelled column, in table order. Moved aside with the family by a later
  release.
- **`psytwill features` archives a store table built from another release.**
  When `-o` exists and its models name another release
  (`<release>@<version>:`), the table and sidecar are first copied to
  `<dir>/_archive/<release>_<version>/` (`-` as `_`), listed in that
  directory's `SHA256SUMS` and checked; the new sidecar records
  `archived_previous`. Rebuilding from the same release, and every extractor
  group, archives nothing. A table built from several releases, or an archive
  already holding other bytes under the same name, is refused.

### Fixed
- A relation column's `nulls.when` and description now say what rule 7.2
  does: undefined unless the row is placed at its block's full k (0.87.0
  shared the block wording, "past this row's k'").

## 0.87.0 — 2026-12-02

Minor: `release project` places each row at its presence pattern's k′ and
gains the causal view (psytwill-space 0.3.0 rules 3b.3, 3e.1, 5.4).

### Added
- **`release project --causal TABLE`** (rule 3b.3). A time-keyed table is
  read causally, as `space project --causal` reads it: each centred window's
  value moves to t + w/2, and a member is absent where no value lands (the
  first w/2 of each clip). Those lead rows are placed at their pattern's k′,
  never dropped. Each grain records its `alignment` (`centred` or `causal`)
  and the shifts in `window_reads`. A table without a time key, or a fit
  without window labels, is refused.
- **Per-row placement columns.** Every family table carries
  `<prefix>_k_prime` (the k′ the row's block coordinates were placed at;
  0 = unplaced) and `<prefix>_gate_class` (the row's presence pattern: its
  class in the fit's placement contract, `complete`, `undeclared`, or
  `unaligned`). Each is a model of its own (`kind: placement`; the class
  column `dtype: string`), so a prefix sweep never reads either as a block
  dimension.
- Each grain's sidecar records `placement`: every presence pattern met, with
  its rows, k′ exists / stable and cond, the contract's source and cond_max.

### Changed
- **A row with absent members is placed at its pattern's stable k′**
  (`psytwill.placement.place_at_k_prime`), by least squares on its present
  members at that k′, not truncated from a placement at k. Columns past k′
  are NaN, declared in `nulls`. Before, such a row was placed at the block's
  k whenever the solve existed, however ill-conditioned (rule 5.4's cond
  bound was not applied), and left unplaced otherwise. Complete rows are
  unchanged, bit for bit. Relation columns stay NaN on a row below the
  block's k (rule 7.2).
- `n_unplaced` now counts rows with no coordinate; the new `n_below_k`
  counts rows placed at 0 < k′ < k. `row_accounting` flags both
  (`unplaced_<model>`, `below_k_<block model>`).
- A fit without a placement contract (space schema before it) gets one
  computed at projection from its basis and the battery's gates; the
  sidecar says so.

## 0.86.0 — 2026-11-30

Minor: the release card, E3 and the remaining release pins (`psytwill.card`),
release schema 1.9.

### Added
- **The release card.** `release write` generates `<stem>_card.md` beside
  the release from the pinned manifests and pins it by sha256. The card
  holds:
  - each block's declarations (members, windows, criterion, folds, corpus
    weights, attached members, named views, membership pass);
  - placement: k′ per gate class with cond, and the placed share per corpus
    (flagged below .95);
  - E3;
  - relations and absences;
  - exclusions by kind, with each artefact's row arithmetic;
  - registry and parity warnings;
  - attached members, the pass manifest, what the release supersedes, and
    the tier status.
- **E3, the window share per block direction** (`<stem>_e3.csv`, pinned).
  - A direction's unit vector over the member-scaled coordinates is mapped
    back to each member's z-scored columns through the member's rotation.
  - The squared entries split the direction exactly (they sum to 1).
  - They are summed per declared window value: the column's Contract B 1.4
    label, else its member's window, `untimed` in a block keyed without time.
  - A block whose weights hold no block map is recorded as unavailable.
- **Release schema 1.9 pins**, all checked by `load_release`:
  - `views`: each block's `<fit>.views.json`, or `--views BLOCK=FILE`.
    Refused when it names another fit.
  - `membership`: `--membership`, one per block. Records whether its members
    match the released block.
  - `pass_manifest`: `--pass-manifest`, validated, frozen or not.
  - `supersedes`: `--supersedes`, an earlier release or an erratum file.
  - `labels.table_sha256` / `columns_sha256` (M18b.1).
  - `tiers`: `--tier C=pending`.

## 0.85.0 — 2026-11-30

Minor: typed exclusion lists and row arithmetic (`psytwill.exclusions`),
release schema 1.8. Fit outputs are unchanged; manifests gain fields.

### Added
- **Typed exclusion lists.** A list's sidecar (`<list stem>.meta.json`)
  declares why each row leaves: a kind (`holdout`, `sampling`, `structural`,
  `quality`) per **reason**, with a rule and its version. A rows table must
  declare every reason in its `reason` column. An id list declares a
  `default_reason`, plus `id_reasons` for exceptions. One list can therefore
  hold several kinds.
- **`psytwill space exclusions declare | show`** write a declaration and
  print one. `show` exits non-zero when any row's reason is undeclared.
- **Row arithmetic.** Every writer records `row_accounting`: source − rows
  removed per list and reason (with the kind) − rows left out for a counted
  reason = rows kept.
  - `space fit` counts rows not held by every input, and undefinable rows.
    The block manifest gains `n_rows_aligned`.
  - `space relate fit` counts keys only one side holds, and pairs with a NaN.
    `pairing` gains `n_paired` and `n_excluded`.
  - `release project` removes no row. Each grain records its rows, with the
    unplaced rows per model counted as kept.
- **Release schema 1.8.**
  - `release write` refuses an exclusion list that does not declare every
    reason it holds.
  - It pins each declaration (`exclusion_declarations`: sidecar sha256,
    reasons, rows per reason) and copies each block's and relation's
    `row_accounting`. `load_release` refuses a release whose declaration has
    changed since.
- **`release verify` closes the arithmetic** for every block, every relation
  and every `--families` grain. It fails when a recorded sum does not close,
  and warns when an artefact records none (written before 0.85.0).

### Changed
- `cli._exclude_rows` returns `{key: reason}` instead of a set of keys.

## 0.84.0 — 2026-11-30

Minor: fit <-> projection parity (`psytwill.parity`), release schema 1.7.

### Added
- **`psytwill.parity`.** Each block member has a parity key, read from its
  producer cells' sidecar fields (never from text):
  - checkpoint and preprocessing;
  - the speech gate, with its minimum and window;
  - `window_sec`, plus the Contract B 1.4 window labels (`window_sec`,
    `window_align`);
  - framing `stage0` and `stage0_version`;
  - the layout: `packed` when the cell's features table records segments,
    else `per_recording`.

  The producer version and the framing table's sha256 are recorded, not
  compared. Parity warns and never refuses. There are two warning kinds:
  `undeclared` (a field is missing on one side) and `differs` (both sides
  declare it, with different values).
- **The framing box is checked per cell, not across sides.** A video cell's
  recorded box (crop, stored size, pixel aspect) is compared with its own
  framing table's row for that file. The two sides frame different files.
  Only cells that read frames are checked (viz2psy, or a sidecar with
  `input.framing`). An audio producer reading a film's sound track has no
  box. `verify` and `release project` print how many cells were checked.
- **Members resolve through the declared split map** (`faces_extent` →
  `faces`), never a name prefix. A table without `speech_rate` does not feed
  it its `speech` cells. A member that no cell feeds is an `undeclared`
  warning; it does not drop silently out of the report.
- **Release schema 1.7: `parity`.** `release write` records the parity key
  of every fit cell (per block, member, field: each value and its cell count)
  and the fit side's own warnings: values mixed within a member, boxes, and
  sidecars it could not read. It prints them. `build_release(parity=False)`
  skips the sidecar reads.
- **`release project` compares its input cells with the release's record**
  and writes the warnings to the family sidecar (`input.parity`). It prints
  them as well. A release older than 1.7 has no record, so the fit side is
  read at projection.
- **`release verify` recomputes both sides.**
  - It reads the fit cells again. Any field that changed since the write is a
    `since_write` warning.
  - With `--families PATH...` it checks every `release project` family
    written from this release file. Families are matched by the release's
    sha256, or by name and version for a family that predates the sha. A
    PATH is a sidecar, or a store directory searched two levels deep.
  - `--parity-table CSV` writes every warning. `--no-parity` checks the pins
    only.

## 0.83.0 — 2026-11-30

Minor: an efficiency pass over the whole package. Each change was checked
against 0.82.0 by a test showing equal outputs (to 1e-12, and bit-identical
where the order of floating-point operations is unchanged), and each has a
measured time or memory gain. Space fits, placement and membership give
bit-identical outputs on the same CPU type (BLAS kernels differ between
CPU families, as before). The few intended output changes are under Changed;
bullets elsewhere that can move a last digit say so. No schema or battery
version changes.

### Changed
- **Readout control (`matched_subspaces`).** Each candidate's captured share
  is read from X's eigenvalues, and a full basis is formed only for the kept
  draws (about 3× faster). Outputs differ on rerun: readout control reads
  differ at rounding level, kept bases differ from 0.82.0 by column signs
  within the same subspaces, and a draw tied within an ulp of the cut can be
  swapped.
- **RBF CKA of a numerically constant space reads exactly 0.0**, as linear
  CKA already did. A constant space is one with identical rows, or distances
  that vanish against the bandwidth. Before, such a space read an arbitrary
  value normalised from rounding residue. Outputs differ on rerun for that
  case.
- **`timelines.load_item_features` returns only the held
  (stimulus_id, voice) rows,** not the full stimulus × voice product. The
  dropped rows were all-NaN, and `build_timeline` output is unchanged.
- **`readout` refuses a whole-battery set up front.** When a strict or
  nameable set spans every battery column and a control is requested, the
  refusal now comes before any read runs, with the same message. This
  affects refused input only. An input that also has another defect now
  names the whole-battery span first, where the defect is one the strict
  read, or the nameable set's own read, would have reported (such as a
  single group).
- **`psytwill viz movies --jobs N`** (default 1, serial) runs the per-film
  2D MDS projections in N single-threaded worker processes. Trajectories and
  payloads are bit-identical to a single-threaded serial build.
  `build_movies_bundle`, `compute_projections` and
  `compute_family_projections` take the matching `n_jobs` keyword. A script
  that passes `n_jobs > 1` needs the usual `if __name__ == "__main__":`
  guard.

### Performance
- **Space fits** (outputs bit-identical):
  - Masked block placement (`scores_from_concat`) deduplicates presence
    patterns on bit-packed rows. On a synthetic gated block, fit_block time
    fell by about 40 %.
  - A fit builds each fold's held-out concatenation once for all gate
    classes (`class_keeps` gains an optional `held`).
  - The ridge k criterion reuses each member's neighbour graph across the
    k schedule (`check_member` gains an optional `knn_cache`).
  - `matched_subspaces` keeps only the n nearest candidates while drawing
    the pool, so its memory no longer grows with the pool size.
- **Features and CLI:**
  - `psytwill features` checks each input's checkpoints, `nulls` and
    framing once against the inputs before it, rather than quadratically. It
    also splits numeric and string columns in linear time.
  - Stacking tables with identical `labels` blocks skips the column diff.
  - `psytwill --help` and CLI startup no longer import
    numpy/pandas/scikit-learn/scipy/pyarrow, which saves about 1 s per
    invocation.
  - Chunked `space project` reads slice-independent inputs once per command
    rather than once per chunk: model lists, sidecars, framing and the
    exclusion files.
  - The duplicate-row-label refusal is linear. Its message is unchanged.
  - `space view apply` writes its long-form table one row group at a time.
    The file is unchanged.
  - `staging.pack_groups` and `staging.split_recordings` run in linear time.
- **Space comparison and models:**
  - RBF CKA centres its kernels by means, O(n²) rather than O(n³).
    Rounding-level differences: under 1e-15 relative at the default
    bandwidth, and up to about 1e-11 at an explicit near-flat bandwidth,
    where the old form was the less accurate one.
  - Linear CKA uses the n × n Gram form when a space has more columns than
    rows (under 1e-14 relative).
  - Comparing many spaces computes each space's RSA and CKA state, and its
    neighbour graph without a permutation null, once. Its participation
    ratio and NaN rows are also read once.
  - kNN graphs select neighbours by partition and no longer hold an n × n
    index array, roughly halving peak memory. Neighbour sets and tie order
    are unchanged.
  - Split-half reliability groups replicates in one pass.
  - CV CCA and relation permutation nulls centre once per fold. p-values,
    counts and shared dimensions are unchanged; null quantiles agree to
    1e-12, so last digits can differ on rerun.
  - `fit_relation` reuses its CV fold fits for float64 input.
    `decompose_spaces` fits a source's fold whiteners once per row set.
  - The random-span reproducibility baseline reads draws through one QR
    when the rows' spectrum and offsets keep both reads within rounding
    (agree to 1e-12). Otherwise it reads directly, as before.
- **Timelines, compose and release:**
  - `timelines` reads only item columns and no longer pivots the stimulus ×
    voice product.
  - `compose` numbers chunks and fills empty bins without per-row loops, and
    reads each gridded store's time column once per stream.
  - Item masks, the centre rule and the causal shift sort once per unit and
    test containment by binary search.
  - Frame rendering keeps compressed bytes and encodes each display once.
    Frame files are byte-identical.
  - Grid-to-interval projection groups the interval index once.
  - `space release write --attached` walks each root once.
- **Bench:**
  - The triplet noise ceiling counts answers in long form.
  - Bootstrap intervals draw in bounded blocks from the same generator.
  - Congruence and event-boundary bootstraps rank and correlate a block of
    draws at a time.
  - RDM scoring ranks once per draw, and the RDM comparison skips noise
    ceilings it does not report.
  - A concatenated arm reads each table once.
  - Results are unchanged.
- **Viz:**
  - `viz movies` picks each film's rows in one grouping pass.
  - The movies viewer reads theme colours once per redraw (pixel-identical).
- **Operator scripts** (`scripts/fitcorpus/`):
  - A GigaSpeech `--max-groups` pilot reads only its own groups' audio.
  - `extract.py carry` parses a packed unit's tables once and stream-copies
    unchanged files.
  - AVCaps staging probes clips up to 8 at a time, keeping their order and
    the first error.
  - `extract.py aggregate` lists only the requested corpus's units.

### Fixed
- `matched_subspaces` raises SpaceError unless `n` is an integer ≥ 1.
  Before, `n=0` reported a misleading "0-th nearest" error, and a negative
  `n` indexed the pool from its end.
- `check_member` with a `knn_cache` refuses invalid arguments in the same
  order as without one.
- Composed-run frame rendering closes multi-frame source images (animated
  GIF/PNG) after reading them.
- `space release write --attached` skips a sidecar whose `models` is not an
  object when it re-reads it, rather than raising AttributeError.
- `viz movies` no longer fails when one projection family's
  transcript-chunk table sorts before another family's frame table.

## 0.82.0 — 2026-11-29

Minor: a review pass over the whole package, with method corrections that
move values (Changed) and bug fixes in every module (Fixed). Bench schema
0.2 → 0.3, compose schema 1.1 → 1.2, subspaces schema 1.0 → 1.1. Unchanged:
space schema 1.25, features 1.3, family 1.1, relate 1.4, decompose 1.0,
release 1.6, `matrices.meta.json` 1.0 and battery 0.5. Many bullets change
outputs on rerun of inputs that were valid before; each one says so.

### Changed
- **Space fits and placement:**
  - **Corpus-weighted fits use one reliability-weighted Bessel term.** Under
    `--corpus-weights equal|tempered`, member whiteners, the complete block
    covariance and each pairwise-complete block entry divide by V1 − V2/V1
    over the rows they use (V1 = Σw, V2 = Σw², weights renormalised to those
    rows), not N − 1 (whiteners, complete block) or Σw − 1 (pairwise, which
    could reach zero or flip an entry's sign on a pair co-present on few
    low-weight rows). A direction of one member that no other shares now
    reads block eigenvalue 1 under weights too, the baseline of
    `shared_subspace`'s 1 + c floor. A member, block or column pair whose
    effective count V1²/V2 is below 2 is refused. Unweighted fits are
    unchanged; unit weights give N − 1 exactly. Outputs differ on rerun for
    weighted fits: member whitener eigenvalues grow by a per-member factor
    and whitened scales shrink by its square root, so `space project` scores
    rescale (uniformly for a complete fit). For a complete weighted fit,
    block components, block eigenvalues and block PR are unchanged (PR is
    scale-free). With an
    absent member the members' factors differ, so block components,
    eigenvalues and PR move slightly, and with them k walks and placement.
  - **Placement reads V's singular values absolutely.** A masked placement
    exists when s_min(V[present, :k]) > `EXISTS_TOL` (1e-8; was relative to
    s_max), and is stable when max(s_max/s_min, 1/s_min) ≤ c (c still 2.3).
    This applies to `k_prime`, `placement_contract`, the row census,
    `class_keeps` and `BlockMap.scores_from_concat`, which now leaves a row
    unplaced where its present members hold only a vanishing share of the
    leading components. `placement.EXISTS_REL_TOL` is renamed `EXISTS_TOL`.
    Outputs differ on rerun where a presence class's slice is one column or
    has uniformly small singular values: `placement.classes` k′ and conds,
    census k′, `keeps`, and which masked rows `space project`, fold scoring
    and the membership pass place.
  - **Variance-matched random subspaces are drawn in X's column space.**
    Eigen-directions at or below 1e-12 of the largest are dropped, and k
    must lie below X's rank. Full-rank X matches the former draws to
    rounding. Outputs differ on rerun for rank-deficient batteries: readout
    `control_r2`, `control_knn`, their percentiles, `gamma_bracket` and
    `control_share_range`; k ≥ rank is now refused.
- **Features, matrices and families:**
  - **CSV key columns are written exactly.** `psytwill features` (`time`,
    `onset`, `offset`) and `space release project` (family key columns)
    write keys as Python repr, the shortest text that reads back as the same
    float; value and coordinate columns keep `%.6g`. Parquet is unchanged.
    Keys past six significant digits no longer round into each other or off
    their grid. Outputs differ on rerun: integer-valued float keys read
    `10.0` (was `10`), and long keys are exact.
  - **Mixed-unit profiles are z-scored before correlation and spearman.**
    `psytwill matrices` z-scores every profile space per column before every
    metric, except profiles whose columns share one unit (`emotion`,
    `sentiment`; `spaces.HOMOGENEOUS_PROFILES`). Before, the largest-unit
    column set every row's correlation. Cosine and euclidean are unchanged.
    `matrices.meta.json` records `column_zscore` per matrix. Outputs differ
    on rerun: correlation and spearman matrices (and their transition and
    diagonal rows) of every non-homogeneous profile space.
- **Analysis:**
  - **decompose and relate gate shared components on the permutation p.** A
    component is shared when its permutation p ≤ `prefix_alpha`, so `shared`
    and `p_value` always agree, and `fit_relation`'s k rule uses the same
    gate. `n_perm > 0` with 1/(n_perm + 1) above `prefix_alpha` is refused
    (at the default .01, fewer than 99 permutations). `decompose --help`
    describes the gate and the floor. Outputs differ on rerun: `shared`,
    `shared_dims` and relate's k can drop by one at the threshold, relate's
    `k_rule` text changes, and small permutation counts are refused.
  - **`space relate check` requires the null too.** With `--n-perm` > 0 a
    component reproduces only when r ≥ r_min and r > its null quantile, for
    count and prefix alike; the count line says "and > null q<level>".
    Outputs differ on rerun on small or autocorrelated held-out sets.
  - **`direction_reliability` cross-fits its Procrustes rotation**
    (`align="procrustes"`). The rotation is fitted on one part of the rows
    and rho scored on the other, then swapped and averaged, removing the
    positive bias that fitting and scoring on the same rows gave on noise.
    The parts are alternating finite rows, or whole units by hash parity
    when the new `labels=` and `seed=` are given (as
    `shared_unique.unit_halves`). It is refused when a part has fewer than
    k + 1 rows, where the rotation is arbitrary, and when a split leaves a
    part empty or labels do not match the rows. A small downward bias
    remains where the rotation is determined, growing with k/(n/2).
    `align="sign"` is unchanged. Outputs differ on rerun: procrustes rho.
  - **The `space subspaces` gate draws its random baseline on the compared
    rows.** The baseline is drawn on the rows each object's halves are
    compared on (where the reference is finite), not on every reference row.
    The gate records `eff_dim_h0` / `eff_dim_h1` and `random_n_rows`, and
    `reason` notes a baseline on fewer rows. Subspaces schema 1.1; 1.0 files
    still load. Outputs differ on rerun for objects read on part of the
    common rows.
- **Compose (schema 1.2; existing composed outputs recompose):**
  - **A gridded item starts on its first covered bin**, the bin its untimed
    rows start at, not the bin holding the onset, so an off-grid item keeps
    its first frame. Outputs differ on rerun: gridded rows of off-grid
    onsets move by one bin; on-grid onsets are unchanged.
  - **A contested grid bin has one owner.** When two presentations both keep
    a bin, it goes to the one covering it more (ties to the later onset), for
    every model at once: a model the owner lacks leaves the bin empty. Every
    composed key is unique, and the sidecar records `grid.contested_bins`.
    A full grid keeps NaN rows for a model that lost every bin. Outputs
    differ on rerun: dense runs lose duplicate rows, and a presentation that
    loses every bin has no rows.
  - **`compose --media` renders each frame by compose's bin rule**, one
    frame per bin (`ceil(run_end / window)`), with `--min-coverage` passed
    through. Outputs differ on rerun: frames of off-grid onsets show
    different images, and no trailing frame is written at `run_end`.
- **Bench (schema 0.3):**
  - **`BENCH_SCHEMA_VERSION` 0.2 → 0.3; compare and select refuse a schema
    mismatch.** The sidecar format is unchanged, but values move: boundary
    snapping with edge boundaries dropped, seeded grouped folds, fractional
    odd-one-out tie credit, norm-keeping prototypes, scaled within-
    participant rank ceilings, and the bench fixes below. `bench compare`
    and `bench select` refuse runs whose `bench_schema_version` differs or
    is missing, naming the run(s) to rerun; select also refuses member runs
    older than the current schema, since it re-scores their folds. Both
    stamp the schema their inputs agree on. Outputs differ on rerun: any
    comparison or selection against a run from an earlier release fails
    until that run is rerun.
  - **`bench boundary` snaps each boundary to its nearest grid bin** and
    scores it with the same centred `2*half+1`-bin window as its controls;
    one whose window leaves the film is dropped and counted in `n_dropped`.
    Outputs differ on rerun: `window_value`, `delta`, `delta_std`,
    `dropped` and every summary block.
  - **`bench compare` marks top1 not comparable** (`top1_comparable`,
    overall and per subset) when the joined items' `n_candidates` differ;
    the difference is still reported, with verdict `n/a`. The items file
    gains `n_candidates_a` / `n_candidates_b`.
  - **Grouped CV folds shuffle with `--seed`**, and `bench nextwindow` folds
    its films with the seeded KFold. Outputs differ on rerun: nextwindow
    scores and `*_minus_persistence`, within-stimulus mapped retrieval, and
    reconstruct's `cv_r2`.
  - **`bench oddoneout` shares a tie's credit**: a k-way tie for the most
    similar pair gives 1/k when the human's choice is among the tied items;
    `correct` is a float column. Outputs differ on rerun: accuracy of runs
    with ties.
  - **Prototypes keep their rows' magnitude**: replicates are averaged as
    unit directions and rescaled by their mean norm, so a single-row item is
    its row. Outputs differ on rerun: rating, mapped retrieval and mapped
    congruence for every model, and every task for 1-D models.
  - **`bench rdm` noise ceilings average rank-transformed RDMs** (Nili et
    al. 2014), each participant's ranks scaled to (0, 1) over the pairs they
    judged and retaken on every item draw. Outputs differ on rerun:
    `ceiling_lower`, `ceiling_upper`, `share_of_ceiling_*` and their
    intervals; rho is unchanged.
- **Battery:**
  - **`battery --check` reports `extractor_missing`** for a sidecar (or a
    group input summarised from one) that declares a `schema_version` but
    names no extractor; inputs without a sidecar stay exempt. Outputs differ
    on rerun: `--check` can newly fail on such sidecars.
  - **`EXTRACTOR_VERSIONS` records the extractor versions live at the
    2026-11-13 clamp.** `BATTERY_VERSION` and `BATTERY_CLAMPED_ON` are
    unchanged. Outputs differ on rerun: the `psytwill battery` header and
    `extractor_version` in `--json` rows only.
- **viz movies:**
  - **Family trajectories take their stamp by compose's per-model rule.**
    Each battery model's stamp is read over the shown films, streamed in
    parquet batches, and battery models that disagree on the family's grid
    raise `InputError`; the family's window and stamp are inferred per (film,
    model). Released 0.81.0 took the stamp from the battery table's first
    row group and one window from the union of all films and models.
    Outputs differ on rerun: trajectory times (by up to half a window), or
    a refusal, for battery tables that mix grids or family tables whose
    films or models sit on different grids. Single-grid tables are
    unchanged.
- **Docs:** docstrings now state that `BlockFit.project(return_present=True)`
  reads a legacy (schema ≤ 1.3) structural-fill sentinel cell as absent,
  that `project --bins odd|even` ranks bins across models, that
  `compare_spaces` runs a repeated measure once, how `direction_reliability`
  splits its rows, and that declared-string feature values keep the default
  missing-value tokens.
- **`psytwill.windows`** reads features sidecars through the features
  module's own reader; behaviour and messages are unchanged.

### Fixed
- **Space fits, placement and views:**
  - A ridge fit whose final map holds fewer directions than its fold maps
    reads the per-member record at the k each fold was scored at. Outputs
    differ on rerun: such fits had empty per-fold scores and
    `passed_all_folds` false.
  - The unweighted whitener takes its PR from `thin_svd`'s singular values,
    so a solver non-convergence retries instead of raising. Outputs differ
    on rerun only at rounding (an exactly integer PR can shift its rank by
    one).
  - `fit_block` refuses `fixed_k < 1`; a negative k no longer slices
    components from the right. `label_windows` accepts an all-event member
    under an event window.
  - `k_prime` at k 0 records `cond_at_k` as null, not infinity, so the
    contract is strict JSON; a negative k is refused. Outputs differ on
    rerun: contract records at k 0.
  - `route_share` counts only the dimensions a route spans, at its numerical
    rank and independent of coordinate scale: a repeated direction counts
    once, a constant route or X captures 0, and a 1-D route is read as one
    column. Outputs differ on rerun for rank-deficient, constant or widely
    scaled routes.
  - `load_fit` restores the block PCA's negative-eigenvalue count instead of
    resetting it to 0. Outputs differ on rerun: records from reloaded
    pairwise fits.
  - `resolve_view` names absent members not in the block and takes them as
    any array or iterable. An `as_stored` view at k′ below the scores' k is
    refused when a member is absent from some row, as other views are,
    instead of truncating rows placed at the scores' k.
  - `ViewSpec` refuses booleans for alpha, k and weights, and a non-integral
    k, instead of reading them as 1/0 or truncating.
  - The placement contract records the battery version only when the gate
    table is the battery's own, default or passed; a custom table records
    none and is cycle-checked. `row_census` names disagreeing corpus
    lengths. Outputs differ on rerun: `battery_version` in contracts built
    on a custom table.
  - The `circular_with` flag marks only columns that entered the fit.
    Outputs differ on rerun: `circular_with` flags in fit records.
- **Features, labels, store and matrices:**
  - `psytwill features` confirms duplicate keys on the coerced key, so a key
    parsed as a number in one input and as text in another is refused.
    Outputs differ on rerun: tables that built with such duplicates refuse.
  - Id columns (`stimulus_id`, `voice`) are read verbatim: `"01"` stays
    `"01"`, and `NA`, `null`, `None` or `nan` stay text; only a blank cell is
    missing. Outputs differ on rerun: such ids in rebuilt tables.
  - A model declaring `"dtype": "string"` always goes to `value_str`, and a
    True/False column with blanks is stored in `value`. Outputs differ on
    rerun: such columns move between `value` and `value_str`.
  - Correlation and spearman give 0 for a constant row whose value is not
    exact in binary, not ±1; an all-infinite row stays NaN. Euclidean
    distance avoids catastrophic cancellation far from the origin, and a
    self-distance matrix has an exact zero diagonal on finite rows. Outputs
    differ on rerun: matrices with such rows or large offsets.
  - Named profiles no longer take a model's `{model}_n_pooled` column as a
    dimension. Outputs differ on rerun: affected profile spaces lose it.
  - `load_spaces` takes any iterable of models (a generator returned
    nothing) and refuses a zero, negative or non-finite window.
    `distinct_values` lists only values some row holds.
  - Stacked labels order sidecars by instant, and a missing or unparseable
    `created_at` sorts oldest. Outputs differ on rerun: which descriptive
    labels are kept can change.
  - A non-finite `window_sec` or `--select` bound is refused, and
    `write_labels` writes nothing on a refusal.
  - `refresh-labels` writes each input's label digest and sidecar timestamp
    even when the kept label block is unchanged.
  - The quilt build checks checkpoints only on the `--spaces` pairs it
    builds, and refuses `--diagonal` without a second input before
    computing.
  - `matrices.meta.json` gives an embedding's column pattern one placeholder
    per index digit, and cross pairing of profile spaces keeps the B side's
    name. Outputs differ on rerun: recorded patterns, space names and matrix
    keys.
  - The row cache keeps apart models whose names map to one file name,
    skips feature names with a newline, and cleans up temp files.
  - The features table sidecar is written atomically. Features tables, and
    segment reads and `features --refresh-segments`, refuse a sidecar of an
    unknown schema major.
  - A sidecar that is not an object, or whose `models` is not one, and a
    `prefixes` entry that is not a list of strings (a bare string was split
    into letters), are refused as `InputError`.
- **Analysis (compare, geometry, decompose, subspaces, relate, readout):**
  - `participation_ratio` uses `thin_svd` (no non-convergence crash) and is
    scale-free (no NaN at extreme magnitudes). Outputs differ on rerun only
    at rounding.
  - `participation_ratio`, `split_half_reliability` and
    `group_bootstrap_r2` refuse infinite values.
  - `split_half_reliability` drops NaN replicate rows, and
    `group_bootstrap_r2` drops NaN rows, centres before SST and refuses
    resamples with zero target variance. Outputs differ on rerun: values on
    data with NaN rows or large offsets.
  - `knn_indices` refuses `k < 1` and NaN rows, and the permutation nulls
    refuse `n_perm < 1`.
  - `compare_spaces` and `decompose_spaces` refuse spaces whose row labels
    differ. `compare_spaces` runs a measure named twice once and refuses a
    negative `n_permutations`. Outputs differ on rerun: duplicated measure
    rows are gone.
  - The CCA whitener refuses `rank_cap < 1` and a space with no columns.
  - The subspace reproducibility gate fails a spanless object (or
    reference) with a reason instead of raising. `span_overlap` reads
    constant columns as no span, with the floor set by the centring rounding
    error. Random orthonormal draws keep every column on an exact zero
    pivot. Outputs differ on rerun: nominally constant objects have
    dimension 0.
  - `RelationFit.conditional`, the score pairing, `check_relation` and
    `fit_relation` refuse degenerate couplings, empty tables, mismatched
    rows and a k above the full map's canonical directions. Outputs differ
    on rerun: such relations are refused instead of saved inconsistent.
  - `member_energy` and `direction_table` refuse `k < 1`.
  - `readout` refuses a repeated strict member (its columns were doubled)
    and a negative `n_perm`; `n_perm = 0` skips the k-NN null, recording
    `knn_p` and `knn_null_mean` as null. Outputs differ on rerun: those
    fields at `n_perm = 0`.
- **Timelines, carry, staging, compose, media, windows and project:**
  - Timeline lags, prior counts and context are computed within each
    subject, and rows sort by subject first. Outputs differ on rerun for
    multi-subject inputs.
  - Timelines, media maps, key maps and the leak guard read only `""` and
    `n/a` as missing ids; timelines parse feature values and times with
    defaults, and a `trial_type` of `none` names no type. A `ctx_` feature
    is no longer emitted twice; a non-numeric id gives a named error.
    Outputs differ on rerun: rows that dropped as unresolved now resolve,
    and duplicated columns are gone.
  - Carry gives a boundary row to one recording (the later), writes onsets
    inside the tolerance as 0.0, keeps path separators with the longest
    prefix winning, and ignores empty sentence ids. Restaged transcripts
    use the same boundary rule. Outputs differ on rerun: boundary rows,
    sidecar paths and `n_sentences`.
  - Compose judges gridded coverage per model, refuses missing, non-finite
    or negative durations, keeps zero-duration presentations (counted per
    run as `n_zero_duration`), reports a presentation in an unheld voice as
    unmatched, and records mtimes and registry tables in its up-to-date
    check. Outputs differ on rerun: rows added, a sidecar key, and one
    recompose.
  - `compose --family` with a trailing newline, and a store mixing bin
    starts and centres, are refused clearly.
  - Muxed audio is clipped to the run. Outputs differ on rerun for negative
    or overrunning onsets.
  - Windows shift an empty space, ignore masks on absent columns, set
    item-masked shifted cells to NaN, and read segment unit ids and group
    names as text. Outputs differ on rerun: masked shifted cells.
  - `project` refuses an index giving a chunk two spans, and every model
    emits its rows and `{model}_n_pooled` in every interval. Outputs differ
    on rerun: NaN rows and counts added.
- **Release and release projection:**
  - Packed-unit members are read through their item masks, as in `space
    project`; the family sidecar gains `input.grains.<table>.window_reads`
    (family schema unchanged). Outputs differ on rerun: boundary rows built
    from contaminated values become unplaced or masked.
  - Key-map and leak-guard ids are compared as text, and the guard leaves
    out the ids the relation fit excluded, recording the exclusion file and
    its sha256. Outputs differ on rerun: leak-guard verdicts and sidecar.
  - Attached members skip non-producer sidecars; two extractors recording
    one model name are refused unless the entry names its package; a pair
    naming one block twice and a repeated absent pair are refused.
  - A family from a release of a different name is archived, not
    overwritten, and its tables are found beside the sidecar.
- **Bench:**
  - Identification tasks refuse a non-finite similarity instead of ranking
    it first. Outputs differ on rerun: such inputs now fail.
  - Concatenated arms apply `--drop-ids` before screening and z-scoring.
    Outputs differ on rerun for such arms.
  - `bench boundary` matches controls in a film with no shot cut, drops a
    boundary whose widest caliper keeps fewer than `MIN_POOL` controls, and
    reports over fewer than two films without crashing. Outputs differ on
    rerun: film means and `n_dropped`.
  - `bench compare` refuses retrieval runs that pooled or dropped the query
    side differently, checks congruence outcomes match, and counts only
    scored pairs in congruence intervals. Outputs differ on rerun: interval
    `n` where a congruence was undefined.
  - Rating split-half reliability is NaN at r = −1 or a rounding step
    above, and counts only raters. Outputs differ on rerun: reliability and
    `half_size` for panels with non-raters or near −1 splits.
  - Congruence leaves out undefined scores, draws each outcome
    independently and reports `cosine` for zero-shot runs. Outputs differ on
    rerun: intervals of later outcomes and the zero-shot `metric`.
  - Retrieval keeps the query side's concatenation record when both sides
    name one spec.
  - Reconstruct applies its fit-row floor to the complete rows and writes a
    key with a string-valued part.
  - `bench select` refuses a retrieval statistic other than `pct_beaten` or
    `top1`.
  - `bench nextwindow` counts only films it scored and refuses when none has
    a candidate. Outputs differ on rerun: `n_films`.
  - CSV task tables, and every items file compare and select read back,
    keep ids as text. Outputs differ on rerun for numeric-looking ids: ids
    keep their zeros and bootstrap draws follow the string order.
- **viz movies:**
  - Frame stamps are exact, so frames past about 100 s load. Outputs differ
    on rerun: each film's frames list.
  - Auto-follow keeps the view's width at the film's end; zoom-out works
    from any width.
  - Empty registry cells stay null on all-text rows.
  - Values injected into the page script are escaped. Outputs differ on
    rerun: `index.html`.
  - Word and chunk trajectories rebase on every model's rows (chunks on the
    film's first chunk), a trajectory reads only the named model's rows, and
    a model with no rows warns. Outputs differ on rerun where a model drops
    tokens, lacks a first chunk or shares feature names.
  - Non-finite values and times are left out of the payload with a counted
    warning, and trajectory projections skip non-finite points. Outputs
    differ on rerun only where the build used to fail.
  - The film duration covers every timed part of the payload. Outputs
    differ on rerun: duration where the last event was a chunk, turn,
    caption or point.
  - Lanes stay in their box, sparse lines draw between points, and a
    constant series shows its value. Film switching keeps the latest pick,
    clears stale media, encodes URLs, redraws on resize and survives drags
    before the first load.
- **CLI, battery, registry and transcripts:**
  - `space fit` reads members from `--features` tables only, and window
    summaries count only kept columns. Outputs differ on rerun: fits whose
    target tables held a member's model, and window summaries with a
    dropped labelled column.
  - `space release project` and chunked `space project` read each grain as
    a slice of the set: an empty slice adds nothing, an all-NaN gated member
    stays NaN, a string-valued member is refused by name, and missing
    members list only member tables. `--registry` ids are read as text.
    Outputs differ on rerun: registries with numeric-looking or `NA` ids.
  - `space project` records `--space` as an absolute path (outputs differ
    on rerun in metadata only), refuses `--chunk-size < 1`, and drops the
    no-op `--groups-from-label` (now exit 2). `space view apply --views`
    refuses `--k`, `--source`, `--flag` and `--note` like the other inline
    flags.
  - Transcript QC strips both texts before the decoder join. Outputs differ
    on rerun: confidences and style flags for text with leading whitespace.
  - `battery --check` flags malformed sidecar entries (`malformed_entry`),
    compares prefixes as a set, and refuses a checkpoint with a trailing
    newline.
  - Pass manifests refuse a TOML date-time as a date; registry usage files
    refuse malformed shapes, checked before empty values default.
- **Fit-corpus scripts:**
  - `extract.py verify` checks nested sidecars; `run` counts a cell only
    when it rewrites its sidecar, batched or single; batch manifests are
    named by a hash of their rows and written atomically.
  - `extract.py` builds transcript inputs from ASR only for Whisper corpora
    (outputs differ on rerun: curated-text corpora missing a transcript are
    skipped), and writes caption shards and the AVA id table atomically.
  - `carry --unkeyed link` resumes part-linked dirs, races safely and warns
    on a name clash; `--unit-index` and `--unit-slice` read one way in
    every verb.
  - `fetch.py` resumes short reads, refuses truncated bodies, keeps
    manifests whole and carries earlier Clotho entries with their recorded
    digests. Outputs differ on rerun: a manifest can now fail verification.
  - `stage.py` writes its tables atomically, handles empty inputs, restages
    held-out roots and shared segment names, copies caption tables before
    its layout record, lists clips with no frames, and refuses unit ids with
    a trailing newline. GigaSpeech punctuation attaches across any
    whitespace. Outputs differ on rerun: restaged segments and GigaSpeech
    text.
  - `ext_id` takes numpy integers and refuses booleans and newlines;
    `adapt_nsd_captions.py` names unknown registry ids and writes
    atomically; `setup_env.sh` has a POSIX deactivate hook and
    spelling-proof prefix checks.

## 0.81.0 — 2026-11-28

Minor: the membership pass (psytwill-space 0.3.0 rules 6.1–6.10). Space schema
1.24 → 1.25.

### Added
- **Outside targets under variance kept** (rule 6.4). These are lifted from
  0.78.0's refusal. A target never decides k. At the fit's k it is scored by
  `target_variance_kept_cells`: an unpenalised least-squares map (with
  intercept) from the block's scores to the target's whitened coordinates,
  fit per train fold where the target is present. It is scored on every
  held-out row where the target is present, at the target's own scale,
  pooled and per corpus, with rule 5.2's cell statuses. A row the block
  can't place at k recovers nothing: it is predicted by the target's mean
  over every training row it is present on, and `placed_share` records how
  many rows were placed. The map is fitted only with ≥ 10 placed training
  rows per parameter (`--target-rows-per-param`, the prereg's [pass]
  `rows_per_param`). A thinner fold is `too_few_rows`, and a target with no
  scoreable cell has `covered: null`. `per_target[t]` carries the variance-kept summary, `covered`
  (worst scored cell ≥ the floor), `k` and `estimator`. Curve rows are
  `role: target`.
- **`space fit --drop-members`** (with `--like`) drops members without
  scoring them; it builds the nameable guard's block.
- **`space fit --cap-k-at-rank`** lowers a fixed k above the block's rank to
  that rank instead of refusing, recorded as `fixed_k_capped`.
  `fit_block(cap_fixed_k=True)` does the same.
- **`psytwill.membership`** and **`space membership plan | decide`**:
  - `plan --prereg P.toml` reads the prereg strictly, with candidates
    declaring rule 6.10's fields. It freezes the prereg and the base fit by
    sha256 and writes `plan.json` and `fits.txt`: one `--like base
    --leave-out m` fit per incumbent; one guard fit per nameable incumbent,
    whose block is the nameable rest (nameable from the base fit's Contract B
    labels, or declared); and one coverage fit per candidate. All run at the
    base block's k, with `--target-rows block --cap-k-at-rank`.
  - `decide --plan` applies rule 6.2's order: V0 validity (Holm over
    columns), redundancy (covered ≥ .80), the nameable guard, external
    rescue (a per-subject Holm, share ≥ 2/3, median ΔR² ≥ .002), the AND-rule
    entry (not covered, plus a gap gain with Holm over targets) and the
    attached tier.
  - The prune set is checked jointly, greedily and highest coverage first,
    with one `joint__…` fit per step listed in `fits_joint.txt`. This
    follows 0.2.x's "joint, then greedy prune sets".
  - An incumbent whose coverage is unscoreable is kept; a candidate in that
    state is declined (`coverage_unscoreable`), because the AND rule needs
    "not covered" shown.
  - Pruned nameable members keep an axis-glossary label.
  - Nothing is decided while an evidence file or a fit is missing; every
    missing one is named. A prereg or base changed after `plan` is refused.
  - `membership.json` records the dispositions, each with its evidence
    (manifest and file shas).

## 0.80.0 — 2026-11-28

Minor: read-time metric views (psytwill-space 0.3.0 rules 3e.2, 4.2–4.4,
9.4–9.5). Bench schema 0.1 → 0.2. Space schema unchanged: views live beside the
fit, never in it.

### Added
- **`psytwill.views`**:
  - `metric_view(S, fit, alpha, g, k)` gives Y = S·V_k·diag(g_m·λ^((1−α)/2))
    over the members with g > 0. A member with g = 0 contributes no columns.
    Its slice is never rebuilt from the block.
  - `metric_matrix` gives M = A·Aᵀ (k × k), the pair-distance form.
  - `metric_factor` gives L (k × r) with L·Lᵀ = M, from the SVD of A with
    deterministic signs. S·L has Y's Gram matrix, so cosine, Euclidean, RSA
    and kernel reads see the same geometry in at most k columns. At α 1 with
    g 1, Y·Yᵀ = S·Sᵀ: the stored scores are that view.
  - `ViewSpec` is a named rule for (α, g, k′), with `g_rule` `as_stored` |
    `presence` | `weights` and `source` as_stored | presence | learned |
    declared, plus `flag` and `note`. A non-as-stored view must state its α.
  - `resolve_view` fixes g once per read. Members absent from any row of the
    read get 0, and a weights view keeps its weights elsewhere. A k′ below
    the scores' k is refused when any member is absent from a row, since
    those rows were placed by least squares at the scores' k and truncating
    them is not a re-projection (rule 5.5).
  - Only a `pr` block with stored member eigenvalues can be read this way.
- **Views files** (`<fit stem>.views.json`, schema 1.0) hold one block's named
  views. They are tied to the fit manifest's sha256 and carry a `revision`
  bumped on every change. A replaced record is kept under `replaced`, so the
  content behind a pinned sha can always be told apart from the current one.
- **`space view add`** adds `--as-stored`, `--presence --alpha A`, or
  `--weights JSON --alpha A [--source learned]` views, with optional `--k`,
  `--flag` and `--note`. `--replace` supersedes a view.
- **`space view apply --scores <space project output>`** writes the view as a
  long-form table that bench reads (model `<block>_<view>` by default). Its
  `.meta.json` carries `metric_view`: α, effective g, declared weights, k′,
  members absent, fit sha, views-file sha and revision, and the form written.
  It refuses a fit that changed since projection, whitened-view scores under
  a metric view, and projections without presence counts.

### Changed
- **`space project`** writes `space_sha256`, `member_absent_rows` (per
  member, the written rows it was absent from) and an as-stored
  `metric_view` record into its `.meta.json`. `BlockFit.project(...,
  return_present=True)` also returns each member's presence per row.
- **Bench sidecars** (schema 0.2) carry `view`, mapping each input to the
  `metric_view` its `.meta.json` declares. A raw extractor table declares
  none. `bench select` passes its member runs' views on.
- **`bench compare`** refuses two runs whose recorded views differ (α, g, k′,
  fit or block view) unless `--views-differ` is given. A run with no view,
  such as a reference arm, is compared and recorded. The summary carries both
  sides' views.

## 0.79.0 — 2026-11-28

Minor: the placement contract by gate class (psytwill-space 0.3.0 rule 5.4).
Space schema 1.23 → 1.24; battery 0.4 → 0.5 (gates only; no model, pin or
inventory changes).

### Added
- **Presence gates in the battery** (`battery.GATES`, `BatteryModel.gates`,
  `SPLIT_MEMBER_GATES`, `model_gates`). A gate is one detector and threshold
  behind a producer's `undefined` nulls (`not_silent`, `chroma`, `sone`,
  `voiced`, `speech`, `egemaps_voiced`, `words`, `turn`, `motion_energy`,
  `two_faces`, `two_words`). `implies` names gates that are on wherever a gate
  is, and a cycle is refused. The implications were checked against the A
  block's emitted presence patterns: `speech` implies `sone`, not `voiced`, and
  egemaps' openSMILE voicing test is its own gate. Rule 5.4 declares gate classes from the members' gates,
  never from a dataset.
- **`psytwill.placement`**:
  - `gate_classes(members)` gives the gate sets closed under `implies`. A
    class's present members are those whose gates are all on.
  - `k_prime(bm, present, k)` gives the present members' rank sum,
    `k_prime_exists` and `k_prime_stable`. The latter is the largest k ≤ the
    block's k at which cond(V[present, :k]) ≤ `STABLE_COND_MAX` (2.3).
    cond is non-decreasing in k while the solve exists, so k′ is found by
    bisection.
  - `placement_contract(bm, k)` is the data-free contract.
  - `row_census` and `class_keeps` are the fit-time parts.
- **`space fit` writes `placement`** in every manifest:
  - the gates and member gates;
  - each class's present / absent members, rank sum, both k′ and the conds;
  - `census`, the fit rows per class, pooled and per corpus, plus every
    undeclared presence pattern (a `missing` null, an item mask, or a row
    breaking a declared implication) with its own k′;
  - under variance kept, `keeps`: what each present member keeps at its
    class's k′. This is rule 5.1's estimator on each fold's held-out rows of
    the class, with the class's absent members masked and the row re-placed
    at k′.
  - `fit_block(member_gates=, placement_cond_max=)` override the battery's
    gates and c.
- **`psytwill space placement --space M [M ...] [-o CSV]`**: the data-free
  contract of any saved fit, including fits written before 1.24.

## 0.78.0 — 2026-11-28

Minor: the variance-kept criterion (psytwill-space 0.3.0 rules 5.1–5.3, 5.7)
chooses k by default. Space schema 1.22 → 1.23.

### Changed
- **`fit_block(criterion="variance_kept")` is the default** (`space fit
  --criterion`). k is the smallest schedule k at which every non-deferred member
  keeps ≥ `VAR_KEPT_FLOOR` (.80) of its variance in the block's reconstruction
  S_k V_k on each fold's held-out rows (at the member's own scale, α 0). It is
  scored in the worst fold, pooled and, whenever the rows name two or more
  corpora, per corpus (`space fit` reads the corpora from the row ids).
  - A corpus cell whose within-corpus variance is under `LOW_VARIANCE_RATIO`
    (.10) of the pooled one is reported but does not decide k.
  - A cell under `MIN_CELL_ROWS` (10) rows is not scored.
  - A member with no scored cell blocks k.
  - The criterion is not weighted, and its default schedule adds
    288 / 320 / 384 / 448 (`VARIANCE_KEPT_K_SCHEDULE`).
- **`criterion="ridge"` (`--criterion ridge`)** is the 0.1–0.2.x ridge R² +
  neighbour-overlap criterion, unchanged. `space fit --like` keeps the source's
  criterion (a manifest before 1.23 is a ridge fit). Naming the other criterion
  walks k afresh under it. `--per-corpus` and outside targets
  (`--targets`, `--leave-out`) are the ridge criterion's: under variance kept
  they are refused before the tables load. A target's coverage is the
  membership pass's (rule 6.4).

### Added
- **Auto-attach (rule 5.3).** The member that binds k is named, with k with and
  without it (`binding`).
  - A binder of whitened rank ≤ `AUTO_ATTACH_MAX_RANK` (2) leaves the block, the
    fold maps are refitted without it (the fit's rows and the other members'
    whiteners stay exactly as they were), and the walk reruns, repeatedly.
  - The block is the earliest walk that reaches the walks' lowest k. Its moves
    are `auto_attached` (with `k_with`, `k_without`, `k_cost`); later moves that
    bought no k are `auto_attach_not_kept`.
  - A binder of higher rank stays in the block.
- **`fit_block(attach=...)`**: declared members kept out of the block from the
  start, so `--like` at a fixed k (and `space subspaces`) rebuild a moved block
  exactly.
- `fit_block_map(whiteners=...)` reuses members' whiteners.
- `space fit --var-kept-floor`, for a diagnostic arm.
- **Manifest 1.23:** `criterion.name` and the rule's parameters;
  `members_declared`, `attached_given`, `auto_attached`,
  `auto_attach_not_kept`, `binding`, `k_walks`. Per member: `var_kept_worst` (+
  its cell), `var_kept_per_fold`, `low_variance_cells`, `per_corpus`.
- **Curve rows** carry `criterion`, `walk`, `status`, `var_ratio`, `var_kept`.

## 0.77.0 — 2026-11-28

Minor: the stage-0 row cache (psytwill-space 0.3.0 rule 10.2). Space schema
1.21 → 1.22.

### Added
- **`space fit --row-cache DIR`** (`psytwill.rowcache.RowCache`): each
  (features table, model) pivot that `store.load_spaces` builds is stored once
  under DIR and reloaded on later fits. An entry is keyed on the table's content
  sha256, the model, `--key`, `--window`, `rowcache.ROW_CACHE_VERSION`, and the
  numpy / pandas / pyarrow versions. Each table's model list is cached the same
  way. Exclusions (`--exclude-ids`, `--exclude-rows`), member splits, stacking
  across tables, `--select` and alignment run fresh after a reload. A changed
  exclusion list, a leave-one-member-out or candidate fit, or a
  leave-one-corpus-out fit therefore still hits. A miss means a table, a member,
  the key, the window or the environment changed.
- Entries are float64 `.npz` files that keep the loader's memory layout. They are
  written to a temporary name and renamed into place, so a SLURM array starting
  on a cold cache never reads a partial entry. An unreadable entry is rebuilt
  with a `RuntimeWarning`.
- **Manifest `row_cache`**: the dir, version, environment key, every input
  table's content sha256, and the hit / miss / rebuilt counts. None without
  `--row-cache`. `--like` does not copy it.
- `space subspaces --row-cache DIR` reads its refit through the cache.
- A test pins the loader's source to `ROW_CACHE_VERSION`. Editing
  `load_spaces` or its helpers without bumping the version fails the suite.

### Unchanged
- A fit through the cache, cold or warm, is the uncached fit bit for bit: every
  weight array, the curve, and the manifest apart from `row_cache`.
- Chunked `space project` (`include_ids`) never reads through the cache.

## 0.76.0 — 2026-11-28

Minor: tempered corpus weights, a gesvd fallback for whitener SVDs, and the
fold defaults declared in the manifest (psytwill-space 0.3.0 rules 2.6 and
10.4). Space schema 1.20 → 1.21.

### Added
- **`--corpus-weights tempered`** (`space.corpus_row_weights(..., "tempered")`):
  corpus c's total weight is n_c ** 0.3 / Σ n ** 0.3, so a row weighs
  n_c ** −0.7. `--corpus-weight-exponent p` sets another exponent strictly
  between 0 (`equal`) and 1 (`natural`). `--corpus-weights natural` (every row
  once) names the unweighted fit, so a natural or equal diagnostic arm can be
  fitted `--like` a tempered one. With `--like`, the source's scheme and
  exponent are kept unless one is given.
- **Manifest `corpus_weights`** gains `exponent` (0 for `equal`) and
  `corpus_shares` (each corpus's share of the total row weight).
- **Manifest `fold_defaults`** declares the inherited fold defaults (5 folds;
  grouped where the rows carry groups, `--groups-from-label`) and whether the
  fit kept them. The registry declares no fold groups per corpus; grouping
  stays the caller's flag, now recorded against the default.
- **`psytwill.linalg.thin_svd`**: the economy SVD, retried with LAPACK `gesvd`
  (with a `RuntimeWarning`) when `gesdd` does not converge, as it can on
  exactly rank-deficient input. Used by `decompose._fit_whitener`, the CCA
  cross-covariance, and `space`'s member whiteners and block PCA.

### Unchanged
- `equal` weights are bit-identical to 0.75.0 (1 / n_c).

## 0.75.0 — 2026-11-27

Minor: carry a re-staged corpus's packed tables onto its recordings
(rule C, tables only).

### Added
- **`psytwill.carry`** slices one packed unit's tables onto one of its
  recordings, re-timed by the recording map's `shift_sec`. Tables are read
  and written as strings, so values come back byte for byte.
  - Carried: the diarize and transcribe producer tables and the word2psy
    transcript families. Every other aud2psy member is re-extracted per
    recording, whatever its window label: a frame member's grid value
    depends on its recording's offset in the packed file (native frame
    phase), and some members read the whole file (a recurrent VAD, a dB
    floor set by the file's maximum, whole-file pitch decoding).
  - Diarize turns are clipped to the recording and renumbered. Whisper
    chunks go by onset and take their words. Transcript families' chunk,
    word and sentence indices restart at 0.
  - The carried sidecar's paths and per-unit counts (rows, words, chunks,
    diarization) are rewritten for the new unit. It gains `carried_from`
    (old unit and stimulus id, root, shift, old sidecar sha256). Counts it
    cannot recompute are listed under `packed_summaries` and keep the
    packed values.
- **`extract.py carry --corpus C`**, run after `stage.py C --restage-from`:
  - reads `restaged_from` and `recording_map.csv` from the re-staged root;
  - copies a one-recording unit's families as they are;
  - checks each carried transcript family against the re-staged
    transcript row by row, and each sidecar against the battery;
  - writes the sidecar last, as the done-marker;
  - `--dry-run` slices and checks everything and writes nothing.
  - It reports what was not carried, and why. `--unkeyed link` hard-links
    the old root's clip-keyed entries (captions, frame units, video sets).

## 0.74.0 — 2026-11-27

Minor: one extraction file per recording (rule C). Packing retires.

### Changed
- **`stage.py` stages one unit per recording**, layout `per-recording` in
  `inputs/layout.json`, wavs under `<scratch>/<corpus>/recordings/`. A
  recording is the staging group: a clip, a chapter, an episode, a track, a
  movement, a word.
  - Unit ids are `<prefix><group>` (e.g. `spk103-1240`). Clip corpora (clotho,
    avcaps) use the clip's own id, so a unit's `stimulus_id` is the clip's,
    and the caption tables join on it.
  - Packing several recordings into a unit is no longer staged, and
    `--target-minutes` is gone. `pack_groups` stays in the library, and
    packed roots on disk still read as before.
  - `--per-item` still stages into a 0.2.x per-item root (the older name for
    the same layout).
- **`extract.py`** treats `per-recording` as it treats `per-item`: batched
  aud2psy calls, and the centre rule's one-group-per-unit check.

### Added
- **`staging.split_recordings`** re-stages one packed unit as per-recording
  units. Each is checked to be laid out exactly as `item_units` would lay it
  out, so old time `t` is new time `t − shift`. A one-group unit stays as it
  is, unless `keep_single=False`. `staging.ONE_RECORDING_LAYOUTS` names the
  layouts.
- **`stage.py <corpus> --restage-from OLD_DURABLE`** re-stages a packed root
  into fresh roots:
  - split units are cut sample-exactly from the packed wav, with their
    segment and transcript rows shifted and re-keyed;
  - units holding one recording are kept (clip corpora excepted);
  - captions are copied;
  - held-out markers must agree;
  - `inputs/recording_map.csv` (new ↔ old unit and stimulus id, group,
    `shift_sec`, `unchanged`) is written. It is the join that lets unwindowed
    features carry from the packed extraction.

## 0.73.0 — 2026-11-27

Minor: the pass manifest, and framing parity on each file's box.

### Added
- **`psytwill.passmanifest`:** one declared extraction pass per release. A
  TOML lists every cell (corpus × source × models), each with:
  - its stage (`pass` / `screen` / `top-up`);
  - the log entry that decided it;
  - its producer version pin;
  - optionally, a sha-pinned unit subset (required for screens).

  A cell added after `frozen` must carry a dated `deviation`.
  `PassManifest.record()` is what a release will record.
- **`extract.py --pass-manifest`** (or `$PSYTWILL_PASS_MANIFEST`):
  - `run` refuses cells outside the pass, units outside a cell's pinned
    subset, and a producer whose installed version is off its pin. Each
    refused cell is listed, and the exit code is non-zero.
  - `plan` reports every pass cell against the driver (`ok` / `NO DRIVER
    SOURCE` / unknown models), and the driver cells the pass does not cover.
  - Without a manifest, `run` says so and runs as before.

### Changed
- **`extract.py is_done` compares each video file's box, not the framing
  table's sha** (fit ↔ projection framing parity, per file). A video cell is
  done when its sidecar's stage-0 version and frame source match, and each
  file's crop, pixel aspect and stored size match that file's row in the
  current framing table. A new table version that keeps a file's box no
  longer re-extracts it. A file absent from the table is not done. Done
  counts are unchanged on the existing framed corpora.

## 0.72.0 — 2026-11-27

Minor: the corpus registry becomes typed bookkeeping, and a release records it
(release schema 1.6). It is warn-only: no fit, relation, bench read or
membership pass refuses on it.

### Added
- **Typed `fitcorpus.CorpusSpec` fields:**
  - `licence` and `media` (`local` / `fetch` / `fetch-gated` / `manual`);
  - `roles`, each a `Role(kind, product, split)` with kinds `fit` / `gate` /
    `register` / `dev` / `bar` / `report` / `screen` / `brain`, and a
    `member-training` role naming the probe or detector the corpus trained or
    calibrated;
  - per-member `training_overlap` (`none` / `present` (split) / `undisclosed` /
    `unchecked`, with a `*` default);
  - `dropped`, a reason: the key stays registered so minted ids still parse.

  Checked at import.
- **Registered:** `coco` (draws outside NSD), `tvc`, `vidor`, `song-describer`,
  `paraspeechcaps`, `peterson`, `meadows`, `giordano`, `envisounds`,
  `semeval-2022`, `semeval-2026` and `veatic`. `peoples-speech` and `jamendo`
  are marked dropped.
- **`psytwill.registry`:**
  - the consumer's **usage file**, `<data root>/registry/usage.toml`. It holds
    the corpus's overlap with the consumer's own stimuli, by grain (`recording`
    / `stimulus` / `item` / `concept` / `none`), and per-split `read_by`
    history. These are data, not code. A release with a data root needs the
    file and names its path when it is missing;
  - the uses a release's manifests show (block corpus rows, relation
    registers);
  - the conflict matrix as warnings: `undeclared-use`, `declared-not-used`,
    `unregistered`, `dropped-used`, `unrecorded`, `dev-and-bar`, `same-rows`,
    `bar-read`, `member-training`, `consumer-overlap`, `no-gate` / `gates`,
    `training-overlap`. Analytic members (no checkpoint) are skipped for
    training overlap.
- **Release schema 1.6, `registry`:** the table, the usage file's path and
  sha256, the uses, the analytic members and the warnings. `space release write`
  takes `--registry-usage`. `write` and `verify` both print every warning, and
  verify recomputes them from what the release recorded.

### Changed
- AVCaps's registry text now matches its use: V↔A fit (train), and A↔L / V↔L
  coupling registers over every clip.

## 0.71.0 — 2026-11-27

Minor: AVA becomes a fit corpus.

### Added
- **`fitcorpus.CORPORA["ava"]`** (tier b): AVA films, minutes 15:00–30:00, one
  segment per film. Native id = 10 hex of sha1(YouTube id), because YouTube ids
  are case-sensitive and may start with `-`.
- **`extract.py` sources `ava/frames`** (every V model, `motion` included, no
  `caption_vlm`) and **`ava/audio`** (the full A battery). Video and audio are
  separate files under `<durable>/ava/inputs/{video,audio}/`, paired by YouTube id.
- **`extract.py inputs` writes `ava/inputs/ids.csv`**: native ↔ YouTube id and
  each film's declared clock. The video keeps its original timestamps (first
  frame at the keyframe before 895 s) and the audio starts at 900 s, so a frame
  at video time t sits at t + `video_start_s` − `audio_start_s` on the audio's
  clock. Consumers pairing V and A rows must apply it.

## 0.70.1 — 2026-11-23

Patch: two per-row Python loops vectorised. Results are unchanged, and each is
checked against the loop it replaced in the test suite.

### Changed
- **`windows.item_masks`** counts group changes with a prefix sum: a run of
  segments holds two groups exactly when it contains an adjacent change. It no
  longer builds a set per row.
- **`compare._overlap_from_knn`** (neighbour overlap, its permutation null, and
  readout's k-NN controls) counts shared neighbours as an equality count over
  each row's k × k pairs, in row chunks. It falls back to per-row sets when a
  supplied list repeats an index within a row (`knn_indices` never does).
  `neighbor_overlap_null` checks that once, not once per permutation.

## 0.70.0 — 2026-11-19

Minor bump: a group-bootstrap interval for readout set reads.

### Added
- **`readout(..., n_boot=, boot_level=)`** gives each set read (`strict`,
  `nameable`) a percentile interval for its held-out R² (`SetRead.r2_ci`):
  whole groups (e.g. films) resampled with replacement over the read's
  out-of-fold predictions, no refit. Needs `groups`. Control draws and
  per-member reads carry none. Readout schema 1.2.
- **`compare.group_bootstrap_r2(y, pred, groups, ...)`**: that interval for any
  out-of-fold predictions, recomputing variance-weighted R² from per-group sums.

### Changed
- `ridge_predictivity` now delegates to a private `_ridge_fit` that also keeps
  the out-of-fold predictions. Its result is unchanged.

## 0.69.0 — 2026-11-18

Minor bump: coupling-only registers on a frozen relation.

### Added
- **`psytwill space relate registers`** (`relate.add_registers`) adds a
  relation's coupling on rows it was not fitted on, such as another corpus, as
  registers beside the fit's own.
  - Inputs: a relation manifest and two paired score tables, checked against
    the relation's block manifests and views exactly as `relate check` and
    `relate project` check them.
  - The rows are projected through the **frozen** map. Their joint moments go
    into a **new** manifest + weights version (`--stem`, required), and k, the
    map and every fit statistic are copied unchanged.
  - Register names: `--register NAME` (every row) or `--registers-from-label`
    (the corpus parse `relate fit` uses).
  - `RelationFit.conditional` reads an added register exactly as it reads a fit
    register.
- Why: `relate fit --registers-from-label` keeps moments only for registers
  among the fit rows. A single-corpus relation therefore carried one register,
  and the off-register coupling a prior needs had no place in the manifest.
- Refused:
  - writing over the source manifest or over any existing version;
  - a register name the relation already has (a fit register is never
    overwritten);
  - labels that do not match the paired rows.

### Changed
- **`relate_schema_version` 1.4.**
  - Every `per_register` entry carries `fit`: true for a fit register, false for
    an added one.
  - Added entries also record `key`, `n_dropped_nan` and `tables` (both score
    tables, sha256-pinned).
  - The manifest's `derived_from` lists the manifests it was derived from,
    oldest first.
  - An entry without `fit` (schema ≤ 1.3) is a fit register.

## 0.68.0 — 2026-11-15

Minor bump: an event-boundary task.

### Added
- **`psytwill bench boundary`** (`bench/boundary.py`): does a film grid move more
  at annotated event boundaries than at cut-matched non-boundary bins?
  - Inputs: a grid model (comma-separated models are joined side by side in raw
    units on their common bins), `--boundaries` (`stimulus_id, level, onset,
    annotator`), `--cuts` (`stimulus_id, time`), and `--durations`
    (`stimulus_id, duration`, each film's scored span).
  - Statistics per bin: `change` (cosine distance between consecutive rows, with
    rows centred on the mean over all films) and, given `--sfa-kernel` (`W`,
    `lam`), `pe_sfa` (AR(1) prediction error of the slow features, `rho = 1 -
    lam / 2`, per-film centring).
  - A boundary's window is ±`--tol` s. Controls lie further than `--exclude` s
    from every boundary at every level and are matched on distance to the
    nearest cut (calipers .25 / .5 s, at least 3 controls, otherwise the
    boundary is dropped). Deltas are in raw and film-SD units.
  - Film effect: the mean over annotators of film means, with an
    annotator-stratified sign-flip p (one-sided) and an annotator-stratified film
    bootstrap CI, also for boundaries within and beyond `--tol` of a cut.
- **`bench compare`** for boundary runs: paired `a - b` and `a / b` per
  statistic, in film-SD units, on the boundaries both runs kept, with films
  resampled within annotator on shared draws.

## 0.67.0 — 2026-11-15

Minor bump: both retrieval sides can be pooled grids; subsets and retention in
the retrieval comparison. Existing outputs and their numbers are unchanged
(`compare` draws the same resamples as before for `a - b`).

### Added
- **`bench retrieval --query-segments / --query-window`**: the query side can be a
  time grid mean-pooled into segments, as `--target-segments` already did for the
  target. A film's sound and its picture over the same segments is then one
  within-stimulus retrieval.
- **`--subset NAME=FILE`** (repeatable) on `bench retrieval` and on `bench compare`
  for retrieval runs: the statistics again over the items whose stimulus or item
  label is listed. Maps and candidate sets stay those of the full run; only the
  averaging and the resampling are restricted to the subset's own units.
- **Retention in `bench compare` (retrieval):** `(a - 0.5) / (b - 0.5)` on
  `pct_beaten`, computed within each paired draw, with `retention_defined: false`
  when b's interval reaches chance. Both arms' own intervals from the same draws are
  reported too.
- `bench.core.paired_bootstrap`, `parse_subsets` and `in_subset`, and
  `bench.retrieval.summarize` (the summary of any items table or subset of one).

## 0.66.0 — 2026-11-15

Minor bump: two bench tasks for human judgements on items.

### Added
- **`psytwill bench rdm`** (`bench/rdm.py`): a model's item distances
  (`1 - cosine` of item prototypes) against human dissimilarity judgements, from a
  pairs table `participant, image_a, image_b, dissimilarity`. The score is the mean
  over participants of Spearman(model, participant), with both noise-ceiling bounds
  (lower: leave one participant out; upper: against the mean of all) and the score
  as a share of each. The CI resamples **items**: each draw rebuilds every RDM from
  the drawn items and drops pairs of an item with its own duplicate, because pairs
  share items and a pair bootstrap is too narrow. Participants are fixed and
  reported one by one. Draws depend only on the seed and the item set, so runs
  share them. Refuses self-pairs, a pair judged twice by one participant (in
  either order) and judged items with no embedding.
- **`psytwill bench rating`** (`bench/rating.py`): a mapped ridge from a model's
  coordinates to each item's mean rating (ratings table `participant,
  stimulus_id, <dimension>...`), item folds, scored by Pearson r of the
  out-of-fold predictions over items, with an item-bootstrap CI. Each dimension
  carries a split-half reliability between participants (random halves,
  Spearman-Brown, mean over splits) and `r_ceiling = sqrt(reliability)`.
- **`bench compare`** for both: the paired `a - b` and the ratio `a / b` on the same
  item draws. The ratio is retention against a reference with chance 0; it is
  flagged `ratio_defined: false` when the reference's own interval reaches 0.

## 0.65.0 — 2026-11-15

Minor bump: the fit-corpus driver leaves attached models out by default.

### Changed
- **`extract.py run` / `plan` / `aggregate` skip attached models** (battery
  `attached=True`: `context_affect`, `experiential`,
  `lexical_norms_experiential`). They ship beside the space and are in no
  block, so the fit corpora never need them. `--with-attached` brings them
  back, and `--model <attached>` still runs that one model. Screen drivers that
  call `build_sources` directly are unaffected.

## 0.64.0 — 2026-11-15

Minor bump: the centre rule for per-item corpora, and block declarations.
Space schema 1.20. Nothing already fitted or extracted changes.

### Added
- **`psytwill.windows.outside_items`** (the centre rule): a row is outside when
  its centre (bin start + hop / 2) lies in no segment's `[onset, offset)` of its
  unit. It drops the rows that belong to no item: a per-item clip's grid padding
  (a 0.53 s word fills a 1.0 s clip) and the silence between packed items.
  Units with no segments table keep every row.
- **`extract.py centre-rule --corpus C | --table PATH --out <list>`**: one row
  exclusion list (`stimulus_id,time` on the binned grid, `reason =
  centre_outside_item`) over the named corpora's frames tables, per-item or
  packed, for `space fit` / `space project --exclude-rows`. `--table` reads a
  table in another root. It refuses no named corpus, a corpus named twice, a
  per-item unit holding more than one item, a table without recorded segments,
  and overwriting a written list with different rows. The sidecar pins each
  frames table by sha256 with its layout and its unit, row and excluded counts.
- **`space fit --declare TEXT`** (repeatable): statements about the block's
  inputs or domain, recorded verbatim as `declarations` in the manifest (space
  schema 1.20). They are not copied by `--like`.

## 0.63.0 — 2026-11-14

Minor bump: per-item staging and batched extraction for the packed short-item
A corpora (E5's "re-extract per item"). Nothing
already staged or extracted changes.

### Added
- **`psytwill.staging.item_units`**: one unit per group (a word in one voice,
  a track, a movement), id `<prefix><group>`, no trailing gap (the unit ends on
  the first grid point at or after its last file). A windowed A member computed
  on such a unit reads only its own item, so E5's item masks find nothing to
  mask. `layout_unit` gains `trailing_gap` (default: `gap`, as before).
- **`stage.py --per-item`** for twp-unpresented, fma and musopen only. Wavs go
  to `<scratch>/<corpus>/items/` (never beside packed `units/`); each unit keeps
  a one-row segments table with the corpus's columns; `inputs/layout.json`
  records the layout. A durable root holds one layout per corpus: staging the
  other layout over it is refused.
- **`extract.py run`, per-item corpora:** aud2psy cells run batched, one
  `aud2psy --inputs-from` call per model per `--batch-items` units (default
  500), each model loaded once and each unit writing its own family and
  sidecar. Producers (diarize, transcribe) run first; a consumer's manifest
  row names its unit's stored `diarize_speakers.csv` /
  `transcribe_transcript_words.csv`, so the diarize speech gate, conversation
  and speech_rate read each item's own tables (needs aud2psy >= 0.24.0). A
  unit whose producer table is missing is skipped and reported.
  `--unit-slice START:END` (plan and run) takes a slice of each source's
  units, for array tasks over items.


## 0.62.0 — 2026-11-13

Minor bump: shared and unique subspaces of a fitted block, and their
split-half reproducibility gate (`psytwill.shared_unique`, `space
subspaces`). Numbered after 0.61.0 (`feat/attached`).

### Added
- **`psytwill.shared_unique`**: under `pr` member scaling the block PCA is
  multi-set CCA, so a direction's eigenvalue is 1 + how much the members share
  it. The module reads a block as subspaces:
  - `S`, the leading block directions with eigenvalue >= 1 + c;
  - `U:<m>`, member m's directions that keep >= `unique` of their variance
    after regressing m on every other member;
  - `U`, their union.
  Every object is a linear read of the block's concatenated member
  coordinates with an orthonormalising basis from the fit rows, so its scores
  are uncorrelated and unit-variance there. `S` is placed by the block's own
  least-squares route, so a row with an absent member still gets `S`. A member
  absent from >= `max_absent` of the rows gets no unique subspace.
  `reproducibility` compares each object's two half-fit estimates by mean
  squared canonical correlation on common rows, against the mean of random
  span pairs of the same dimension. `draw_subspaces` makes the random spans
  a reader compares them with: paired d-dimensional draws inside `S` and `U`
  (d = min of their dims), random d-dimensional reference spans of the
  block's coordinates, and per-member draws inside `S` at each unique
  subspace's dimension. Every draw is orthonormal on the fit rows.
  `save_subspaces` / `load_subspaces` /
  `project_subspaces` write, read and place rows (subspaces schema 1.0).
- **`psytwill space subspaces --like <frozen manifest> -o DIR`**: re-reads the
  frozen fit's inputs and rows as `space fit --like` does, and refuses them if
  the row count or any member's columns changed. It estimates the objects on
  the frozen map, refits the block on each half of the units (sha256 parity
  of `<seed>:<stimulus id>`), and gates every object (defaults: c 0.5, unique
  0.5, msc >= .5 and >= random + .25 over 20 pairs), and saves 20 draws of
  each kind with the objects (`--draws`, `--draw-seed`). It writes
  `<stem>.{json,npz}` and `<stem>_gate.csv`. The json records the S/U overlap
  and how far the refit's top-k span is from the frozen one's.
- **`space project --subspaces <json> [--objects a,b]`**: writes every
  subspace object's (and draw's) orthonormal coordinates on a corpus's rows,
  as `<object>__<jjj>` columns. Rows are loaded, aligned, masked and chunked
  as for block scores; an object that cannot place a row leaves NaN there. It
  refuses subspaces estimated on another fit (manifest sha256) and `--k` /
  `--view`. The `.meta.json` lists each object's kind, dim, columns and gate
  verdict.
- **`fit_block(keep_rows=True)`** keeps the members' prepared rows and the
  final map's row weights on the returned fit (`BlockFit.rows`,
  `row_weights`; never saved). **`BlockFit.aligned`** is the alignment and
  masking `BlockFit.project` uses, now callable on its own.

### Changed
- `cli._space_fit_setup` holds everything `space fit` reads before it fits;
  `space fit` behaves as before.


## 0.61.0 — 2026-11-13

Minor bump: releases carry **attached members** (release schema 1.5).
(Numbered after the open 0.59.0 / 0.60.0 branches.)

### Added
- **`space release write --attached SPEC.json`**: opt-in producer features shipped
  beside the space and in no block, relation or refit. The spec is
  `{"root": <stimulus feature store>, "attached": [{model, basis, gap, evidence,
  columns?, name?, package?, root?, note?}, ...]}`.
  - `basis` is `bar` (met the pre-registered attached bar) or `decided` (attached by a
    decision without the bar), kept apart so a reader can tell the two.
  - `gap` and `evidence` are required.
  - `columns` selects base feature columns; each must be declared by every sidecar of
    the model (default: all declared). Chunk aggregates follow their base column.
  - Every sidecar under the root that records the model, and every table of its
    Contract B §4.1 family, is pinned by sha256. A file is claimed by the longest
    sidecar base it matches.
  - Refused: an unknown basis or field, an empty gap or evidence, a duplicate, a model
    with no sidecar, an undeclared column, and a model that is a member of a released
    block.
- `release verify` / `load_release` refuse a release whose attached files changed or
  went missing, and `release write` refuses an attached entry naming a battery model
  that is not marked attached.
- **Battery 0.4 (clamped 2026-11-13): attached models.** `BatteryModel.attached`; three
  models are pinned as attached: `context_affect` (viz2psy), `experiential` (viz2psy)
  and `lexical_norms_experiential` (word2psy; the nested prefix is documented).
  - An attached model passes `check_sidecar`, so its tables may sit in group tables.
  - It is never a block member: `space fit` leaves it out of a block's default members
    and refuses it in `--members`. It may still be an outside target.
  - `vitl14` (the ViT-L-14 embedding cache the heads read) is listed NOT_ADMITTED,
    and `context_affect` leaves NOT_ADMITTED. The live-registry clamp tests pass again.
  - `battery --json` rows carry `attached`.

### Changed
- `RELEASE_SCHEMA_VERSION` 1.4 → 1.5; release manifests always carry `attached` (a
  list, possibly empty).

## 0.60.0 — 2026-11-13

Minor bump: the readout's R² read sees a set in the caller's metric, as its
captured share and k-NN read already did (readout schema 1.1); and
`psytwill.directions`, per-direction member energy, universality and
split-half reliability of a fitted block.

### Changed
- **`psytwill.readout.readout`**: the ridge no longer z-scores each predictor
  column. Before, the three reads of one set used two metrics: the captured
  share and the Euclidean k-NN graph took the columns as given, the R² read
  took them z-scored. Two consequences:
  - A control draw is an arbitrary orthonormal basis of its span, with
    unequal coordinate variances. Z-scoring undid the variance match the
    control was drawn for, and its R² depended on which basis the draw came
    in.
  - A member's prior weight in the ridge grew with its column count, not
    with its variance in the caller's metric.
  R², `r2_per_fold`, `control_r2`, `r2_percentile` and the per-member R²
  columns change for any battery whose columns are not already equal in
  variance. Records carry `params.ridge_scaling = "set"`; `READOUT_SCHEMA`
  is 1.1.

### Added
- **`psytwill.directions`**, per-direction properties of a fitted block
  (`BlockMap`):
  - `member_energy`: each direction's squared loading on each member's
    whitened columns, normalised over members (long form, with member width).
  - `universality`: u_d, the participation ratio of a direction's member
    energies over the member count (1/M = one member, 1 = all equally).
  - `direction_reliability(reference, half_a, half_b, align=)`: rho_d, the
    correlation of each direction's scores between two half fits after
    aligning both to the reference, by one orthogonal Procrustes rotation
    (default) or by sign only (strict: a swap of near-equal eigenvalues
    scores low).
  - `direction_table`: `component, eigenvalue, u[, rho]`, one row per direction.
  - `python -m psytwill.directions <manifest> --out <table> [--energy <long>]`.
  - Disclosed: inside a degenerate eigenspace the PCA's basis is arbitrary,
    and so is u. PR whitening gives every kept member direction unit variance,
    so private directions of different members can sit at near-equal
    eigenvalues.
- `compare.ridge_predictivity(scaling=)`: `"column"` (default, unchanged:
  per-column z-score) or `"set"` (centre, then divide by one number, the root
  mean column variance from the training fold, so the alpha grid applies).
  With `"set"` the read depends on X's geometry only: rotating X's columns
  leaves R² unchanged. `space` and `geometry` keep `"column"`.

### Tests
- Rotating an anisotropic member's columns leaves every read unchanged:
  share, k-NN overlap, R², and each per-member R². Before the fix, R² moved
  (0.134 → 0.138 on the planted battery).
- A control-shaped predictor (`X @ B`, `B` orthonormal) gives the same R² in
  any basis of its span under `"set"`, and a different one under `"column"`.
- `test_directions.py`: energies and u worked by hand; u bounds; on a fitted
  block, a latent two members share has u = 2/3 of three and a private one 1/3;
  u changes with the basis of a degenerate eigenspace; rho high for stable
  directions and near 0 for noise; sign alignment is strict where Procrustes
  absorbs a swap; refusals.
## 0.59.0 — 2026-11-13

Minor bump: an outside target can come from its own tables and can be scored
without narrowing the block's rows. Space schema 1.19.

### Added
- `space fit --target-features TABLE ...`: tables read for the `--targets` only,
  never for members; allowed with `--like`, so a candidate extracted outside the
  battery is scored against an existing fit's exact inputs, rows and folds.
  Recorded as `target_inputs`.
- `space fit --target-rows {narrow,block}` / `fit_block(target_rows=)`. `narrow`
  (default) is the existing behaviour: the fit's rows are those every member and
  target hold. `block`: the members' rows alone. A target is absent (masked, never
  filled) from a block row its tables lack, and from rows on which it is
  undefinable, where `narrow` would drop that row for the whole block. The
  target's NaN refusal, column drops and support are decided on its own rows.
- Manifest `target_rows` {`mode`, `rows_absent`}.

## 0.58.1 — 2026-11-12

Patch: `scripts/fitcorpus/extract.py` lists NSD units again.

### Fixed
- `Roots.__init__` sets `nsd_hdf5` (from `--nsd-hdf5` / `$PSYTWILL_NSD_HDF5`). Since
  0.50.0 the assignment sat after the `return` in `framing_sha256()`, so it never
  ran, and listing `nsd/image` units (`plan`, `run`, `aggregate`) raised
  `AttributeError`. Regression test added.

## 0.58.0 — 2026-11-12

Minor bump: a readout of an opaque target through a battery's nameable
members, each read against a matched random-subspace control.

### Added
- **`psytwill.readout.readout(battery, target, nameable=, strict=, groups=)`**:
  how much of a target table (a network layer, another model, a brain
  response, on the battery's rows) the nameable members recover.
  - Two reads per member set: held-out grouped ridge R² (global) and k-NN
    overlap against a block-permutation null (local), Euclidean on both
    sides by default.
  - The control: random subspaces of the whole battery matched to the set's
    dimensionality and captured variance share
    (`psytwill.subspace.matched_subspaces`), read through the same two
    measures, reported as a percentile.
  - `strict` (a subset of the nameable members) is read first with its own
    control, so strict and full form a nested curve.
  - Per member: R² alone, without, and unique (full minus without).
  - Non-finite rows are dropped and counted, never filled. The record
    (`Readout.to_dict()`) carries `schema` `1.0` and every parameter.
  - No CLI verb yet, and no thresholds: what a share means is the caller's.

## 0.57.1 — 2026-11-12

Patch: account for viz2psy's new `context_affect` model.

### Changed
- `NOT_ADMITTED["viz2psy"]` lists `context_affect` (viz2psy 0.22.0): a
  candidate V member, extracted for its admission screen only. Without the
  entry, the live-registry cross-check (`test_live_registry_matches_clamp[viz2psy]`)
  fails once viz2psy ships the model. Listing it before that release is
  harmless: the check only subtracts names.

## 0.57.0 — 2026-11-11

Minor bump: LibriSpeech held-out splits for a separate held-out root.

### Added
- **`stage.py librispeech --split {train-clean-100,test-clean,test-other}`**
  (default `train-clean-100`, the fit split). A test split is staged exactly
  as the fit split, packed per speaker with curated transcripts.
- **Held-out root guard:** a test split stages only into a durable root
  holding a `HELDOUT` marker file, and the fit split is refused in one. A
  held-out root is laid out like the fit store, so `extract.py` runs on it
  unchanged via `--durable-root`, and no fit (which reads the fit store
  only) can see it. The test splits are speaker-disjoint from
  train-clean-100, so their `ext-librispeech-spk<N>-<k>` ids cannot collide.
- `fetch.py librispeech --subset test-other`.

### Fixed
- `battery.NOT_ADMITTED` lists aud2psy's `phonetics` (new in aud2psy
  0.23.0), so the live-registry check passes again: the model exists, but it
  is not a battery member unless its admission screen admits it.

## 0.56.0 — 2026-11-10

Minor bump: transcript QC flags for the Whisper fit corpora, and the L
exclusion list built from them.

### Added
- **`psytwill.transcript_qc`**: flags on a transcript table keyed
  `(stimulus_id, chunk_idx)`, where `chunk_idx` is row order within
  `stimulus_id` (how word2psy numbers the chunks it scores).
  - `loop_exclude`: chunks 2..n of a run of `N_LOOP` (5) or more consecutive
    chunks with identical normalised text. The first chunk of the run is kept.
    Shorter runs carry `run_len` and are kept.
  - `timing_compressed`: duration < 0.1 s or > 15 words/s. Flag only.
  - `lower_style`: lowercase, unpunctuated text, plus a per-stimulus share.
    Flag only.
  - `attach_asr` joins decoder confidences back on
    `(stimulus_id, onset, offset, text)` and refuses an ambiguous decoder table.
  - `RULES_VERSION` changes with any rule constant; written tables record it.
- **`extract.py qc`**: writes `<corpus>/qc/transcript_flags.parquet` (+
  `.meta.json` with the rules, and each input's sha256) for every corpus whose
  L text is Whisper output (the video corpora and `STAGED_WHISPER`). A corpus
  with some units lacking inputs is refused unless `--allow-partial`.
- **`extract.py exclusions`**: one `--exclude-rows` file = `--base-rows` ∪
  every Whisper corpus's loop rows, with a `reason` column and a sidecar. It
  refuses flags older than their inputs or written under other rules, and
  refuses to overwrite an existing list with different rows.

## 0.55.0 — 2026-11-10

Minor bump: AVCaps V goes through viz2psy's video path, as viz2psy video sets.

### Added
- **`extract.py` source `avcaps/video`:** AVCaps clips through viz2psy's video
  path, so the framing table applies, frames every 0.5 s, with the frame
  models minus `motion` (as for the stills). A cell is one viz2psy video set
  (viz2psy >= 0.20.0): `AVCAPS_VIDEO_UNIT` (100) whole clips of one split per
  call, in native-id order, each model loaded once per call.
  - Clips are read from `<media root>/avcaps/<split>_videos/<split>_videos/`,
    spelled as found there (the framing table's keys).
  - Units are `<split>-NNN`; rows are keyed `ext-avcaps-<native id>` through
    `--id-pattern`.
  - A clip whose name is not a native id fails at planning.
  - A cell counts as done only when its sidecar has the current table's
    sha256 and lists exactly the unit's clips, in order.
- **`psytwill.sidecar.VIDEO_INPUT_TYPES`** = (`video`, `video_set`).
  `input_framing_rule` reads a video set's rule (recorded once under
  `input.framing`) exactly as a single video's, so set and single-video
  outputs under one table are uniform.

### Changed
- `avcaps/frames` (staged PNG stills, which bypass the framing table) is
  marked superseded by `avcaps/video` in its description. It stays in the
  plan, so the 0.1.0 outputs remain addressable.
- `is_video_cell` accepts several video inputs (a set), not just one.

## 0.54.0 — 2026-11-09

Minor bump: the blender fit corpus gets a fetch verb and an extraction path.

### Added
- **`fetch.py blender`** (`--media-root` / `$PSYTWILL_FITCORPUS_MEDIA`):
  the Blender open movies that Blender serves as free official single files
  (Big Buck Bunny, Sintel, Caminandes 2, Elephants Dream), one file per film
  as `<media root>/blender/<native><ext>`, with a `MANIFEST.sha256`. Each
  download is checked against its pinned size (a changed file is an error).
  The files go to durable media, not scratch, because the framing table keys
  on their paths.
- **`extract.py`: blender runs like movie10 and friends**: `frames` (V +
  `caption_vlm`), `audio` (A), `transcript` (Whisper) and `vlmcap`. Units are
  one per film, with ids `ext-blender-<native>`. The three corpora share
  `VIDEO_CORPORA`. The `_cneuromod_*` unit builders became `_video_*`;
  `_cneuromod_media` is kept.

## 0.53.0 — 2026-11-09

Minor bump: battery 0.3 admits viz2psy 0.18.0's `caption_vlm`; the fit-corpus
extractor runs it on video corpora and scores its text.

### Added
- **Battery 0.3** (clamped 2026-11-09 against viz2psy 0.18.0): `caption_vlm`,
  a text-kind producer like `caption` (column `caption_vlm_text`, string;
  checkpoint `Qwen/Qwen3-VL-8B-Instruct@<revision>`). Nested-prefix exception
  `(caption_vlm, caption)`, resolved by the longest-match rule. Text-kind
  models never enter a block basis, so no fit changes.
- **`scripts/fitcorpus/extract.py`:** `caption_vlm` joins the movie10 and
  friends `frames` sources, and a new word2psy `vlmcap` source (prefix
  `vlmcap_`, every L model) scores each segment's `caption_vlm.csv`.
  `caption_vlm` runs at `--batch-size 32` (the reference run's), every other
  viz2psy model at 64.
- **GPU guard:** `run` refuses, before any cell, a selection holding
  `caption_vlm` cells unless every visible GPU's name contains
  `$CAPTION_VLM_GPU` (default `H100`; empty turns it off). Greedy bf16
  captions differ across GPU types, so one campaign uses one type. The error
  names the fix (`--skip-model caption_vlm`).

### Changed
- `V_MODELS` excludes viz2psy models by kind (`text`) instead of by the name
  `caption`, so no captioner can reach NSD stills or AVCaps frames.

## 0.52.0 — 2026-11-08

Minor bump: read-time window handling for time-keyed tables, driven by the
Contract B 1.4 window labels (0.51.0). Space schema 1.17 → 1.18.

### Added
- **Item masks.** Packed short-file corpora concatenate items with a silence
  gap (`staging`), so a windowed column's value near an item boundary was
  computed over two unrelated items. `space fit` and `space project` now make
  the member **absent** from a row where a column it kept read a window
  across two groups of the unit's segments table: the "absent unless
  complete" path, never a fill and never a row drop for the other members.
  A deselected column cannot mask its member. Per member
  `item_masked_rows`; top-level `item_masks`.
- **Segments record.** `psytwill features --segments-dir DIR` (at build) and
  `--refresh-segments DIR` (JSON only) record the staging `*_segments.csv`
  tables a features table was extracted against, each with its sha256, keyed
  by the `stimulus_id` inside the file. A missing or changed table refuses
  the read. `scripts/fitcorpus/extract.py aggregate` records them for every
  packed corpus. A table with no record is read as one item per clip, and
  the manifest says which tables had none.
- **`space project --causal`.** Each centred windowed column is shifted
  later by half its window (rounded to the grid; the rounding is recorded),
  so a row's value reads only input up to the row's end. The first
  half-window of each clip has no value: the member is absent there. A value
  whose source row was item-masked stays masked where it lands. Refuses a
  fit without window labels. The projection sidecar records `causal`,
  `window_reads` (shifts, item-masked and absent rows per member) and the
  segments per table.
- `BlockFit.project(..., absent=)` and `fit_block(..., absent=)`; a member
  made absent on a row never triggers that row's `undefinable` drop.

## 0.51.0 — 2026-11-08

Minor bump: Contract B 1.4 window labels on the consumer side (aud2psy
0.22.0 declares, per column, how much audio each row reads). Space schema
1.16 → 1.17, release schema 1.3 → 1.4.

### Added
- `window_sec` and `window_align` are label keys: validated (seconds > 0,
  `grid` or `event`; a number needs `window_align` `centred`/`trailing`),
  carried through `features`, and structural, so two inputs of one model
  whose windows differ (including declared vs undeclared) refuse to stack.
  They appear in every manifest's per-column labels and in the release labels
  table.
- `space fit --select` takes `window_sec` clauses: `window_sec<=0.5` (bounds
  `<=`, `<`, `>=`, `>`; `grid` counts as 0 s, `event` fails every bound) and
  `window_sec=event` / `!=grid`. A window clause refuses a member whose
  columns carry no window labels, naming the refresh to run.
- Per member (space schema 1.17): `window_sec` is the longest window over
  the columns in the fit (seconds, `grid` or `event`), with `window_align`,
  `window_columns` (grid / event / windowed counts),
  `window_undeclared_columns`, and `window_source: "labels"`. Labels must
  agree with a model-level declaration (producer `window_sec` or registry
  pin) where both speak.

### Changed
- **A battery entry with no window pin is undeclared, not "no window".**
  Before, `resolve_member_windows` returned `("battery", None)` for it and
  `release write` accepted that as grid-native, so tonal (3 s), rhythm
  (3 / 8.92 / 4 s), onsets_tempo (8 s) and psychoacoustic_fluctuation (2 s)
  would have been certified as unwindowed. The registry now pins `"grid"`
  explicitly (loudness, pitch, spectral, timbre, egemaps, speech, motion) and
  tonal at 3.0; models whose columns use different windows are not pinned
  and need 1.4 labels. `release write` refuses a time-keyed block member that
  is undeclared, including a 1.14–1.16 manifest's `("battery", null)`.
- `member_windows` in a release (schema 1.4) may hold `"grid"` / `"event"`.

## 0.50.0 — 2026-11-08

Minor bump: Contract B 1.3 input framing on the consumer side (viz2psy
0.17.0's stage 0: bar crop + square pixels from a reviewed framing table).
Features table schema 1.2 → 1.3 (additive).

### Added
- `psytwill features` records each input's framing rule (`inputs[].framing`:
  `frame_source`, `stage0`, `stage0_version`, `framing_table_sha256`) and the
  rule the table's video inputs share (`input_framing`; `null` without video
  inputs). It **refuses to stack video inputs framed under different rules**:
  a different table, a different stage-0 version, or a video extracted
  before stage 0 existed mixed with one after it (a partial re-extraction).
  A table of only pre-0.17.0 video inputs is legacy and still builds. Stills
  are never compared.
- The space member loader (`space fit`, `project`, `check`, ...) refuses member
  tables whose video framing rules differ, and refuses a table built before
  0.50.0 that holds viz2psy inputs when another table declares a rule
  (rebuild it with `psytwill features`; aggregation is cheap).
- `scripts/fitcorpus/extract.py`: `--media-root` / `$PSYTWILL_FITCORPUS_MEDIA`
  for raw source video (CNeuroMod is read there, spelled as found, matching the
  framing table's keys; `--scratch-root` keeps staged, derived media), and
  `--framing-table` / `$PSYTWILL_FRAMING_TABLE`, passed to every viz2psy cell
  that reads a video file (required for those cells). A video cell counts as
  done only if its sidecar was framed with the current table's sha256.

## 0.49.1 — 2026-11-05

### Fixed
- `labels.inventory_matcher` now accepts every inventory a model entry
  declares, not only the top level / `features`: word2psy's
  `chunk_aggregates` columns and `chunk_pooling`'s pooled pattern and
  `count_column`. 0.49.0 refused valid producer labels keyed on those
  columns (`<model>_n_pooled`, `{feature}_{stat}`), so
  `features --refresh-labels` failed on every table holding a pooled or
  aggregated word2psy model.

## 0.49.0 — 2026-11-05

Minor bump: Contract B schema_version 1.2 per-column `labels` on the consumer
side. Three schemas gain fields: features table 1.1 → 1.2, space manifest
1.15 → 1.16, release 1.2 → 1.3. Every older file still reads.

### Contract B 1.2 labels

- **Reader** (`psytwill.labels`). Each model's `labels` block (`default` plus
  `columns`, merged key by key; a `null` override removes a default key)
  resolves to one label set per column. `interpretability`, `derivation` and
  `derived_from` are checked against the contract's vocabularies, and
  `derived_from` must be present exactly for `formula-on-model`, `probe` and
  `zero-shot`. A `columns` key must be a column of the model; an embedding
  model's `pattern` inventory (`clip_{NNN}`) is matched as a pattern. A
  malformed producer block fails `features` loudly, naming the sidecar and
  model. A 1.0 or 1.1 sidecar reads as unlabelled.
- **Features table carry-through** (features schema 1.2). The sidecar records
  `model_labels` ({model: block or null}) and `model_labels_from` (the
  sidecar whose block was kept). Each input's model entry gets
  `labels_sha256`, a digest rather than the block, so a table of many inputs
  stays small. **Stacking rule:** two inputs of one model whose columns
  resolve to a different `interpretability`, `derivation` or `derived_from`
  are refused, as is a labelled input stacked with an unlabelled one. A
  difference only in `Description`, `LongName`, `Units`, `Levels`,
  `TermURL` or `source_validation` warns, and the newer sidecar
  (`created_at`) wins. `space fit` applies the same rule across tables.
- **`features --refresh-labels TABLE...`** patches a table's sidecar from its
  inputs' refreshed producer sidecars, reading only their headers. It is JSON
  only and combines with `--refresh-nulls`. `--refresh-nulls` no longer
  lowers a newer table's `schema_version` to 1.1.
- **Bookkeeping columns are never swept into a block.** `space fit` drops
  `derivation: bookkeeping` columns from every member and outside target
  before anything else, and records them as `per_member.<m>.bookkeeping_columns`.
  `space project` and `space check` select a fit's recorded columns by name,
  so a frozen fit is unaffected by labels its tables gain later.
- **`space fit --select EXPR`** keeps only member columns whose labels match:

      EXPR   := CLAUSE (';' CLAUSE)*        clauses ANDed; --select may repeat
      CLAUSE := KEY OP VALUE (',' VALUE)*   a value list is a set
      KEY    := interpretability | derivation
      OP     := '=' (in the set) | '!=' (not in the set)

  e.g. `--select 'interpretability=nameable;derivation!=probe,zero-shot'`.
  Selection is column-level and runs before the null policy: each member is
  whitened on its selected columns alone (its PR, rank and block weight are
  the subset's), only the selected columns' `nulls` act (an unselected
  column's NaN neither refuses nor masks, an unselected `undefinable` column
  drops no rows), and `max_nan_frac` and minimum support run on the selected
  columns. A member with no matching column is dropped from the block and
  listed in `selection.dropped_members`. A member with no labels is refused,
  naming the tables to `--refresh-labels`. Outside targets are scored whole
  (minus bookkeeping). `--like` copies the source's selection unless
  `--select` is given (`like.selection_from`).
- **Space manifest** (space schema 1.16): `selection` (null, or
  `expression`, `clauses`, `scope`, `dropped_members`), `labels_source`, and
  per member `labelled`, `checkpoint`, `labels` ({column: resolved labels}),
  `bookkeeping_columns`, `deselected_columns` and `circular_with`
  ({column: [members]}: the column's `derived_from` equals another member's
  checkpoint, a flag and never a refusal). Per target: `labelled` and
  `bookkeeping_columns`.
- **Export.** `space labels (--space MANIFEST... | --release RELEASE) -o
  labels.csv` writes a stimulus-free per-column table (block, member, column,
  `in_fit`, the labels, `circular_with`) and, beside it,
  `labels.columns.json`: a BIDS-style column dictionary with one entry per
  column. The BIDS keys (`LongName`, `Description`, `Units`, `Levels`,
  `TermURL`) sit at the top of each entry, with `interpretability`,
  `derivation`, `derived_from` and `source_validation` as extra keys.
  `space release write` writes both beside the release
  (`<stem>_labels.csv`, `<stem>_labels.columns.json`) when any pinned block
  recorded labels, and names them under `labels` (release schema 1.3).

### Back-compat

- With no `--select`, and no labelled bookkeeping column, a fit's weights are
  bit-identical to 0.48.0's.
- Space manifests of schema ≤ 1.15 load, project and release as before. They
  carry no labels, so `space labels` refuses them and a release of only such
  blocks records `labels: null`.
- Features tables of schema ≤ 1.1 read as unlabelled.

### Also in this release

- **`space project --k K` projects through the first K block components.**
  K runs from 1 to the fit's k, and the default is the fit's k, so existing
  calls are unchanged. A row with every member present gets the first K
  columns of the full projection. A row with a masked member is placed when
  its present members span K directions, so a smaller K places rows the
  fit's k leaves out. For example, a fixed-k audio block truncated close to
  its concatenation rank otherwise places only the rows where every gated
  member is present. The sidecar's `k` is the number of columns written,
  which is what `relate` checks. `fit_k` records the fit's own k when the
  two differ. `BlockFit.project` takes the same `k`.
- **`scripts/setup_env.sh --prefix` no longer rewrites the shared records.**
  A build at a non-shared prefix used to overwrite psytwill's committed lock
  manifests (`conda/`) and every family repo's `.conda-prefix`, repointing
  them at the personal build. It now leaves both alone unless `--record` is
  given. A build at the shared prefix writes them as before. Script only; the
  package is unchanged.

## 0.48.0 — 2026-10-16

Minor bump: relation manifests gain a field (schema 1.2 → 1.3), and a mix
that was silent is now refused or corrected.

### Changed outputs

- **Relation sides record their score view.** `space relate fit` writes
  `sides.<a|b>.view` (`covariance` or `whitened`, from the score table's
  sidecar), and `relate_schema_version` is 1.3. `space relate project` writes
  the input's `view` into its sidecar.
- **`space release project` feeds each relation side the view it was fitted
  on.** The release places blocks in the covariance view; a relation side
  fitted on whitened scores was handed those covariance scores and returned
  wrong coordinates without an error. It now gets the block's whitened scores,
  matching `space relate project` on a `--view whitened` table. A relation
  fitted on covariance scores is unaffected.

### Now refused (previously silent)

- **A score table in the other view.** `space relate project` and
  `space relate check` refuse a table whose view differs from the side's,
  and the message names the `--view` to re-project with.
- **A sidecar naming an unknown view** is refused at read.

### Back-compat

- A score-table sidecar without `view` was written before `space project
  --view` existed (0.44.0) and is read as `covariance`, the only view there
  was. A relation manifest without `sides.*.view` (schema ≤ 1.2) is read the
  same way. Such relations keep working on covariance tables and now refuse
  whitened ones.

## 0.47.0 — 2026-10-15

Minor bump: several fixes below change values that existing commands write.
Outputs produced by 0.46.0 in the affected cases should be regenerated.

### Changed outputs

- **`bench reconstruct` keeps whole-second bins.** Score tables written by
  `space project` carry string key columns (`"1.0"`), which never matched the
  member's respelled labels (`"1"`); every integer-valued time bin dropped out
  of the fit. `n_fit_rows`, the map and its CV R² change. Labels that collapse
  onto one spelling are now refused.
- **Nested-interval grid bins are kept** (`project`). A bin inside a long
  interval was dropped once a shorter interval nested in it had ended; it now
  goes to the latest-starting interval that contains it.
  `n_overlapped_bins` counts any earlier containing interval.
- **`matrices` pairs profile columns by name** in cross mode. Inputs whose CSVs
  order the same profile columns differently were compared column by column
  in the wrong order; inputs with different column sets of equal size are now
  refused.
- **`stimulus_id` strings are preserved.** Scores CSVs (`features`,
  `matrices`) and CSV feature tables read by `timelines` keep numeric-looking
  ids as written (`"001"`, not `1` or `1.0`).
- **`compose` numbers `chunk_idx`/`word_idx` once per stream**, across every
  text store, so one index names one item in every model.
- **`compose` fills empty grid bins per model.** A model with no rows for an
  item now gets explicit NaN rows at that item's bins, like any other empty
  bin, instead of no rows.
- **`--drop-ids` is honoured by `bench oddoneout` and `bench congruence`**
  (it was recorded in `params` but not applied).
- **`bench nextwindow` counts the horizon and gap in time bins**, not rows, so
  dropped NaN bins no longer make "next window" seconds away. The CLI passes
  `--window`; direct `next_window()` calls without `window=` keep row counting.
- **`timelines` pools replicate item-level rows by mean** (several captions of
  one image, a chunk's words), as `store.load_spaces` does, instead of keeping
  the first row.
- **Places dimension 416 → 467** in the battery (365 scene + 102 `sunattr`
  columns), following viz2psy's Places365 label fix (hulacon/viz2psy#4), which
  stopped every `/x/<name>/indoor|outdoor` class collapsing onto bare
  `indoor`/`outdoor` (314 scene columns instead of 365). The checkpoint string
  is unchanged, so `battery --check` cannot tell old and new stores apart.
  The battery is therefore re-clamped as **battery 0.2** (clamped
  2026-10-15, viz2psy pinned at 0.13.0, the release carrying the fix); fits
  and records citing battery 0.1 were founded on the 314-column inventory.
  **Fitted spaces whose members include `places` and were fitted on pre-fix
  Places columns must be refit**; projecting a new store through such a fit
  refuses (`lacks ... feature(s) the fit needs`).
- `compose` viewer media: same-named audio files in different directories
  (per-voice files) are no longer decoded once and reused.
- `SpaceMatrix.modality`/`extractor` load as `None`, not the string `"nan"`,
  for tables without a sidecar.

### Now refused (previously silent)

- `compose` checks unmatched stimulus ids before publishing anything, so a
  refused run no longer leaves tables behind that make the identical re-run
  report `up_to_date`.
- `compose` raises on an unreadable store sidecar instead of recording
  `checkpoint: null`.
- `timelines` refuses two non-BIDS events files with the same name stem, which
  would otherwise share one clock.
- `relate` refuses null join keys, which were dropped uncounted.
- `scripts/fitcorpus/extract.py aggregate` checks completeness per model, not
  per unit.

### Fixed

- `relate` score columns sort numerically (`V_999`, `V_1000`), not as
  strings; this matters only from k = 1000.
- Wrong-length `groups` in `compare` raise `SpaceError`, not `IndexError`.
- An empty registry cell no longer crashes the `viz movies` bundle build.
- `compose --modality-map` validates entries like `features` does.

### Requirements

- Python >= 3.11 and scikit-learn >= 1.8 (scikit-learn 1.8 dropped 3.10, so a
  3.10 install resolved a different scikit-learn API). The MDS compatibility
  shim for scikit-learn < 1.8 is removed.
