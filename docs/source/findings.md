# Findings and values

venngram keeps three things apart (decided in [#15](https://github.com/speediedan/venngram/issues/15)):
**selection** (sets), **treatment** (ops), and the **findings and values** they rely on. No type is called "finding".
A finding is something a measurement or an attribution produced, and venngram gives it one of these document forms:

| construct | what it records | how a treatment uses it | checked when the book loads |
| --- | --- | --- | --- |
| **unit table** | values per unit (a dose, a hit rate, a null), one finding per table, with stated column meanings and provenance | `value: {from: {table: <table>, column: <col>}}`, optionally through transforms such as `sign_of {column}` | the table and column exist, and every member of the target has a row (where members are listable without a model) |
| **graph subset** | a pruned attribution-graph subgraph: feature, error, embedding and logit nodes with their values and anchors, edges as attributions, and provenance (prompt, tokenizer, targets, pruning) | `target: {graph: <name>}` applies its feature nodes in a new prompt (each placed by its anchor), `value: {from: {graph, column, baseline}}`, `outside:` for the complement; a path waypoint may name its nodes | nodes and anchors well formed, the graph pins the treatment's model, and every node site is reached by a stage |
| **readout** | the scalar a gradient op differentiates | `readout:` on a treatment or stage | terms resolve to book sets |
| **verification record** | a map's checks against a reference configuration | ranks maps in the registry | the registry reads its status |

A treatment may also carry free-form `metadata` (notes, examples), which venngram carries and never reads.

% Each figure is written twice, a light and a dark copy, and the theme shows one: edit both captions together.

```{figure} _static/diagrams/findings-sources-light.svg
:figclass: only-light
:width: 100%
:alt: A measurement produces a unit table, keyed by layer and unit, that a treatment reads values from; an attribution graph is pruned into a graph subset whose anchored feature nodes a treatment targets; the book checks both when it loads, and the consumer applies them.

Where a treatment's values and targets come from. A unit table answers “how much, for each unit”, and a graph subset
answers “which features, where in the prompt”. A graph node is placed in the new prompt by its anchor (absolute, from
the end, a token match, or every position).
```

```{figure} _static/diagrams/findings-sources-dark.svg
:figclass: only-dark
:width: 100%
:alt: A measurement produces a unit table, keyed by layer and unit, that a treatment reads values from; an attribution graph is pruned into a graph subset whose anchored feature nodes a treatment targets; the book checks both when it loads, and the consumer applies them.

Where a treatment's values and targets come from. A unit table answers “how much, for each unit”, and a graph subset
answers “which features, where in the prompt”. A graph node is placed in the new prompt by its anchor (absolute, from
the end, a token match, or every position).
```

## How they relate

- **Tables feed values, graphs feed targets.** A unit table answers "how much, for each unit", and a graph subset
  answers "which features, where in the prompt". Both are cited from the book by sha256, so a book is published with
  exactly the values it was written against.
- **Units are the join key, for now.** Table rows are keyed by `(layer, unit)` unless a table declares another key, the
  pairs a unit target resolves to, so the book can check that a table covers its target without a model. This is a
  deliberate starting point, chosen to keep tables simple to write and to check:
  - for a looped or shared-weight model, the layer is the weight layer a visit reads, so a table about one visit's
    activations will need the visit (a pass) in its key;
  - models that are not built from layers at all (tree-structured or graph-structured models, for example) would need
    another key entirely;
  - keys are expected to grow (a pass, a position, a coordinate within a unit) as consumers need them, each by a schema
    change that older readers refuse rather than misread. The aim is to balance generality across architectures with
    documents a person can still read and write.
- **Provenance is mandatory.** A unit table pins the checkpoint its values were measured on and its source, version
  and license. A graph subset pins the model and the source prompt's tokenizer. Neither has to match the treatment's
  model exactly (the values may come from a quantized variant), but the pins make the difference visible.
- **Without the section, tables stay with the caller.** A book with no `tables` section works as before, and a
  consumer passes tables in. `AddressBook.unit_tables()` gives a book's tables in that same shape.
- **Consumers declare what they apply.** A support record's `treatments` section lists value sources and transforms,
  and its `circuits` section (with `subsets`) lists the graph ops, anchors and node kinds it honours.

## Unit tables

The values a treatment's `from` values read are a `kind: unit_table` document (`venngram.tables`): one row per key
(`key: [layer, unit]` unless the table declares another), typed columns that each state their meaning (a `description`, optionally a `measure` and a `dtype` of
`float` or `int`), and its provenance: the checkpoint the values were measured on (`model: {id, revision}`) and its
`source` with a `license` and a `version`, `commit` or `revision`. A table says what its values are, not why they were
chosen, so a measured statistic, a published setting and a random-unit null are all tables. A book names the tables its
treatments read under `tables`, each cited by hash or written inline, so it is published with them:

```yaml
tables:
  nf_anime: {file: tables/nf_anime.yaml, sha256: 9c1e...}
treatments:
  nf_anime:
    model: {id: Qwen/Qwen3.5-4B, revision: pinned-model-commit}
    stages:
      - site: mlp.out.hook_in
        ops: [{op: add, target: {set: nf_anime}, value: {from: {table: nf_anime, column: dose}}}]
```

A table holds one finding per unit: a unit that is a finding for two targets is a row in two tables. In a book with a
`tables` section, a `from` value naming a table or a column the book lacks, or a target member without a row, is
refused when the book loads, as is a transform such as `sign_of` reading a column the table lacks; a book without one
leaves the tables to its caller. `AddressBook.unit_tables()` gives the tables in the shape a consumer takes
(`{table: {column: {(layer, unit): value}}}`), and a large table goes to a safetensors sidecar (`rows: {file, sha256}`)
with integer `layer` and `unit` columns.

A table declares the coordinates its rows are keyed by, from `stack`, `layer` and `unit`, and a reader refuses a key
it does not know by name, so the key can grow (a pass, a position) without being misread. A unit target sits in one
block stack, and a table whose key has no `stack` is the primary stack's: a target in another stack (`stack: vision`)
is refused against it. A table keyed by `[stack, layer, unit]` gives each row's stack (a row without one is the
primary stack's), and `unit_tables(stack="vision")` gives that stack's rows.

## Graph subsets

A pruned piece of an attribution graph is a `kind: graph_subset` document (`venngram.graphs`): nodes with their
coordinates and source values, optional edges with their attributions, and the provenance of the graph they came from
(the source prompt's pinned tokenizer and token ids, attribution targets, pruning). A book names the graphs its
treatments apply under `graphs`, each cited by hash, and an op targets one with
`target: {graph: <name>}`, reading its value `from` a node column, optionally as a delta from a
baseline column:

```yaml
graphs:
  reasoning: {file: reasoning.yaml, sha256: 4be1...}
treatments:
  transfer:
    model: {id: example/model, revision: pinned-model-commit}
    stages:
      - site: mlp.out.hook_out
        ops:
          - {op: add, target: {graph: reasoning},
             value: {from: {graph: reasoning, column: activation, baseline: baseline}}}
          - {op: replace, target: {graph: reasoning, outside: {set: universe, tokens: prompt}}, value: {dose: 0.0}}
```

Each feature space declares its units' coordinates, so no featurizer is assumed: `index` lists the identity axes (one
tier, `[feature]`, for a transcoder or SAE; the block index, and optionally a coordinate within the block, for a
block-sparse featurizer), and `value_shape` the shape of one node's value (a scalar, or `[d]` for a block's intra-block
state). Each node carries an **anchor** that places it in a new prompt: an `absolute` position, an offset `from_end`, a
`token_match` of an exact span of token ids (unique unless an `occurrence` is given), or `all` positions.
`GraphSubset.plan` resolves every node before returning: a node without an anchor, an anchor that does not resolve, or
two nodes landing on one coordinate refuses the whole plan, never dropping a node. A restriction
(`outside: {set: ...}`) targets everything else in a finite feature set of the book, for ablating all but the subset
(`GraphSubset.restriction`). Only feature nodes are applied; error, embedding and logit nodes and edges are context. A
large table goes to a sidecar (`nodes: {file, sha256}`): a safetensors file of typed columns, one row per node, where
integer identities stay integer columns. `anchor_cases` gives conformance vectors for anchoring, and a consumer declares
what it applies in its support record's `circuits.subsets` section.
