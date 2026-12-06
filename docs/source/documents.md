# Document kinds

Everything venngram reads is a versioned YAML document, with safetensors sidecars for bulk data. This page shows how
the documents nest and lists every kind.

## The core hierarchy

```text
address book (kind: address_book)
├── sets            name -> address (string or mapping form); @refs, set algebra
│   └── units       inline lists, or sidecar unit sets (kind: units, safetensors)
├── imports         namespace -> another book (path, document reference or URI)
├── requires        structure, naming scheme, model and dictionary pins
├── treatments      name -> treatment (what is done to the sets, for one model revision)
│   ├── stages      ordered; each is one site (at one execution visit, if it says so) + token scope + ordered ops
│   │   └── ops     op + target (a set, or a graph) + value (dose, doses, or from a table/graph) + operand
│   ├── operands    named tensors in a declared basis (inline, or kind: operands sidecars), or a low-rank map
│   │   └── weight patches (kind: weight_patch + weight_delta sidecar), for `weights` ops
│   ├── weights     ops on parameters, applied before any stage
│   ├── gradients   ops on parameter gradients each step
│   ├── readout     what an `of: grad` op's gradient is taken of (weighted reduction terms)
│   └── sampling, metadata   carried with the treatment
├── graphs          name -> graph subset (kind: graph_subset [+ graph_table sidecar]), by hash
└── tables          name -> unit table (kind: unit_table [+ unit_table_rows sidecar]), by hash or inline
```

The model side is separate from books, and books never name a model's code:

```text
component map, base (kind: component_map)   architecture -> stacks, layers, components, layouts, head sizes, execution
component map, overlay (kind: component_map, `overlay:` key)   what an adapter or artifact library adds, and its roles
rules (kind: rules)                          what verification expects / how the drafter names parts, as data
verification record (kind: verification_record)   the result of verifying a map against a reference configuration
        └── venngram.view(model) = base map + overlays detected on the model  ->  MappedView (a TunableView)
```

The consumer side and the distribution layer:

```text
support record (kind: support_record)   sections a consumer honours: tuning, treatments, circuits, extensions, formats
op declarations (kind: op_specs)        ops a consumer registers beyond the core ones
manifest (venngram.yaml)                lists a directory's documents with kind, schema, sha256 and needed files
store + document reference              <store>:<ref>[@<revision>]:<path>[#<sha256>]   (local, hub-model, hub-dataset, hub-bucket)
registry index (kind: index)            parquet rows over many manifests; lookup serves the best verified map
```

## Every kind

| kind | what it is | read through / needs | schema |
| --- | --- | --- | --- |
| `address_book` | named sets, imports, requirements, and optionally treatments, graphs and tables | its sidecars, imports, graphs, tables, operands, weight patches | 14 |
| `units` | a sidecar unit set (indices, bitmask, or element mask) | the book that names it | 2 |
| `weight_patch` | one tensor's delta (low-rank, sparse, dense) with base and result hashes | a treatment's operand; needs `weight_delta` | 1 |
| `weight_delta` | the patch's safetensors sidecar | the weight patch | |
| `operands` | a treatment's operand tensors (directions, subspaces, a low-rank map's factors) | the book whose treatment names it | 1 |
| `graph_subset` | a pruned piece of an attribution graph: nodes with coordinates, values and anchors, edges, provenance | a book's `graphs`; may need `graph_table` | 1 |
| `graph_table` | a large graph subset's node and edge sidecar | the graph subset | 1 |
| `unit_table` | recorded values per key (`(layer, unit)` by default), typed columns with stated meaning, provenance | a book's `tables`; may need `unit_table_rows` | 1 |
| `unit_table_rows` | a large table's row sidecar | the table (or the book, for an inline table) | 1 |
| `component_map` (base) | an architecture's structure: rows of module -> stack, layer, component, kind, layout, `unit_block`, execution sites | registry lookup by architecture | 7 |
| `component_map` (overlay) | what a library adds to a module tree and the roles its tensors take | detected from a model's modules | 5 |
| `rules` | verification expectations and drafting names for an architecture family | the verifier and drafter | 2 |
| `verification_record` | a map's verification result (checks, reference configuration, status) | the registry, to rank maps | 1 |
| `support_record` | what a consumer honours, by section | conformance and `check_support` | 10 |
| `op_specs` | op declarations a consumer publishes | the support check and the treatment reader | 4 |
| `index` | a registry index header (the rows are parquet) | registry lookup | 1 |
| manifest (`venngram.yaml`) | the list of a directory's documents | every fetch | 1 |

Fifteen kinds plus the manifest, of which five are sidecars a reader never opens directly (`units`,
`weight_delta`, `operands`, `graph_table`, `unit_table_rows`; see [Concepts, grouped](concepts.md#sidecars-one-tier-five-kinds)).
An experiment author meets three: the address book, and the graph subsets and unit tables it names. Map authors meet
maps, rules and records, and tool authors meet support records and op declarations. There is no standalone recipe
document: a treatment is written in its book. [Versions](versions.md) lists each kind's
current schema version.
