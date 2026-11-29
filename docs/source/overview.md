# Overview

## What venngram is

**venngram is a set-algebraic protocol for model addressing.** It is a cross-architecture, data-only way to share
precisely *which parts of a model you mean*, and optionally *what to do to them*. An address can name:

- tensors, for tuning;
- activation sites, for steering and capture;
- units inside either: neurons, latent features, attention heads, featurizer blocks and subspaces.

One address selects the same parts on every mapped architecture. Any tool can read it, and no tool owns it.

**The idea in one paragraph.** An **address** names a slice of a model, and addresses combine with set algebra (`&`,
`|`, `-`). An **address book** gives addresses names and may say what to do to them (**treatments**), together with
the values and findings those treatments read (**unit tables**, **graph subsets**). A tool sees a model through a
**tunable view** built from per-architecture **component maps**, and declares what it honours in a **support record**,
so a book asking for more is refused by name before anything runs. Everything is a versioned YAML document (with
safetensors sidecars for bulk data), shareable through **stores** and discoverable through a federated **registry**.
venngram never executes anything: it declares, validates and resolves, and the consumer acts.

% Each figure is written twice, a light and a dark copy, and the theme shows one: edit both captions together.

```{figure} _static/diagrams/one-book-every-tool-light.svg
:figclass: only-light
:width: 100%
:alt: One address book is read by every consumer, finetuning-scheduler and interpretune today and any other tool that declares support; each resolves the book's addresses through a tunable view built from component maps, which places the model's tensors.

One set of documents, read by every tool. Any consumer may read any part of a book: sets, treatments, tables and graphs,
limited only by what its support record declares. No tool's code appears in a book, and neither book nor view names an
adapter library: those arrive as data (overlay maps). The dashed boxes are consumers the protocol is designed for, not
ones that exist today.
```

```{figure} _static/diagrams/one-book-every-tool-dark.svg
:figclass: only-dark
:width: 100%
:alt: One address book is read by every consumer, finetuning-scheduler and interpretune today and any other tool that declares support; each resolves the book's addresses through a tunable view built from component maps, which places the model's tensors.

One set of documents, read by every tool. Any consumer may read any part of a book: sets, treatments, tables and graphs,
limited only by what its support record declares. No tool's code appears in a book, and neither book nor view names an
adapter library: those arrive as data (overlay maps). The dashed boxes are consumers the protocol is designed for, not
ones that exist today.
```

## Who uses it, and who could

venngram is a protocol, not a feature of one tool. Two packages consume it today, and they are meant to be the first
of many.

**Consumers today**

| consumer | what it does with venngram |
| --- | --- |
| [finetuning-scheduler](https://github.com/speediedan/finetuning-scheduler) | schedules which parameters thaw, train and checkpoint by address (by role, layer and component rather than by parameter-name regexes), masks and transforms gradients by address, and tunes through any model's tunable view |
| [interpretune](https://github.com/interpretune/interpretune) | applies treatments as interventions (steering, ablation, feature edits), runs analysis over addressed units and latent features, exports and applies attribution-graph subsets in new prompts, and reads published books of neuron and feature sets |

Neither tool reads only one part of a book: any consumer may read sets, treatments, tables and graphs, limited only by
what its [support record](consumers.md#support-records) declares.

**Consumers it is designed for**

- **Model editing** (weight patches, rank-one edits, neuron surgery): a book names the edited units and carries the
  patches, with the base tensor's hash.
- **Pruning, quantization and sparsity tools**: element masks and unit sets as the published masks, checked against
  the model they apply to.
- **Adapter and PEFT libraries**: choosing adapter targets by role, layer and component, the same on every
  architecture.
- **Interpretability catalogues and dashboards**: publishing neuron, feature and circuit sets with their provenance,
  so a finding can be cited, fetched and re-run.
- **Circuit discovery and attribution tools**: exporting pruned subgraphs that another tool applies in another
  context.
- **Training and RL frameworks**: gradient masks, gradient paths and readouts declared as data.
- **Evaluation and safety tooling**: ablating or monitoring named sets the same way across model families and
  checkpoints.
- **Model diffing and distillation**: comparing or transferring what one address selects in two models.

## Design commitments

| commitment | how the design meets it today | where it falls short |
| --- | --- | --- |
| **Open** | Apache-2.0; documents are plain YAML and safetensors, readable without venngram | the protocol is defined by one Python package; a written specification would let other languages implement it |
| **Federated** | the registry indexes anyone's manifests; documents stay with their authors and are named by reference | one seed registry, hosted under a personal Hub account; reserving a venngram organization is still open ([#124](https://github.com/speediedan/venngram/issues/124)) |
| **Distributed** | stores for local directories, Hub repositories and buckets; references pin a commit and a sha256 | no store yet for object storage outside the Hub (adding one needs no document change) |
| **Scalable** | sidecars for large unit sets, tables and graphs; a partitioned parquet index; fetching only what a document needs | registry rebuilds crawl everything; incremental indexing is not there yet |
| **Extensible** | registered ops, transforms, readouts, stores, loaders and URI resolvers; map sources and formats by entry point; support record extensions; overlay maps as data | the address grammar's fields are fixed in code; a new field is a venngram release |
| **Adaptable, fast-moving** | every kind carries a schema version, and readers read only the current one: they refuse a too-old or too-new document by name, registry lookups pass over both, and `migrate` brings an old document current | schemas move quickly (address books are at 13), so consumers must track pins; the API is experimental and may change in any 0.x release |
| **Architecture-general** | component maps for any module tree, drafted or verified without weights; overlays for library additions; execution timelines for looped models | the unit key is `(layer, unit)`; models not built from layers would need another key (see [Findings and values](findings.md#how-they-relate)) |

## Progressive levels

Each level adds one idea, and you can stop at any of them.

| level | you learn | you can then |
| --- | --- | --- |
| 1. [Addresses](addresses.md) | fields (`role`, `layers`, `component`, `units`, ...) and set algebra | select tensors, sites or units in any supported tool |
| 2. [Address books](address-books.md) | named sets, `@references`, imports, sidecar unit sets | share a selection as one document |
| 3. [Treatments](treatments.md) | stages of ops at sites, values, operands, `weights` and `gradients` sections, readouts | describe a steering, editing or training intervention as data |
| 4. [Findings and values](findings.md) | unit tables, graph subsets, provenance | publish where a treatment's values and targets came from, checked against the book |
| 5. [Models](models.md) | component maps (base and overlay), rules, verification, the tunable view | address any architecture by role, layer and component |
| 6. [Sharing](sharing.md) | manifests, stores, document references, the registry | publish and fetch documents with exact pins |
| 7. [Consumers](consumers.md) | support records, op declarations, conformance | know, before running, whether a tool honours a document |

[Document kinds](documents.md) shows how the documents of every level nest, and [Concepts, grouped](concepts.md)
gathers the names that belong to one idea.

## About the name

*Venn*, for the set algebra: unions, intersections and differences of overlapping regions. *Engram*, neuroscience's
term for the physical trace a memory or function leaves in the brain. A venngram is a set-algebraic specification of
the traces it targets in a model. Or, less soberly: set-algebraic intelligence substrate addressing.
