# Consumers

A consumer is any tool that reads venngram documents and acts on them. It declares what it honours in a support
record, so a document asking for more is refused by name before anything runs, and it may read foreign documents
through a format, or derive maps through a map source.

## Support records

A consumer's **support record** (`venngram.support`) declares, section by section, each contract it offers, so a
document asking for anything else is refused by name before anything runs, and without the consumer installed:

```yaml
schema_version: 9
kind: support_record
name: finetuning-scheduler
sections:
  tuning: {fields: [role, name, module, layers, stack, component, leaf, units, of], targets: [param],
           units: grad-mask, naming_schemes: [physical]}
  treatments: {ops: [add, scale]}
```

The core sections are `treatments` (the treatments a consumer applies, whether it steers activations with them or
applies their `weights` and `gradients` ops while tuning), `tuning` (address books whose sets select tensors to tune),
`circuits` (traced or validated circuits, attribution graphs in general; a prototype) and `formats` (the foreign formats
a package reads, with where to install it from). A `tuning` section that lists `of` acts on one `of` per set and one
gradient mask per conjunction. Its `units` says how it honours a unit set: `none` refuses them, `unit-adapter` tunes
them through a module whose parameters are per-unit values, and `grad-mask` (schema 9) takes them only under `of:
grad`, masking each selected tensor's gradient to those units and refusing a unit set read as values. Its `gradients`
list (schema 5) declares the readings beyond that: `mixed-sets`, a union
of a value part and a gradient part, `union-masks`, a union of gradient conjunctions with unit sets, `unit-axis` and
`physical-axis`, a unit set's explicit `axis` (with `axis` among its `fields`), `mask-algebra`, an intersection or a
difference of masks, and `element-masks`, an element mask. Its `pins: true` (schema 7) says it
checks the models a book pins (`AddressBook.check_pins`); a pinned book is refused by a consumer that does not. A
`treatments`
section's `gradient_ops` (schema 5) lists the ops its consumer applies to parameter gradients (a treatment's `gradients`
section), and its `readouts` the reductions it computes a readout with. Its `routes` (schema 8) lists the path
waypoint kinds its route resolver places (`address`, `graph_nodes`, `anchor`), for the `stop` and `route` ops on a
`path` target. A `circuits` section's `levels` (schema 9) lists the processing levels of the graphs it accepts
(`traced`, `pruned`, `validated`), and its `subsets` (schema 6)
declares the treatments over graph subsets it applies: the ops, the anchors it resolves, the featurizer kinds it
places, scalar or vector values, the columns and transforms, and whether it applies a restriction; reading graphs alone
is not permission to apply them. A section a record omits is a contract its
consumer does not offer. A section type the reader does not know is reported and skipped, never fatal: a section
defined outside venngram is namespaced (`acme.probes`), declared under `extensions` with the schema that defines it,
and parsed wherever code registers a parser for it (`register_support_section`). Schema 9 renamed two names: the
`steering` section is `treatments`, and `circuits.evidence` is `circuits.levels`. A schema 1 to 8 record still reads,
its old names through an alias table with a deprecation warning, and `python -m venngram.migrate` rewrites it; a
schema 9 record using an old name is refused by name. Schema 1 records read as a `treatments` section.

## Sources: map sources and formats

A **map source** derives a component map from something that knows an architecture (a model's own module tree through
`venngram.maps.drafter.ModuleTreeSource`; TransformerLens's adapters through
`venngram.maps.transformer_lens.TransformerLensSource`; or any package's own). The module-tree drafter names modules by
**drafting rules** that are data, from any number of sources: rules mined from the registry's own maps (so they grow
with it), bundled rule documents for transformer and state-space blocks, or any a family publishes (the `draft`
section of a `kind: rules` document). What no rule names becomes a `draft.*` row for a person or an agent to confirm, and
`draft_with_model` asks a model the caller chooses to complete the draft, then checks it against the model; a **format** translates documents
another tool writes into books and their treatments, for tools that do not integrate venngram themselves. Both are found by
entry point (`venngram.map_sources`, `venngram.formats`) or registered in process, and record their name and version as
provenance. A format's translation is written to a directory (`venngram.sources.write_translation`) and published like
any other documents. A manifest can list an installable format as data (a support record's `formats` section, naming
the formats a package reads and where to install it from), so a reader can say how to read a foreign document without
running anything.
