# Consumers

A consumer is any tool that reads venngram documents and acts on them. It declares what it honours in a support
record, so a document asking for more is refused by name before anything runs, and it may read foreign documents
through a format, or derive maps through a map source.

## Support records

A **support record** (`venngram.support`) is a consumer's declaration of what it honours, section by section. Any
document that asks for something else is refused by name, before anything runs and without the consumer installed.

```yaml
schema_version: 10
kind: support_record
name: finetuning-scheduler
sections:
  tuning: {fields: [role, name, module, layers, stack, component, leaf, units, of], targets: [param],
           units: grad-mask, naming_schemes: [physical]}
  treatments: {ops: [add, scale]}
```

**The sections.** A section a record omits is a contract its consumer does not offer.

| section | the consumer honours |
| --- | --- |
| `tuning` | address books whose sets select tensors to tune |
| `treatments` | treatments it applies: steering activations with their stages, or applying their `weights` and `gradients` ops while tuning |
| `circuits` | traced or validated circuits and attribution graphs (a prototype) |
| `formats` | the foreign formats a package reads, and where to install it from |
| `extensions` | sections defined outside venngram (below) |

**A `tuning` section declares:**

- `fields` and `targets`: the address fields and target kinds it reads.
- `units`, how it honours a unit set:
  - `none` refuses unit sets;
  - `unit-adapter` tunes them through a module whose parameters are per-unit values;
  - `grad-mask` takes them only under `of: grad`, masking each selected tensor's gradient to those units, and refuses
    a unit set read as values.
- `of`: with `of` among its fields, it acts on one `of` per set and one gradient mask per conjunction.
- `gradients`, the gradient readings it honours beyond that:
  - `mixed-sets`: a union of a value part and a gradient part;
  - `union-masks`: a union of gradient conjunctions with unit sets;
  - `unit-axis` and `physical-axis`: a unit set's explicit `axis` (with `axis` among its `fields`);
  - `mask-algebra`: an intersection or a difference of masks;
  - `element-masks`: an element mask.
- `pins: true`: it checks the models a book pins (`AddressBook.check_pins`). A pinned book is refused by a consumer
  that does not.
- `naming_schemes`: the vocabularies its views provide. A book that requires another is refused by name.

**A `treatments` section declares** the ops it applies, and:

- `gradient_ops`: the ops it applies to parameter gradients (a treatment's `gradients` section);
- `readouts`: the reductions it computes a readout with;
- `routes`: the path waypoint kinds its route resolver places (`address`, `graph_nodes`, `anchor`), for the `stop`
  and `route` ops on a `path` target;
- `passes: true`: it applies a stage at the one execution pass the stage's `visit` names. A treatment with such a
  stage is refused by a consumer that does not;
- value sources and transforms: the ways it reads a value.

**A `circuits` section declares:**

- `levels`: the processing levels of the graphs it accepts (`traced`, `pruned`, `validated`);
- `subsets`: the treatments over graph subsets it applies: the ops, the anchors it resolves, the featurizer kinds it
  places, scalar or vector values, the columns and transforms, and whether it applies a restriction. Reading graphs
  alone is not permission to apply them.

**Extensions.** A section type the reader does not know is reported and skipped, never fatal. A section defined
outside venngram is namespaced (`acme.probes`), declared under `extensions` with the schema that defines it, and
parsed wherever code registers a parser for it (`register_support_section`).

**Checking a book.** `SupportRecord.check_book(book)` lists every way a book asks for more than the record's `tuning`
section honours, and `check_treatments(book)` does the same for its treatments against the `treatments` section.
Under `units: grad-mask` a unit set is judged by how it is used:

- with no other argument, the book's own references decide: a unit set some set of the book reads under `of: grad` is
  a mask, and any other is used as values;
- `sets=` names the sets the consumer uses as values (with what they reference), so a book shared for several purposes
  is judged by the sets this consumer uses;
- `masked=` names the sets it uses under `of: grad` from outside the book (a consumer's `@rows & of:grad`), judged as
  gradient masks.

`python -m venngram.conformance` runs these checks over a published directory ([Sharing](sharing.md)).

## Sources: map sources and formats

A source brings in what venngram does not write itself:

- A **map source** derives a component map from something that knows an architecture:
  - a model's own module tree, through `venngram.maps.drafter.ModuleTreeSource`;
  - TransformerLens's adapters, through `venngram.maps.transformer_lens.TransformerLensSource`;
  - any package's own.
- A **format** translates documents another tool writes into books and their treatments, for tools that do not
  integrate venngram themselves.

**Drafting from a module tree.** The drafter names modules by **drafting rules** that are data, from any number of
sources:

- rules mined from the registry's own maps, so they grow with it;
- bundled rule documents for transformer and state-space blocks;
- any a family publishes, in the `draft` section of a `kind: rules` document.

What no rule names becomes a `draft.*` row for a person or an agent to confirm. `draft_with_model` asks a model the
caller chooses to complete the draft, then checks it against the model.

**Finding and recording sources.** Both kinds are found by entry point (`venngram.map_sources`, `venngram.formats`)
or registered in process, and each records its name and version as provenance. A format's translation is written to
a directory (`venngram.sources.write_translation`) and published like any other documents. A support record's
`formats` section lists an installable format as data, naming the formats a package reads and where to install it
from, so a reader can say how to read a foreign document without running anything.
