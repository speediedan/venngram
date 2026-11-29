# Treatments

A treatment is what is done to a book's sets, written in the book, for one pinned model revision.

- **Stages** apply in order, each at one site under one token scope (`all`, `last`, `prompt`, `generated`, positions, a
  slice). **Ops** within a stage apply in order, each seeing the previous op's output.
- **Ops are declared specs** (`replace`, `add`, `scale`, `project`, `reject`, `patch`, `clamp`, `replace_with_error`,
  and `stop` and `route` for paths, plus registered or published ones). venngram validates and composes them and
  never executes one.
- **Targets**: the whole activation, a set's units or features, a graph subset's nodes (`{graph}`, or its complement
  with `outside`), or a parameter (`param`, `param_units`) in the `weights` and `gradients` sections.
- **Values**: a `dose`, a per-unit `doses` table, or `from` a column (of a unit table, or of a graph's nodes),
  through a pipeline of declared transforms (`scale`, `abs`, `normalize`, `statistic`, `sign_of`,
  `sign_aware_scale`).
- **Operands** are named tensors in a declared basis, inline or in sidecars. A weight patch is the operand of a
  `weights` op.
- **Readouts** say what a gradient is taken of: a weighted sum of registered reductions over addressed activations.
- **Composition** (`compose`): treatments on one revision compose stage by stage. Ops that do not commute need an
  explicit order.

## In full

A book may carry **treatments**: what is done to its sets for one model, by name, under its `treatments` section, so a
selection and what is done to it travel together in one document. A treatment (`venngram.treatment.Treatment`)
is ordered **stages**, each applying ordered **ops** at one site under one
token scope. An op acts on the whole activation, a set's units or a latent space's features; it may take a named
**operand** (a direction, a pair, a subspace, each in a declared basis, inline or in a sidecar) and a **value** (a dose,
a per-unit table, or a column of a unit table through declared transforms, each with a stated meaning and
conformance vectors a consumer's evaluator runs). A unit target is one address with explicit layers and `units`, or a
composition of such sets at one site with the set algebra (`@a & @b`, `@a | @b`, `(@a & @b & layers:12) - @control`),
resolved over `(layer, unit)` pairs when the treatment is read; an empty, mixed-site or feature-set composition is
refused by name. A treatment's `weights` section (treatment schema 3) holds ops on parameters instead, applied to the tensors before
any stage and kept in them: a whole tensor is a `param` target, a set with `units` a `param_units` one, along each
tensor's unit axis (see [Maps](models.md#maps-base-and-overlay)). A weight op acts on every token, and an `add` or `replace` may take a
`delta` operand, a weight patch (`venngram.patches`: a `kind: weight_patch` document naming the tensor, its shape and
the hash of the base it applies to, with a low-rank, sparse or dense delta in a sidecar). A `gradients` section (treatment
schema 4) holds ops on parameter gradients: its target sets say `of: grad`, and each op acts on a step's accumulated
gradient of the tensors it targets, never materialized into them (`scale`, `replace` with a zero value as the declared
form of a mask, `add`, and `project` and `reject` on a whole tensor). A stage op on an `of: grad` target acts on the
gradient of a scalar, which the treatment states as a `readout` (`venngram.readouts`, treatment schema 4; a stage may
replace it with its own): the weighted sum of terms, each a registered reduction (`sum`, `project` with a vector
operand, `norm`, or one added with `register_readout`, each with a stated meaning and conformance vectors run by
`check_readouts`) of the activations a book set addresses at a token scope, so "the logit difference of two tokens at
the last position" is two `sum` terms over `unembed`'s output units weighted 1 and -1. Ops are declared specs
(`venngram.ops`: `replace`, `add`, `scale`, `project`, `reject`, `patch`, `clamp`, `replace_with_error`, and any
registered in code or read from a published `op_specs` document); venngram validates and composes them and never
executes one. `replace_with_error` is a straight-through substitution: for an operand $o$ at an activation $x$ it
gives $o + \mathrm{sg}(x - o)$, so the forward value is $x$ and the gradient reaches $o$, not $x$. A token scope is `all`, `last`, `prompt` (the input, before any
generated token), `generated` (each decode step), explicit positions or a slice. A treatment's `sampling` holds the
generation settings its result was measured under (named as Hugging Face's `generate` names them, `treatment.SAMPLING_KEYS`):
venngram carries it and never reads it, a consumer that generates applies the keys it honours and refuses the treatment
for one it does not, and its free-form `metadata` is read by no one. A consumer declares what it honours as
a `Support` record, in code or as the `treatments` section of a published `support_record` document (see "Support
records" below), and `check_support` names everything a treatment asks for beyond it. `compose` joins treatments stage by stage, refusing
ops that do not commute unless the composition gives an order. Applying a treatment is the consumer's; treatments written in another tool's format
are read by an adapter outside venngram's core.
