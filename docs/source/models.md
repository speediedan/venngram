# Models: maps and views

- A **base map** describes an architecture once (rows of module path -> stack, layer, component, kind). Measured
  extras: each row's weight `layout`, an attention projection's `unit_block` (head size; the view checks it against the
  loaded model), and an `execution` timeline of visits and sites for looped or shared-weight models.
- **Where maps come from.** A map is written by hand, drafted from a model's own module tree (the drafter, which needs
  no library), or derived from a map source such as TransformerLens's architecture adapters (sources are found by
  entry point, so a package can ship one; see [Consumers](consumers.md#sources-map-sources-and-formats)).
- **Verification** checks a map against an architecture without weights (existence, partition, widths from the
  configuration, layouts, head sizes, forward order), driven by layered **rules**, and writes a **verification record**.
- **Registration and sharing.** A map is registered in process, or published with its record in any store and indexed
  by the registry, which serves the best verified map for an architecture.
- An **overlay map** describes a library's additions (PEFT LoRA, spliced SAEs) and their roles. It is detected from
  the model, so one overlay serves every architecture.
- `venngram.view(model)` composes the base map and the detected overlays into a **MappedView**, an implementation of
  the **TunableView** protocol, which maps a consumer's logical names to physical parameters with a role for each.

% Each figure is written twice, a light and a dark copy, and the theme shows one: edit both captions together.

```{figure} _static/diagrams/maps-and-view-light.svg
:figclass: only-light
:width: 100%
:alt: venngram.view combines the model's base map and the overlay maps detected on the loaded model into a MappedView that gives consumers logical names and roles; separately, verification checks a base map against rules and writes a verification record.

Maps describe architectures, and the view binds a model. The view maps a consumer's logical names to physical tensors,
with a lifecycle role for each (`base`, `adapter`, `intervention`, `latent`, `fitted`, `artifact`). Measured map data
(weight layouts, attention head sizes, an execution timeline for looped models) is checked against the loaded model
where it can differ between checkpoints.
```

```{figure} _static/diagrams/maps-and-view-dark.svg
:figclass: only-dark
:width: 100%
:alt: venngram.view combines the model's base map and the overlay maps detected on the loaded model into a MappedView that gives consumers logical names and roles; separately, verification checks a base map against rules and writes a verification record.

Maps describe architectures, and the view binds a model. The view maps a consumer's logical names to physical tensors,
with a lifecycle role for each (`base`, `adapter`, `intervention`, `latent`, `fitted`, `artifact`). Measured map data
(weight layouts, attention head sizes, an execution timeline for looped models) is checked against the loaded model
where it can differ between checkpoints.
```

## Maps: base and overlay

`venngram.maps` reads maps, in two shapes. A **base map** (a component map) is one YAML document per architecture
naming where each of its components lives in its module tree; an **overlay map** describes what a library adds to a
tree and the role each of its tensors takes (below). A base map can describe any PyTorch model, not only the
architectures some library already adapts:

- rows name whatever components the model has (`mixer.conv`, `moe.router`, `projector`);
- a component whose behaviour the bundled kinds do not describe gets a kind declared in the document (`kinds:`);
- a heterogeneous stack restricts a row to the layers that have it (`layers: odd`), or marks it `optional` so it
  applies wherever its module exists (a hybrid stack whose layout varies with the model's size);
- further block lists (an encoder and a decoder, a vision tower) are declared as named stacks (`stacks:`), and a model
  with no block list is mapped by its other rows.

```yaml
schema_version: 7
architecture: Hybrid          # matched against the model's class name
kinds:
  mixer: {output: tensor, sublayer: true}
components:
  blocks.{i}:            {module: "trunk.{i}",              kind: block}
  blocks.{i}.attn.q:     {module: "trunk.{i}.attention.wq", kind: linear, layers: odd}
  blocks.{i}.mixer.conv: {module: "trunk.{i}.mixer.conv",   kind: linear, layers: even}
  unembed:               {module: "readout",                kind: unembed}
```

A shared vocabulary (`embed`, `ln1`, `attn.q`, `attn.k`, `attn.v`, `attn.o`, `ln2`, `mlp.gate`, `mlp.in`, `mlp.out`,
`ln_final`, `unembed`, and a few more) is the convention for the parts many architectures have, so one address selects
the same part on all of them; its names match the ones TransformerLens's bridge and interpretune's activation points
emit. A component outside it simply uses a name of its own.

**Maps are found through registries, not bundled.** A map is looked up first among those registered in the running
process, then in the configured registries (`VENNGRAM_REGISTRIES`, a list of index locations; unset, it is the seed
registry, and empty, none). A registry is an index over published maps, rebuilt by a crawler from manifest locations
and from Hub repositories tagged `venngram`, so a map from any source (written by hand, drafted from a module tree, or
derived from TransformerLens or another package) is indexed and found like the seeds. Several maps may serve one
architecture: lookup serves the best verified one, and `venngram.registry.rows` lists every candidate. The index is a
parquet dataset partitioned by kind and subject (architecture, or model id for checkpoint documents), so a lookup reads
one small file however large the registry grows; the last revision read is served from the cache, with a warning, when
the store is unreachable (or `HF_HUB_OFFLINE` is set), and a registry never read before fails by name. A caller that
must make no request at all asks for that per call, `component_map_for(architecture, cache_only=True)`, rather than
setting `HF_HUB_OFFLINE` for the whole process: the lookup reads the cached index and map with the same ordering,
selection and sha256 checks, treats an architecture as absent only when the cached subject list proves it, and raises
`venngram.errors.CacheMissError` when the cache cannot decide. A location may
pin a revision (`hub-dataset:<owner>/<repo>/index@<commit>`), so an example rendered against it cannot be moved by a
later registry generation. `venngram.maps.known_architectures()` and `known_overlays()` list what the process and the
registries know.

```bash
python -m venngram.registry build --source hub-dataset:<owner>/<repo>/maps --discover-hub --out ./index
python -m venngram.registry publish ./index hub-dataset:<owner>/<repo>/index
python -m venngram.registry lookup Qwen3ForCausalLM     # every candidate, and the one served
```

The seed registry covers GPT-2, Llama, Mistral, Qwen2, Qwen3, Qwen3.5 (hybrid linear and softmax attention, text-only
and multimodal), OPT, Gemma 2, Gemma 3 and Gemma 3 multimodal, each verified against a model of its architecture, and
the seeds derived from TransformerLens's adapters are cross-checked against them. TransformerLens is one source of seeds (`venngram.maps.transformer_lens` derives a map from an
adapter); venngram does not depend on it.

A map is verified against an architecture without downloading weights: on a meta-device model built from the
configuration, every row's module exists, every parameter is claimed by exactly one component, and the widths the
configuration implies hold (`attn.q` and `attn.k` differ under grouped-query attention, so a swap fails); a forward on
a small random-init model confirms the order within a block, which catches swapped labels that widths cannot. What the
width and order checks expect is data, not code: rule sets (the `verify` section of a `kind: rules` document, which
holds a family's drafting rules too, in its `draft` section) layered from a bundled `core` set (the conventional decoder
parts), the map's own `verification:` section, and any the caller passes, where a later layer replaces an entry by key
and `null` removes one. A map for an architecture nobody anticipated states its own widths and orders, and a
parallel-residual one drops the core chain that does not hold for it:

```yaml
verification:
  config:  {experts: [num_experts]}                       # a meaning: configuration fields, or arithmetic
  widths:  {moe.router: {in: hidden, out: experts}}       # expressions over the meanings
  order:   {attn_then_mlp: null,                           # remove a core chain
            parallel_mlp: [ln2, mlp.in, mlp.out]}          # add one of its own
```

A rule applies only where the map names its component and the configuration states what it needs, so a map is
reported `partial` rather than failed for what nothing claims. Each record keeps the order observed in the first block,
evidence a later checkpoint can be compared against without any rule.

A component's **units** lie on the side of it that is not the residual stream (`venngram.maps.schema.UNIT_SIDES`): an
MLP's neurons are the `out` side of `mlp.in` and the `in` side of `mlp.out`, a head's dimensions the `out` side of
`attn.q` and the `in` side of `attn.o`. That is a fact of the vocabulary. Which tensor dimension a side is depends on the
module (`nn.Linear` stores `[out, in]`, GPT-2's `Conv1D` and `nn.Embedding` store `[in, out]`), so a map records
each row's measured `layout`: `venngram.maps.verification.with_layouts(doc, model)` writes it, the `layout` check refuses
one the module disagrees with, and `MapStructure.unit_dim(name, ndim)` gives the dimension of a row's own weight or
bias that runs along its units.

A component map can record `unit_block`, the number of consecutive unit-axis coordinates in one attention
head. `with_layouts` adds it to projections whose head size it can measure: the projection's width over its head
count, or `head_dim` where no count is stated. Counting comes first because a head's block need not be `head_dim`
wide: a gated attention's query projection carries each head's query and gate side by side. Verification checks the
recorded sizes against the unit-axis widths, that query and output head counts match, as do key and value head counts,
and that query heads group evenly over key/value heads. Fused QKV rows need separate projection boundaries, so the
builder leaves their head size unset. Checkpoints of one architecture can have different head sizes, so a view checks
a recorded size against the head size its model measures and refuses whole heads when they differ, rather than cut
them at the wrong boundaries.

In an address book, `units:{heads:[2,5]}` selects whole heads. For example, the gradient address
`component:attn.o & layers:12 & leaf:weight & units:{heads:[2,5]} & of:grad` expands heads 2 and 5 along the output
projection's recorded unit axis. The selection requires a row with `unit_block`. Coordinate lists, slices and
sidecars under `units` still index individual coordinates, including slices that cross head boundaries.

Maps can declare an execution timeline and named sites. `point:state.active & layers:12 & passes:3`
selects a visit to a weight layer. A resolved site gives the hook module, that module's call index and the path
into its inputs or output. The [Inkling 2 Mini map](https://github.com/speediedan/venngram/blob/main/registry/candidates/README.md) shows how to address repeated
attention and MoE layers with shared parameters.

On a looped model the call index is the whole address of a visit: a timeline off by one call names the wrong pass and
still resolves. Verification checks the declared depth and that each site's module exists. Pass a forward to check the
calls themselves: `venngram.maps.verification.check_execution(cmap, model, run)` runs `run(model)` once, usually on a
small randomly initialized instance with the same layer count and loops, and refuses the map when the observed visits, a
module's call count, the visit a bound call runs at, or a site's path into its value differs from what the map declares.
It names the first mismatch for each module.

```bash
python -m venngram.maps.verification Qwen/Qwen3-0.6B --record qwen3.yaml   # or venngram.maps.verify(config_or_model)
python -m venngram.maps.verification Qwen/Qwen3-0.6B --against qwen3.yaml  # a later run must observe the same order
```

**Overlay maps.** What a library adds to a model's module tree is data too, so venngram's code names no adapter
library. An overlay says which module patterns take which role, and when it applies:

```yaml
schema_version: 5
overlay: peft.lora
applies_when:            # any condition holding means the overlay applies
  module_classes: [peft.tuners.lora.layer.LoraLayer]   # matched against each module's class hierarchy
  module_names: [lora_A, lora_B, lora_E, lora_embedding_A, lora_embedding_B, lora_magnitude_vector]
roles:                   # module pattern -> role; the first matching pattern wins
  lora_A: adapter:{key}   # the entry of the keyed container matched: here, the adapter name
  lora_B: adapter:{key}
  lora_E: adapter:{key}
  lora_embedding_A: adapter:{key}
  lora_embedding_B: adapter:{key}
  lora_magnitude_vector: adapter:{key}
```

A tensor under an overlay's module keeps the layer and component of the module it is attached to, so one overlay serves
every architecture. A role ending in `:{key}` takes the entry of the keyed container (`nn.ModuleDict`,
`nn.ParameterDict`) the pattern matches, so each named adapter has a role of its own (`adapter:default`); where the
matched module is not a keyed container, the qualifier is dropped (`adapter`). Overlays are documents of the same kind
as base maps, found the same way (registered in process, then the registries, as subject `overlay:<name>`); the seed
overlays cover each PEFT tuner family (`peft.lora`, `peft.ia3`, `peft.loha`, `peft.lokr`, `peft.oft`,
`peft.boft`, `peft.vera`, `peft.fourierft`). A spliced SAE or transcoder
(`latent:<name>`, or `artifact` when frozen), a block-sparse featurizer or a steering module (`intervention:<kind>`)
is an overlay in the same way: a new library is a published document, not a venngram release.

**The view.** `view(model)` (a `venngram.maps.MappedView`) applies **every map that applies**: the model's base map and
every known overlay whose `applies_when` holds, refusing two overlays that give one tensor different roles. To choose
instead, name the maps: `view(model, [base_map, overlay])`, or `view(model, overlay)` to keep the looked-up base map with
exactly that overlay. `roles=` sets tensors' roles over the overlays', by name or by address: `roles={"adapter:lora": "component:attn.* & leaf:lora_*"}` is resolved against the view's own structure (with `sets=` for an address book's named sets), so one declaration reads the same on every mapped architecture; a tensor two role addresses give different roles is refused unless a name entry settles it, and `role_address_case` checks that the roles match the names they expand to. A model held inside a module of a
framework's own (a wrapper carrying it under `model.`, with steering vectors or spliced dictionaries beside it) is
described at that submodule: `view(wrapper)` finds the one mapped descendant, or `view(wrapper, mount="model")` names
it. Names stay the wrapper's, and the wrapper's own tensors keep their roles with no layer or component.

A module the framework registers beside the model and splices into it with a hook (a latent model at
`latent_models.sae3`, a trainable intervention) nests under no module of the model, so no overlay can place it. Name
where each is attached: `view(wrapper, roles=..., attached={"latent_models.sae3": "model.transformer.h.3"})`. Its
tensors then take that module's stack, layer and component, exactly as if nested under it, and
`role:latent & layers:2:` selects the latent models spliced at layers 2 and above. The splice site is a fact of the run
rather than of the library defining the module, so the consumer supplies it and no published map carries it. An attached module has
no unit axis, and a key that is (or holds) part of the mapped model, or a target the base map does not place, is
refused. A placement says where a module is attached, not on which side (input or output) of it.

```python
from venngram import view
from venngram.maps import load_map, register

register(load_map("hybrid.yaml"))    # only for an architecture no registry indexes
register(load_map("my_adapter.yaml"))  # only for a library no registry indexes
v = view(model)
```

## Tunable views

`venngram.tuning` holds the tunable view protocol: the contract between the logical names a fine-tuning consumer uses
and a model's physical parameters, with a role for each tensor.
[Fine-Tuning Scheduler](https://github.com/speediedan/finetuning-scheduler) consumes it, and its schedules accept
addresses.

A view may assign roles itself (a view over spliced transcoders reports them as `artifact`, say), and a consumer
attaching modules of its own declares their roles cooperatively, with `BoundView.declare_roles` or
`resolve_view(model, roles=...)`. A declared role on a tensor the view does not assign is merged and selectable by
`role:`; one that differs from the view's own is a conflict, refused with the tensor and both roles, never resolved by
precedence. `ViewConformance` checks both, so every view implementation is held to the same rule.
