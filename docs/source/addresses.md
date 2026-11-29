# Addresses

An address names a slice of a model: tensors, activation sites, or units inside either.

- **Fields intersect** in one mapping: `role`, `name` (the only regex), `module`, `layers` (slices, depth fractions such
  as `0.25d:0.75d`), `stack`, `component` (needs a map), `point` (makes it an activation site), `passes`, `features`
  (a latent space), `subspace`, `space`, `leaf`, `units` (coordinates, `{heads: [...]}`, or an element mask), `of`
  (`value` or `grad`), `axis`.
- **Algebra**: `&` intersects, `-` subtracts, `|` unites, and `@set` references another named set. The mapping form has
  `any`, `all`, `exclude`, `optional` and `expect: N`.
- **Paths** (`path: [...]`) name gradient routes between ordered waypoints. A consumer's route resolver places them.
- **Resolution** goes through providers only. A **structure provider** places each tensor at a stack, layer and
  component: the physical default finds any model's block list, and a component map adds components
  ([Models](models.md) covers how maps are written, generated, verified, registered and shared). Site and latent
  resolvers belong to the consumer.
- **Roles** say what a tensor *is*: `base`, `adapter[:name]`, `intervention[:name]`, `latent:<name>`, `fitted` or
  `artifact`. An address says *which* tensors.

% Each figure is written twice, a light and a dark copy, and the theme shows one: edit both captions together.

```{figure} _static/diagrams/address-resolution-light.svg
:figclass: only-light
:width: 100%
:alt: Each term of an address resolves to a set of tensors through the structure provider, and the set algebra combines those sets into the selected tensors with their roles.

Resolution is the only step that knows an architecture, and it learns it only from a provider. A term with `point` makes
the target an activation site, and `units` selects coordinates along a tensor's or site's unit axis. `of: grad` says to
act on gradients without changing what is selected.
```

```{figure} _static/diagrams/address-resolution-dark.svg
:figclass: only-dark
:width: 100%
:alt: Each term of an address resolves to a set of tensors through the structure provider, and the set algebra combines those sets into the selected tensors with their roles.

Resolution is the only step that knows an architecture, and it learns it only from a provider. A term with `point` makes
the target an activation site, and `units` selects coordinates along a tensor's or site's unit axis. `of: grad` says to
act on gradients without changing what is selected.
```

## Fields and the string form

An address is a record whose fields intersect:

| field | selects | example |
| --- | --- | --- |
| `role` | tensors by lifecycle role | `adapter`, `adapter:top` |
| `layers` | blocks: an index, a list, a half-open slice (negatives count from the depth), `odd`, `even`; an index or slice end may be a fraction of the depth, `<decimal>d`, resolved to the floor of that share of it, so `0.25d:0.75d` is blocks 7 to 20 of 28 and 4 to 11 of 16 (unit sets refuse it) | `-4:`, `8:-4`, `0.25d:0.75d` |
| `module` | tensors under modules whose path ends with the pattern, on whole segments | `q_proj` |
| `name` | tensor names by regex (`re.fullmatch`) | `"model\.layers\.2[4-7]\..*"` |
| `leaf` | tensor-name suffixes | `lora_A.weight` |
| `component`, `stack` | architecture-neutral components and block stacks (needs a vocabulary provider) | `attn.q` |
| `point` | an activation site | `resid_post` |
| `passes` | the one-based execution pass of an activation point | `2` |
| `features`, `subspace`, `space` | latent feature spaces, named bases, and maps a site is read through | `sae`, `jlens` |
| `units` | indices along a target's unit axis, or whole attention heads (`{heads: [2, 5]}`); on a tensor's gradient, an element mask can select individual elements (`{elements: {file, key, sha256}}`, checkpoint books only) | `[431, 1007]` |
| `of` | what the consumer acts on: `value` (default) or `grad`, the gradient of what the rest selects; it never filters, and with `units` on tensors it is a gradient mask over each tensor's first axis (a union's disjuncts may differ on it, giving a value part and a gradient part that `split_of` separates). Masks combine exactly as their sets do: a union unites them, an intersection intersects them and a difference subtracts them, along one dimension or element by element; masks along two dimensions are refused | `grad` |
| `axis` | which dimension of a tensor's gradient its `units` index: `unit` (the component's unit axis, from the map's measured layout, so one address selects an MLP's neurons on a linear and on a transposed weight alike) or a physical dimension; resolved by `gradient_selections`, which `gradient_masks`, a first-axis mask, refuses rather than drop | `unit`, `1` |
| `path` | the routes a gradient takes between ordered waypoints, each an address (optionally with a graph-subset `anchor` for its token positions) or a graph subset's nodes (`{graph, nodes}`); mapping form only, its own target kind; paths unite, other algebra over them is refused; a treatment's `gradients` section acts on it with `stop` or `route`, whose `reduce` (`each`, `sum`, `mean`) says how parallel routes combine; a consumer's route resolver places it (`venngram.paths`; a graph waypoint makes a checkpoint book) | `{path: [{component: embed}, "@heads", {component: unembed}]}` |

The string form writes each field as `<field>:<value>`:

- `&` intersects, `-` subtracts and `|` unites;
- `@<set>` references a named set;
- operators are delimited by spaces.

```python
from venngram import ParamSpace, select
from venngram.physical import PhysicalStructure

model = ...  # any torch.nn.Module with a block list
roles = {n: "adapter" for n, _ in model.named_parameters() if "lora_" in n}
space = ParamSpace([n for n, _ in model.named_parameters()], roles=roles, structure=PhysicalStructure(model))

select("role:adapter & layers:-4:", space)          # the adapters of the top four blocks
select("role:adapter & module:q_proj", space)       # every q_proj adapter (overlapping the above)
select("role:adapter - layers:-4:", space)          # the rest
```

## What resolves where

The grammar, the algebra and the book schema know no model library or interpretability package. Knowledge of an
architecture or a backend enters only through providers:

- **`PhysicalStructure`** (included) finds any PyTorch model's block list, so `layers` works everywhere.
- **Vocabulary-backed structure providers** add architecture-neutral components: `venngram.maps` builds one from a
  per-architecture component map ([Models](models.md)).
- **Site and latent resolvers** turn `point`, `features` and `subspace` addresses into hooks and loaded latent models
  per backend.

[interpretune](https://github.com/interpretune/interpretune) supplies both of the last two.
