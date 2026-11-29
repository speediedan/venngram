# Address books

An address book gives addresses names, so a selection is shared as one document. It may also carry
[treatments](treatments.md) (what is done to its sets) and the [findings and values](findings.md) they read.

Named sets live in versioned YAML documents. They are data only, so loading one runs no code.

```yaml
schema_version: 1
name: qwen3-tuning-sets
portability: family   # or checkpoint: unit indices of one pinned model revision
applies_to: {architectures: [Qwen3ForCausalLM]}
imports: {base: ./common.yaml}
sets:
  top:  {role: adapter, layers: "-4:"}
  rest: {role: adapter, exclude: "@top"}
```

```python
from venngram import AddressBook, select

book = AddressBook.from_file("qwen3.yaml")
select("@rest", space, book.sets())
```

A book that names latent models means the same thing only on the base model and the dictionaries it was written
against, so its `requires` pins them (schema 8): the base model's `id` and `revision`, each latent model's dictionary
`release` (compared key by key: `{sae_lens: <release>, id: <id>}`, or `{hub: <repository>, revision: <revision>}`) and,
where a frame is declared, the exact version of each frame its units are read in:

```yaml
requires:
  base_model: {id: google/gemma-2-2b, revision: c5ebcd4}
  latent_models:
    sae:
      release: {sae_lens: gemma-scope-2b-pt-res, id: layer_12/width_16k/average_l0_82}
      frames: {weekday: "3"}
```

The consumer reports what it loaded, in the same form, and the book is refused with every entry that differs named
(`PinMismatchError.entries`):

```python
book.check_pins(base_model={"id": "google/gemma-2-2b", "revision": "c5ebcd4"},
                latent_models={"sae": {"release": {...}, "frames": {"weekday": "3"}}})
```

## Large unit sets

A `units` value may name a sidecar instead of listing indices:
`units: {file: units.safetensors, key: L15, sha256: ...}`, flat or per layer. A sidecar is a safetensors file holding a
sorted index array or a packed bitmask per set, read with the standard library (no `torch`, no pickle). A changed file,
or a set written for another axis width, is refused. `venngram.units.units_value` keeps small sets inline and writes
large ones to a sidecar. A sidecar may also hold an **element mask** (`venngram.units.ElementMask`, sidecar schema 2): a
packed bit per element of one tensor of a recorded shape, named on a tensor's gradient as
`units: {elements: {file, key, sha256}}` and refused on a tensor of another shape. It keeps individual weights (a sparse
fine-tuning or lottery-ticket mask), so only a `checkpoint` book carries one.

A book's `treatments`, `graphs` and `tables` sections are on their own pages: [Treatments](treatments.md) and
[Findings and values](findings.md). [Document kinds](documents.md) shows the whole book at once.
