<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/logo/venngram-mark-dark.svg">
  <img alt="venngram" src="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/logo/venngram-mark-light.svg" width="220">
</picture>
</p>

# venngram

<!-- citation:badge (the concept DOI badge, written by scripts/update_citation.py after the first release) -->

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24911374-007ec6.svg)](https://doi.org/10.5281/zenodo.24911374)

<h3>A set-algebraic protocol for model addressing</h3>

venngram is a cross-architecture, data-only way to share precisely which parts of a model you mean and what to do to
them.

An address can name:

- tensors and activation sites;
- units inside either: neurons, latent features, attention heads, featurizer blocks and subspaces.

Name a slice once and combine slices with set algebra (`&`, `|`, `-`). One address selects the same parts on every
mapped architecture. Share it as a versioned document that any tool can read and no tool owns. venngram declares,
validates and resolves. The tool that reads a document does the work.

**The name** joins *Venn*, for the set algebra (unions, intersections, differences, overlapping regions), and *engram*,
neuroscience's term for the physical trace of a memory or function in the brain. A venngram is a set-algebraic
specification of the neural traces it targets.

> **Status: experimental (0.x), and moving quickly.** Any 0.x minor release may change the Python API and the document
> schemas. Changes follow one published policy (`venngram.deprecation`): a name deprecated in `0.N` still works in
> `0.N`, with a `VenngramDeprecationWarning`, and is refused in `0.N+1`; set `VENNGRAM_STRICT=1` to turn those warnings
> into errors and find them early. Pin a compatible range (`venngram>=0.1,<0.2`) so a breaking release never reaches
> you unannounced. Every document carries its kind's schema version, and a reader reads only the current one: it
> refuses an older document as too old and a newer one as newer, by name, and `python -m venngram.migrate` brings an
> older document current ([Versions](https://venngram.readthedocs.io/en/latest/versions.html)). Design discussion:
> [finetuning-scheduler#153](https://github.com/speediedan/finetuning-scheduler/issues/153).

## Contents

The full documentation is at [venngram.readthedocs.io](https://venngram.readthedocs.io):

- [Overview](https://venngram.readthedocs.io/en/latest/overview.html): what venngram is, who uses it, its design
  commitments, and the levels you can learn it in
- [Addresses](https://venngram.readthedocs.io/en/latest/addresses.html): the fields, the set algebra, and what
  resolves where
- [Address books](https://venngram.readthedocs.io/en/latest/address-books.html): named sets, imports, model pins and
  large unit sets
- [Treatments](https://venngram.readthedocs.io/en/latest/treatments.html): what is done to a book's sets, as data
- [Findings and values](https://venngram.readthedocs.io/en/latest/findings.html): unit tables and graph subsets
- [Models: maps and views](https://venngram.readthedocs.io/en/latest/models.html): component maps, overlays,
  verification, the registry lookup and the tunable view
- [Sharing](https://venngram.readthedocs.io/en/latest/sharing.html): manifests, stores, document references and
  conformance
- [Consumers](https://venngram.readthedocs.io/en/latest/consumers.html): support records, map sources and formats
- [Document kinds](https://venngram.readthedocs.io/en/latest/documents.html): every document a reader meets, and how
  they nest
- [Versions](https://venngram.readthedocs.io/en/latest/versions.html): schema versions, compatibility, migration and
  deprecation
- [Concepts, grouped](https://venngram.readthedocs.io/en/latest/concepts.html) and the
  [API reference](https://venngram.readthedocs.io/en/latest/api.html)

## Installation

```bash
pip install "venngram>=0.1,<0.2"                                       # the release, from PyPI
pip install "venngram[hf] @ git+https://github.com/speediedan/venngram"   # main, with Transformers
```

venngram needs Python 3.11 or later and PyTorch. The `hf` extra adds Transformers, which map verification builds
models with.

## Usage

One set of documents is read by every tool, and each resolves the addresses through a view of the model:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/diagrams/one-book-every-tool-dark.svg">
  <img alt="One address book is read by every consumer; each resolves its addresses through a tunable view of the model." src="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/diagrams/one-book-every-tool-light.svg" width="760">
</picture>

**A model's view in one call.** `view(model)` composes the model's view from published data: the base map of its
architecture (found from the model's class) and the overlay map of each library whose modules it carries (PEFT's LoRA
layers, a spliced SAE or transcoder, a steering module). Neither the architecture nor the library needs code.

```python
from venngram import ParamSpace, select, view

v = view(model)   # a Qwen3, Llama, OPT, Gemma ... model, with or without PEFT LoRA adapters
space = ParamSpace([n for n, _ in model.named_parameters()], roles=v.roles(), structure=v.structure())
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/diagrams/address-resolution-dark.svg">
  <img alt="Each term of an address resolves through the structure provider, and set algebra combines the results." src="https://raw.githubusercontent.com/speediedan/venngram/main/docs/source/_static/diagrams/address-resolution-light.svg" width="760">
</picture>

**An address** names a slice by fields that intersect (`role`, `layers`, `component`, `units`, ...), and addresses
combine with set algebra. Every tensor now has a role (base, adapter, ...), a layer and an architecture-neutral
component, so one address means the same tensors on every mapped architecture:

```python
select("component:mlp.* & layers:-2: & leaf:weight", space)   # the MLP weights of the top two blocks
select("role:adapter & component:attn.*", space)             # every attention adapter
select("component:attn.q | component:attn.k", space)          # query and key projections, in every block
```

**An address book** gives addresses names in a versioned YAML document. It is data only, so loading one runs no code,
and it may also carry treatments (what to do to its sets) and the findings they read:

```yaml
schema_version: 14
name: llama-tuning-sets
portability: family   # or checkpoint: unit indices of one pinned model revision
applies_to: {architectures: [LlamaForCausalLM]}
sets:
  top:  {component: "mlp.*", layers: "-2:"}
  rest: {component: "mlp.*", exclude: "@top"}
```

```python
from venngram import AddressBook

book = AddressBook.from_file("llama.yaml")
select("@rest", space, book.sets())
```

[finetuning-scheduler](https://github.com/speediedan/finetuning-scheduler) schedules fine-tuning by address, and
[interpretune](https://github.com/interpretune/interpretune) applies treatments and analyses addressed units. Each says
what it honours in a support record, so a document asking for more is refused by name before anything runs.

## Agent skills

Agent skills, in the open skill format, live in `.agents/skills/` (mirrored in `.claude/skills/`):

- `venngram-addressing`: composing, resolving and debugging addresses and writing address books (its examples run in
  the test suite);
- `venngram-component-map`: finding, drafting and verifying an architecture's component map;
- `venngram-release`: for maintainers, releasing venngram with [RELEASING.md](https://github.com/speediedan/venngram/blob/main/RELEASING.md).

## Citing venngram

Zenodo archives every venngram release and gives it a DOI, with one concept DOI for all versions. `CITATION.cff` lists
them, and GitHub's "Cite this repository" builds a citation from it. Please cite:

<!-- citation:bibtex (the concept DOI is added by scripts/update_citation.py after the first release) -->
```bibtex
@software{dale_venngram,
    author    = {Dan Dale},
    title     = {{venngram}: A set-algebraic protocol for model addressing},
    year      = {2026},
    publisher = {Zenodo},
    doi       = {10.5281/zenodo.24911374},
    url       = {https://doi.org/10.5281/zenodo.24911374}
}
```

## License

Apache-2.0.
