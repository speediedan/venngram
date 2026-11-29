# Sharing

- A directory of documents lists them in a **manifest** (`venngram.yaml`). Readers use only the manifest, never a path
  convention.
- A **document reference** `<store>:<ref>[@<revision>]:<path>[#<sha256>]` names one document anywhere: a local
  directory, a Hub model or dataset repository, or a Hub bucket. Without a pin it follows the latest snapshot.
- The **registry** is an index over many manifests (parquet, partitioned by kind and subject). Lookup takes the best
  verified map for an architecture and passes over documents of any schema other than the one the reader reads (newer
  ones, and older ones a registry keeps for older readers).

% Each figure is written twice, a light and a dark copy, and the theme shows one: edit both captions together.

```{figure} _static/diagrams/publishing-light.svg
:figclass: only-light
:width: 100%
:alt: An author publishes a directory and its manifest to a store; the registry crawls manifests into an index that serves the best verified, readable map; a reader fetches by exact reference; conformance loads every document and checks books against consumers' support records.

Publishing, finding and checking documents. A reference without a revision follows the latest snapshot. `@revision` pins
a commit and `#sha256` pins the content. Lookup takes the best verified map for an architecture and passes over
documents newer than the reader understands, so publishing a newer schema never breaks an older reader.
```

```{figure} _static/diagrams/publishing-dark.svg
:figclass: only-dark
:width: 100%
:alt: An author publishes a directory and its manifest to a store; the registry crawls manifests into an index that serves the best verified, readable map; a reader fetches by exact reference; conformance loads every document and checks books against consumers' support records.

Publishing, finding and checking documents. A reference without a revision follows the latest snapshot. `@revision` pins
a commit and `#sha256` pins the content. Lookup takes the best verified map for an architecture and passes over
documents newer than the reader understands, so publishing a newer schema never breaks an older reader.
```

## Manifests and stores

A directory of venngram documents (a Hub repository, a bucket prefix, a local folder) lists them in `venngram.yaml`:
each document's kind, path, schema version, sha256 and the files it needs (a book's sidecars, imports, graphs and
unit tables, and the weight patches its treatments name). A **document reference** names one document wherever it lives:
`<store>:<ref>[@<revision>]:<path>[#<sha256>]`, for example
`hub-model:speediedan/venngram-maps@3f1e...:maps/Qwen3ForCausalLM.yaml`.

```python
from venngram.store import load, publish

publish("hub-dataset", "me/my-sets", "./sets", documents=[("address_book", "books/chess.yaml")])
book = load("hub-dataset:me/my-sets:books/chess.yaml")
```

A reference without `@<revision>` or `#<sha256>` follows the latest published snapshot; `venngram.store.pin` returns
the exact reference it resolves to (a commit and the content hash), for records that must be reproducible. On the Hub
stores the ref may name a directory of a repository or bucket (`me/my-sets/qwen3`), each with its own manifest, so one
repository can hold many small manifests. Fetching reads the manifest first, at one revision, and refuses a path it does
not list or a file whose content differs from what the manifest or the reference cites. A book can import another book
by reference. The Hub stores use `huggingface_hub`; a new place to keep
documents is a new store (`venngram.store.register_store`).

`python -m venngram.conformance <store>:<ref>[@<revision>] [--support <record>]` checks a published directory the way a
reader meets it: every listed document is fetched at one revision and loaded by its kind, every book's sets are
checked against each support record's `tuning` section, and its treatments against its `treatments` section, or, for
ops on graph subsets, its `circuits` section. It exits non-zero when a document fails to load or a book asks for more
than a given record honours, so a format adapter's CI, or a scheduled job over published examples, can run it.

## The registry

How maps are found through the registry, how it is built and published, and how a lookup is pinned or made offline is
described with the maps themselves, in [Models](models.md#maps-base-and-overlay).
