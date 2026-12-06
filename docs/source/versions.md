# Versions and evolution

Published documents outlive the venngram that wrote them, so every document kind carries one integer
`schema_version`. These are the current versions. A reader reads only its kind's current version, and a writer always
stamps it:

| kind | schema version |
| --- | --- |
| address book (`address_book`) | 14 |
| unit set sidecar (`units`) | 2 |
| unit table (`unit_table`) and its rows sidecar (`unit_table_rows`) | 1 |
| graph subset (`graph_subset`) and its table sidecar (`graph_table`) | 1 |
| weight patch (`weight_patch`) | 1 |
| component map (`component_map`) | 7 |
| overlay map (`component_map` with `overlay:`) | 5 |
| rules (`rules`) | 2 |
| verification record (`verification_record`) | 1 |
| support record (`support_record`) | 10 |
| op declarations (`op_specs`) | 4 |
| registry index header (`index`) | 1 |
| manifest (`venngram.yaml`) | 1 |

**Too old, too new, malformed.** Each is refused by name, with its own message. A document older than the current
version is a `venngram.OlderSchemaError` naming the document, its kind, the version found, the current version and the
command that brings it current (`python -m venngram.migrate <file> --write`). A document newer than the reader is a
`venngram.NewerSchemaError`. Both are `ValueError`s (for address books, graph subsets, unit tables and unit set
sidecars, also `AddressError`s), so code that serves documents from shared places can tell them apart from a broken
one. Registry lookups do exactly that: a registry may hold documents written for a newer venngram, and keep older ones
for the venngrams that still read them, so a lookup passes over every row of another schema and serves the best one at
its own. It warns once for each newer document and passes over an older one quietly. When nothing at its own schema
serves an architecture, the lookup fails by name and says which older schemas it passed over. A malformed document of
the schema it reads still fails. Each index row records its document's schema, so a document of another schema is
passed over without being fetched.

**What bumps a version.** A key a reader may ignore without misreading the document (a description, an annotation)
never does, where the kind ignores unknown keys. A key that changes what a document selects or how a row resolves
always does, since a reader that skipped it would resolve the wrong thing silently. Where a kind refuses unknown keys,
any new key bumps it.

**Compatibility in 0.1.** Committed: each kind's schema version above (a 0.1 reader reads it, refuses an older one as
too old and a newer one as newer), the address grammar's string and mapping forms, and support-record checking (a consumer's refusals are
reported by name before anything runs). Experimental: the rest of the Python API, as the warning on every module
says; it may change in any 0.x release. A consumer pins a compatible-release range (`venngram>=0.1,<0.2`), declares
what it honours in its own support record, and checks published documents with `python -m venngram.conformance`.

**The public API.** A name is public when it is in its module's `__all__`; every module has one, and anything else
(a leading underscore, a helper a module imports) is internal and may change without notice. A public name is
removed only through the deprecation cycle below, and after 0.1.0 a renamed module keeps a warning alias for one minor
version. Every error venngram raises derives from `venngram.errors.VenngramError` (a `ValueError`), so `except
VenngramError` catches them all; `venngram.tuning.Unresolvable` is also an `AddressUnresolvable`, the same outcome
seen through a view.

**Migration.** `python -m venngram.migrate <document> [--write]` rewrites a document to its kind's current schema and
reads the result back with the kind's reader. It is the one place that still understands the older schemas a
pre-release venngram wrote, so it is how such a document is brought current; no reader accepts one. A unit set
sidecar (`.safetensors`) migrates the same way, and an address book migrated with `--write` rewrites the older
sidecars it cites and cites their new sha256.

**Deprecation.** One cycle for an API name or a vocabulary name (`venngram.deprecation`): a name
deprecated in `0.N` warns (a `VenngramDeprecationWarning`) through `0.N` and is refused in `0.N+1`, by name and with
its replacement; from 1.0 it warns for one full minor version. `VENNGRAM_STRICT=1`, or `with
venngram.deprecation.strict():`, turns every such warning into an error.

**Extension points.** What a new architecture or tool brings is registered or declared as data: treatment ops
(`register_op`, or published as an `op_specs` document), value transforms (`register_transform`, with a stated meaning
and conformance vectors), map sources and formats (entry points), stores, document loaders and book import schemes,
support-record extension sections, a map's own component kinds and block stacks, rule sets, and the statistics,
activation points and resolvers a consumer names. The address grammar's own vocabularies (fields, targets, `of`, token
scopes, value sources, composition rules, operand kinds, portability, structure levels, role kinds and unit-set forms)
stay closed on purpose: every consumer must read them the same way, so an unknown one is refused by name, and adding
one is a schema change.
