# Versions and evolution

Published documents outlive the venngram that wrote them, so every document kind carries one integer
`schema_version`, and each reader accepts a window of them:

| Kind | Reads | Writes | Keys it does not know |
| --- | --- | --- | --- |
| component map | 1 to 7 | 6 for maps with `unit_block`, 7 for maps with `execution` | ignored when descriptive |
| overlay map | 4 to 5 | 5 | unknown `applies_when` conditions refused |
| rules | 2 | 2 | refused |
| address book | 1 to 13 | 1, 2 when a set uses `of`, 3 when a treatment has `weights`, 4 when one has `gradients` or a `readout`, 5 when the book names `graphs`, 6 when a set uses `axis`, 7 when a layer set uses a depth fraction, 8 when its `requires` pins `base_model` or `latent_models`, 9 when a set uses an element mask, 10 when a set is a path, 11 when a set selects whole heads, 12 when a set selects an execution pass, 13 when the book names `tables` | ignored at the top level |
| support record | 1 to 9 | 2, 5 when its tuning section declares `gradients`, 6 when its circuits section declares `subsets`, 7 when its tuning section declares `pins`, 9 when it has a `treatments` section, its circuits section declares `levels` or its tuning section declares `units: grad-mask` (the names schema 9 introduced; schemas 3, 4 and 8 added `of`, parameter targets and `routes` to the section schema 9 renamed) | refused; an unknown *section* is skipped with a warning |
| graph subset | 1 | 1 | refused |
| unit table | 1 | 1 | refused |
| verification record | 1 | 1 | ignored |
| op declarations (`op_specs`) | 1 to 3 | 1, 2 when a declaration names a parameter target or a `delta` operand, or 3 when one names a path target or a parameter's `choices` | refused |
| weight patch | 1 | 1 | refused |
| manifest (`venngram.yaml`) | 1 | 1 | refused in a document entry |
| registry index header | 1 | 1 | |

**A schema version is a feature level.** Each version adds one capability (an address book's 2 adds `of`, its 13
`tables`), and a writer stamps the lowest version its content needs, as the Writes column says, never the newest. So
an older reader still reads every document that uses none of the newer features, and the numbers can grow with the
protocol without stranding the documents already published. `AddressBook.needed_schema(mapping)` gives the lowest
version a book needs, for a tool that writes books; a support record's `to_mapping` already writes the lowest.

**What bumps a version.** A key a reader may ignore without misreading the document (a description, an annotation)
never does, where the kind ignores unknown keys. A key that changes what a document selects or how a row resolves
always does, since a reader that skipped it would resolve the wrong thing silently. Where a kind refuses unknown keys,
any new key bumps it.

**Too new, too old, malformed.** Each is refused by name, with its own message. A document newer than the reader is a
`venngram.NewerSchemaError` (a `ValueError`; for books, graph subsets and unit tables also an `AddressError`), so code that serves
documents from shared places can tell it apart from a broken one. Registry lookups do exactly that: a registry may hold
documents written for a newer venngram, and a lookup passes over them with a warning and serves the best one it reads,
while a malformed document of a schema it reads still fails. Each index row records its document's schema, so a newer
one is passed over without being fetched.

**Compatibility in 0.1.** Committed: each kind's schema window above (a 0.1 reader reads every document its window
covers and refuses a newer one as newer), the address grammar's string and mapping forms, and support-record checking
(a consumer's refusals are reported by name before anything runs). Experimental: the rest of the Python API, as the
warning on every module says; it may change in any 0.x release. A consumer pins a compatible-release range
(`venngram>=0.1,<0.2`), declares what it honours in its own support record, and checks published documents with
`python -m venngram.conformance`.

**The public API.** A name is public when it is in its module's `__all__`; every module has one, and anything else
(a leading underscore, a helper a module imports) is internal and may change without notice. A public name is
removed only through the deprecation cycle below, and after 0.1.0 a renamed module keeps a warning alias for one minor
version. Every error venngram raises derives from `venngram.errors.VenngramError` (a `ValueError`), so `except
VenngramError` catches them all; `venngram.tuning.Unresolvable` is also an `AddressUnresolvable`, the same outcome
seen through a view.

**Migration.** `python -m venngram.migrate <document> [--write]` rewrites a document to its kind's current schema and
reads the result back, and a golden fixture of every published schema (`tests/schemas/`) keeps today's readers honest.

**Deprecation.** One cycle for a document schema, an API name or a vocabulary name (`venngram.deprecation`): a name
deprecated in `0.N` warns (a `VenngramDeprecationWarning`) through `0.N` and is refused in `0.N+1`, by name and with
its replacement; from 1.0 it warns for one full minor version. `VENNGRAM_STRICT=1`, or `with
venngram.deprecation.strict():`, turns every such warning into an error.

**Extension points.** What a new architecture or tool brings is registered or declared as data: treatment ops
(`register_op`, or published as an `op_specs` document), value transforms (`register_transform`, with a stated meaning and conformance vectors), map sources
and formats (entry points), stores, document loaders and book import schemes, support-record extension sections, a
map's own component kinds and block stacks, rule sets, and the statistics, activation points and resolvers a consumer
names. The address grammar's own vocabularies (fields, targets, `of`, token scopes, value sources, composition rules,
operand kinds, portability, structure levels, role kinds and unit-set forms) stay closed on purpose: every consumer
must read them the same way, so an unknown one is refused by name, and adding one is a schema change.
