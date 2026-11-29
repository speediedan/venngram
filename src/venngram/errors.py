# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
r"""
Errors
^^^^^^

Every error venngram raises is a :class:`VenngramError`, itself a ``ValueError``, so a consumer can translate them into
its own error types at one boundary.

A refusal is also a *value*: :class:`Refusal` says why something did not resolve and what would, so a consumer that
enumerates support can render it and a consumer that needs the result raises :class:`AddressUnresolvable` with it.

.. warning:: This is an experimental API and may change in a future release.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field


class VenngramError(ValueError):
    """The base of every error venngram raises."""


class RoleError(VenngramError):
    """Raised when a role or a role selector is invalid."""


class AddressError(VenngramError):
    """Raised when an address, an address book or a reference is malformed."""


class PinMismatchError(AddressError):
    """The loaded models differ from what an address book pins in its ``requires``.

    Attributes:
        entries: Each pin that differs, as its path in the book (``requires.base_model``,
            ``requires.latent_models.<name>.release.<key>``, ``requires.latent_models.<name>.frames.<frame>``).
    """

    def __init__(self, message: str, *, entries: tuple[str, ...]) -> None:
        super().__init__(message)
        self.entries = entries


class StoreError(VenngramError):
    """Raised when a manifest, a document reference or a store refuses: a malformed or unlisted document, a content
    hash that does not match, or a store that cannot provide what a reference names."""


class CacheMissError(StoreError):
    """Raised by a cache-only read (:func:`venngram.store.cache_only`) that needs something the local caches do not
    hold: a revision never resolved, a file never fetched, or a store that cannot read from a cache. It never means the
    document does not exist; fetch it once with network access, then read it cache-only."""


class NewerSchemaError(VenngramError):
    """Raised when a document's schema is newer than this venngram reads.

    It is distinct from a malformed document so that a reader serving documents from a shared registry can pass over
    one written for a newer venngram (with a warning) rather than fail; a malformed document of a schema it reads still
    fails by name.

    Attributes:
        kind: The document kind (``component_map``, ``rules``, ...).
        version: The document's ``schema_version``.
        newest: The newest schema of that kind this venngram reads.
    """

    def __init__(self, message: str, *, kind: str, version: int, newest: int) -> None:
        super().__init__(message)
        self.kind = kind
        self.version = version
        self.newest = newest


class NewerAddressSchemaError(NewerSchemaError, AddressError):
    """A :class:`NewerSchemaError` for an address book, a graph subset or a unit table, whose other refusals are
    :class:`AddressError`."""


#: The command that brings an older document to its kind's current schema.
_MIGRATE_COMMAND = "python -m venngram.migrate {source} --write"


class OlderSchemaError(VenngramError):
    """Raised when a document's schema is older than the one schema of its kind this venngram reads.

    A reader reads only its kind's current schema. A document written against an older one is refused as too old, by
    name, rather than read through a compatibility path; :mod:`venngram.migrate` is the one place that still
    understands older schemas, and rewrites such a document to the current one. Like :class:`NewerSchemaError`, it is
    distinct from a malformed document, so a reader serving documents from a shared registry can pass over one written
    for an older venngram and serve a current one instead.

    Args:
        source: Where the document came from, named in the message (and in the migrate command it suggests, when it
            is a file).
        kind: The document kind (``component_map``, ``address_book``, ...).
        version: The document's ``schema_version``.
        current: The one schema of that kind this venngram reads.
        label: How the message names the kind (``kind`` with spaces for underscores when not given).

    Attributes:
        source: Where the document came from.
        kind: The document kind.
        version: The document's ``schema_version``.
        current: The one schema of that kind this venngram reads.
    """

    def __init__(self, source: str, *, kind: str, version: int, current: int, label: str | None = None) -> None:
        what = label or kind.replace("_", " ")
        file = source if source.endswith((".yaml", ".yml", ".safetensors")) and " " not in source else "<file>"
        super().__init__(f"{source}: this {what} is schema {version}, older than the one {what} schema this venngram "
                         f"reads ({current}); bring it current with `{_MIGRATE_COMMAND.format(source=file)}`.")
        self.source = source
        self.kind = kind
        self.version = version
        self.current = current


class OlderAddressSchemaError(OlderSchemaError, AddressError):
    """An :class:`OlderSchemaError` for an address book or a unit set sidecar, whose other refusals are
    :class:`AddressError`."""


@dataclass(frozen=True)
class Refusal:
    """Why an address (or one of its fields) did not resolve, as a value.

    Attributes:
        reason: What failed, naming the field and the value.
        alternatives: What would resolve instead, when something would.
    """

    reason: str
    alternatives: tuple[str, ...] = field(default_factory=tuple)

    def __str__(self) -> str:
        if not self.alternatives:
            return self.reason
        return f"{self.reason} (alternatives: {', '.join(self.alternatives)})"


class AddressUnresolvable(VenngramError):
    """Raised when an address does not resolve, with every refusal that caused it.

    Args:
        address: The address, in its string form.
        refusals: Why it did not resolve.
    """

    def __init__(self, address: str, refusals: Sequence[Refusal]) -> None:
        self.address = address
        self.refusals = tuple(refusals)
        detail = "; ".join(str(r) for r in self.refusals)
        super().__init__(f"The address `{address}` does not resolve: {detail}")


__all__ = ["AddressError", "AddressUnresolvable", "CacheMissError", "NewerAddressSchemaError", "NewerSchemaError",
           "OlderAddressSchemaError", "OlderSchemaError", "PinMismatchError", "Refusal", "RoleError",
           "StoreError", "VenngramError"]
