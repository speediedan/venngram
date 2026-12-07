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
Addresses
^^^^^^^^^

An **address** selects a slice of a model: tensors (for tuning), activation sites (for steering and capture), or units
inside either (neurons, latent features, featurizer blocks, subspaces). Its canonical form is a mapping whose fields
intersect; its string form is shorthand for the same record:

=========  ======================================================================  ===============================
field      value                                                                   example
=========  ======================================================================  ===============================
role       a role selector (:mod:`venngram.roles`)                                 ``adapter``, ``adapter:top``
name       a regex over tensor names, matched in full (the only regex field)       ``"model\.layers\.2[4-7]\..*"``
module     a module path pattern, matched on whole segments; ``*`` is one          ``q_proj``, ``self_attn.q_proj``
           segment, ``**`` any number; a tensor matches when it is under a
           matching module
layers     an index, a list, a half-open slice (negative indices count from the    ``-4:``, ``8:-4``, ``[3, 7]``,
           depth), ``odd`` or ``even``; an index or slice end may be a fraction    ``0.25d:0.75d``
           of the depth (``0.25d``: the floor of a quarter of it)
stack      a block stack name (the primary stack when unset)                       ``vision``
component  an architecture-neutral component (needs a vocabulary provider)         ``attn.q``, ``mlp.*``
point      an activation point: makes the target a site                            ``resid_post``
passes     the one-based execution pass of an activation point                     ``2``
features   a latent model or an external feature id: makes the target its          ``sae``
           feature space
subspace   a named basis at a site: makes the target a subspace                    ``entailment_dir``
space      a registered linear map the site is read through                        ``jlens``
leaf       a tensor-name suffix, matched on whole segments                         ``weight``, ``lora_A.*``
units      an index set along the target's unit axis: a list, a slice, or per      ``[431, 1007]``
           layer
of         what the consumer acts on: ``value`` (the default) or ``grad``, the     ``grad``
           gradient of what the rest of the address selects
axis       the dimension of a tensor's gradient its ``units`` index: ``unit``      ``unit``, ``1``
           (the component's unit axis, from the map's layout) or a physical
           dimension; unset, a gradient mask runs along the first dimension
=========  ======================================================================  ===============================

The string form:

- a term is ``<field>:<value>``, or a reference ``@<set>`` (``@<import>.<set>``) to a named set of an
  :class:`~venngram.book.AddressBook`;
- ``&`` intersects, ``-`` subtracts and ``|`` unites; ``&`` binds tighter than ``-``, which binds tighter than ``|``;
  parentheses group; operators are delimited by whitespace, so values keep their own ``-`` and ``:``;
- a ``name`` value is quoted (``name:"layers\.2[4-7]\."``); list and mapping values are bracketed.

In the mapping form, the fields of one mapping intersect, ``any: [...]`` unites, ``all: [...]`` intersects,
``exclude: ...`` subtracts, ``optional: true`` allows an empty match and ``expect: N`` requires exactly ``N`` members.

``of`` does not filter: an address selects the same tensors or sites with it as without, and ``of: grad`` says that
the consumer acts on their gradients (a tensor's gradient, or the gradient with respect to the activation at a site).
It composes like any field (``(@top - @top_q) & of:grad``), and terms that do not state it follow those that do. A
union's disjuncts may differ on it, each stating its own: the set then has a value part and a gradient part, which
:func:`venngram.resolve.split_of` separates (``(@whole & of:value) | (@rows & of:grad)``). An intersection or a
difference whose terms disagree on it is refused when it is resolved, since it has no one thing to act on.
``units`` on tensors under ``of: grad`` is a gradient mask over each tensor's first axis
(:func:`venngram.resolve.gradient_masks`), taken from each disjunct of a union and united per tensor.

A **path** (``path: [...]``, mapping form only) names the routes a gradient takes between ordered **waypoints**: each
an address (optionally with an ``anchor`` placing its token positions, :class:`venngram.graphs.Anchor`) or a selection
of a graph subset's nodes (``{graph: <name>, nodes: [...]}``). Every route between consecutive waypoints is part of the
path, parallel routes included; what is done along it, and how parallel routes combine, is the treatment op's
(:mod:`venngram.paths`). Paths unite; an intersection or a difference of paths is refused when it is resolved.

.. code-block:: yaml

    path:
      - {component: embed, anchor: {kind: token_match, token_ids: [5, 9]}}
      - {component: "attn.*", layers: "0.5d:0.75d"}
      - {graph: reasoning, nodes: [f0, f3]}

>>> parse("role:adapter & layers:-4:")
Term(role='adapter', layers=LayerSet('-4:'))
>>> to_string(parse({"role": "adapter", "exclude": "@top"}))
'role:adapter - @top'
>>> is_address("model.layers.0.weight"), is_address("(q|k)_proj"), is_address("(role:adapter | @top)")
(False, False, True)

.. warning:: This is an experimental API and may change in a future release.
"""
import ast
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from fractions import Fraction
from typing import Any, Union

from venngram.errors import AddressError
from venngram.graphs import Anchor
from venngram.roles import parse_selector
from venngram.units import ElementMask, SidecarRef

FIELDS = ("role", "name", "module", "layers", "stack", "component", "point", "passes", "features", "subspace", "space",
          "leaf", "units", "of", "axis")
#: What an address's consumer acts on (the ``of`` field).
OF = ("value", "grad")
COMBINATORS = ("any", "all", "exclude")
MODIFIERS = ("optional", "expect")
TARGETS = ("param", "site", "feature", "subspace")
_PREFIX = re.compile(r"^(%s):" % "|".join(FIELDS))
_SET_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*(\.[A-Za-z_][A-Za-z0-9_-]*)*")
#: A ``{...}`` value nested up to three deep: a per-layer unit set, a sidecar reference, and a per-layer element mask
#: (``{12: {elements: {file: ..., key: ..., sha256: ...}}}``).
_BRACES = r"\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\}"
_TOKEN = re.compile(
    r"\s*(?:(?P<op>[&|()]|-(?=\s))|(?P<ref>@[A-Za-z_][A-Za-z0-9_.-]*)"
    r"|(?P<term>(?:%s):(?:\"(?:[^\"\\]|\\.)*\"|\[[^\]]*\]|%s|[^\s&|()]+)))" % ("|".join(FIELDS), _BRACES))
_PRECEDENCE = {"|": 1, "-": 2, "&": 3}
_SLICE = re.compile(r"^(-?\d+)?:(-?\d+)?$")
#: A fraction of a stack's depth: a decimal in [0, 1] with the suffix ``d`` (``0.25d``, ``1d``).
_DEPTH = r"(?:0|1)?(?:\.\d+)?d"
_DEPTH_ITEM = re.compile(rf"^(?:-?\d+|{_DEPTH})$")
_DEPTH_SLICE = re.compile(rf"^(-?\d+|{_DEPTH})?:(-?\d+|{_DEPTH})?$")


def _literal(raw: str, what: str) -> Any:
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError) as err:
        raise AddressError(f"Cannot read the {what} value {raw!r}: {err}.") from err


def _slice_of(text: str) -> tuple[int | None, int | None] | None:
    m = _SLICE.match(text.strip())
    if not m:
        return None
    return (int(m.group(1)) if m.group(1) else None, int(m.group(2)) if m.group(2) else None)


@dataclass(frozen=True)
class DepthFraction:
    """A position given as a fraction of a stack's depth (``0.25d``), resolved to ``floor(fraction * depth)``."""

    fraction: Fraction
    spec: str

    @classmethod
    def parse(cls, text: str) -> "DepthFraction":
        body = text[:-1]
        if not body or body == "." or not re.fullmatch(_DEPTH, text):
            raise AddressError(f"`{text}` is not a fraction of the depth: write a decimal in [0, 1] with the suffix "
                               "`d` (`0.25d`, `1d`).")
        value = Fraction(body if not body.startswith(".") else f"0{body}")
        if value > 1:
            raise AddressError(f"`{text}` is more than the whole depth: a depth fraction lies in [0, 1].")
        return cls(value, text)

    def at(self, depth: int) -> int:
        return math.floor(self.fraction * depth)

    def __str__(self) -> str:
        return self.spec


def _position(text: str) -> "int | DepthFraction":
    return DepthFraction.parse(text) if text.endswith("d") else int(text)


@dataclass(frozen=True)
class LayerSet:
    """A set of block indices: explicit indices, a half-open slice, or a parity.

    Negative indices and slice ends count from the stack's depth, so ``-4:`` is the top four blocks of any model. An
    index or a slice end may instead be a fraction of the depth, ``<decimal>d``, resolved to the floor of that fraction
    of it, so ``0.25d:0.75d`` is the same middle band on any depth (blocks 7 to 20 of 28, 4 to 11 of 16).

    >>> LayerSet.parse("8:-4").select(28)
    (8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)
    >>> LayerSet.parse([3, -1]).select(12), LayerSet.parse("odd").select(6)
    ((3, 11), (1, 3, 5))
    >>> LayerSet.parse("0.25d:0.75d").select(16), LayerSet.parse("0.5d").select(28)
    ((4, 5, 6, 7, 8, 9, 10, 11), (14,))
    """

    spec: str
    indices: tuple[int, ...] | None = None
    bounds: tuple[int | None, int | None] | None = None
    parity: str | None = None
    relative: tuple[Any, ...] | None = None
    """A list or a slice with a depth fraction (:class:`DepthFraction`), resolved when the depth is known: a slice is
    ``("slice", start, stop)``, a list ``("list", item, ...)``. ``indices`` and ``bounds`` are then ``None``."""

    @property
    def depth_relative(self) -> bool:
        """Whether a position is a fraction of the depth."""
        return self.relative is not None

    def __repr__(self) -> str:
        return f"LayerSet({self.spec!r})"

    @classmethod
    def parse(cls, raw: Any) -> "LayerSet":
        """Read a layer set from an int, a list of ints, or a string (``13``, ``[3, 7]``, ``-4:``, ``odd``).

        Raises:
            AddressError: If ``raw`` is none of these.
        """
        if isinstance(raw, LayerSet):
            return raw
        if isinstance(raw, bool):
            raise AddressError(f"A layer set cannot be a boolean, got {raw!r}.")
        if isinstance(raw, int):
            return cls(spec=str(raw), indices=(raw,))
        if isinstance(raw, (list, tuple)):
            if raw and any(isinstance(i, str) for i in raw) and all(
                    (isinstance(i, str) and _DEPTH_ITEM.match(i.strip()))
                    or (isinstance(i, int) and not isinstance(i, bool)) for i in raw):
                items = tuple(_position(i.strip()) if isinstance(i, str) else i for i in raw)
                return cls(spec=f"[{', '.join(str(i) for i in items)}]", relative=("list", *items))
            if not raw or not all(isinstance(i, int) and not isinstance(i, bool) for i in raw):
                raise AddressError(f"A layer list must be a non-empty list of integers or depth fractions (`0.5d`), "
                                   f"got {raw!r}.")
            return cls(spec=f"[{', '.join(str(i) for i in raw)}]", indices=tuple(raw))
        if not isinstance(raw, str):
            raise AddressError(f"A layer set is an index, a list, a slice or a parity, got {raw!r}.")
        text = raw.strip()
        if text in ("odd", "even"):
            return cls(spec=text, parity=text)
        if text.startswith("[") and "d" in text:
            return cls.parse([item.strip() for item in text.strip("[]").split(",")])
        if text.startswith("["):
            return cls.parse(_literal(text, "layers"))
        if re.fullmatch(r"-?\d+", text):
            return cls.parse(int(text))
        if text.endswith("d") and ":" not in text:
            return cls(spec=text, relative=("list", DepthFraction.parse(text)))
        depth_slice = _DEPTH_SLICE.match(text)
        if depth_slice and "d" in text:
            start, stop = (_position(g) if g else None for g in depth_slice.groups())
            return cls(spec=text, relative=("slice", start, stop))
        bounds = _slice_of(text)
        if bounds is None:
            raise AddressError(
                f"Cannot read the layer set {raw!r}: use an index (`13`), a list (`[3, 7]`), a half-open slice (`-4:`,"
                " `8:-4`), a parity (`odd`, `even`) or a fraction of the depth (`0.5d`, `0.25d:0.75d`). A dash range "
                "(`4-11`) is not a layer set: slices are half-open.")
        return cls(spec=text, bounds=bounds)

    def select(self, depth: int) -> tuple[int, ...]:
        """The selected block indices of a stack ``depth`` blocks deep, ascending.

        Raises:
            AddressError: If an explicit index lies outside the stack.
        """
        return self._select(depth, "Layer {i} is outside a stack of {n} blocks.")

    def _select(self, depth: int, outside: str) -> tuple[int, ...]:
        """:meth:`select`, with the message for an index outside the axis (a unit set keeps its indices here too)."""
        if self.parity is not None:
            return tuple(i for i in range(depth) if i % 2 == (1 if self.parity == "odd" else 0))
        resolve = (lambda p: p.at(depth) if isinstance(p, DepthFraction) else p)
        if self.relative is not None and self.relative[0] == "slice":
            return tuple(range(depth)[slice(*(None if p is None else resolve(p) for p in self.relative[1:]))])
        if self.bounds is not None:
            return tuple(range(depth)[slice(*self.bounds)])
        items = [resolve(p) for p in self.relative[1:]] if self.relative is not None else self.indices or ()
        out = set()
        for i in items:
            if not -depth <= i < depth:
                raise AddressError(outside.format(i=i, n=depth))
            out.add(i % depth)
        return tuple(sorted(out))


@dataclass(frozen=True)
class UnitSet:
    """Indices along a target's unit axis: a list or a slice, for every selected layer or per layer. A large set may
    instead name a sidecar file (``{file, key, sha256}``, :mod:`venngram.units`), alone or as one layer's value.
    ``{heads: [2, 5]}`` selects whole attention heads along the same unit axis, using the row's ``unit_block``.

    An **element mask** (``{elements: {file, key, sha256}}``, alone or per layer) keeps individual elements of a tensor
    of one exact shape instead of indices along an axis (:class:`venngram.units.ElementMask`); only a tensor's gradient
    takes one (``of: grad``, resolved by :func:`venngram.resolve.gradient_selections`).

    >>> UnitSet.parse("[431, 1007]").for_layer(12, 4096)
    (431, 1007)
    >>> UnitSet.parse({12: [431], 14: "8:10"}).for_layer(14, 4096)
    (8, 9)
    """

    spec: str
    flat: LayerSet | None = None
    per_layer: tuple[tuple[int, LayerSet], ...] | None = None
    sidecars: tuple[tuple[int | None, SidecarRef, int], ...] = ()
    """The sidecar references this set was read from: (layer, or ``None`` for every layer; reference; axis length)."""
    element_masks: tuple[tuple[int | None, SidecarRef, ElementMask], ...] = ()
    """For an element mask: (layer, or ``None`` for every layer; reference; mask)."""
    heads: LayerSet | None = None
    """Whole attention heads, expanded using the target row's recorded block size."""

    def __repr__(self) -> str:
        return f"UnitSet({self.spec!r})"

    @classmethod
    def parse(cls, raw: Any) -> "UnitSet":
        """Read a unit set from a list, a slice string, or a mapping from layer to either.

        Raises:
            AddressError: If ``raw`` is none of these.
        """
        if isinstance(raw, UnitSet):
            return raw
        if isinstance(raw, str) and raw.strip().startswith("{"):
            text = raw.strip()
            head_set = re.fullmatch(r"\{\s*heads\s*:\s*(.+)\}", text)
            raw = {"heads": head_set[1]} if head_set else _literal(text, "units")
        if isinstance(raw, Mapping) and "heads" in raw:
            if set(raw) != {"heads"}:
                raise AddressError(f"A head selection is `units: {{heads: [2, 5]}}`, got {dict(raw)!r}.")
            heads = cls._indices(raw["heads"])
            return cls(spec=f"{{heads: {heads.spec}}}", heads=heads)
        if isinstance(raw, Mapping) and "file" in raw:  # one sidecar set for every selected layer
            ref, indices, axis = cls._sidecar(raw)
            return cls(spec=repr(ref.mapping()), flat=indices, sidecars=((None, ref, axis),))
        if isinstance(raw, Mapping) and "elements" in raw:  # one element mask for every selected layer
            ref, mask = cls._elements(raw)
            return cls(spec=repr({"elements": ref.mapping()}), element_masks=((None, ref, mask),))
        if isinstance(raw, Mapping):
            if not raw:
                raise AddressError("A per-layer unit set must name at least one layer.")
            per, sidecars, specs, masks = [], [], [], []
            for layer, units in raw.items():
                if not isinstance(layer, int) or isinstance(layer, bool):
                    raise AddressError(f"A per-layer unit set is keyed by layer index, got {layer!r}.")
                if isinstance(units, Mapping) and "elements" in units:
                    ref, mask = cls._elements(units)
                    masks.append((layer, ref, mask))
                    specs.append(f"{layer}: {{'elements': {ref.mapping()!r}}}")
                    continue
                if isinstance(units, Mapping):
                    ref, indices, axis = cls._sidecar(units)
                    sidecars.append((layer, ref, axis))
                    specs.append(f"{layer}: {ref.mapping()!r}")
                else:
                    indices = cls._indices(units)
                    specs.append(f"{layer}: {indices.spec}")
                per.append((layer, indices))
            spec = "{" + ", ".join(specs) + "}"
            if masks and per:
                raise AddressError(f"A per-layer unit set gives either unit indices or element masks, not both: "
                                   f"{spec}.")
            if masks:
                return cls(spec=spec, element_masks=tuple(masks))
            return cls(spec=spec, per_layer=tuple(per), sidecars=tuple(sidecars))
        flat = cls._indices(raw)
        return cls(spec=flat.spec, flat=flat)

    @staticmethod
    def _sidecar(raw: Mapping[str, Any]) -> tuple[SidecarRef, LayerSet, int]:
        ref = SidecarRef.parse(raw)
        units, axis = ref.load()
        return ref, LayerSet(spec=f"<{len(units)} units of {ref.file}:{ref.key}>", indices=units), axis

    @staticmethod
    def _elements(raw: Mapping[str, Any]) -> tuple[SidecarRef, ElementMask]:
        if set(raw) != {"elements"} or not isinstance(raw["elements"], Mapping):
            raise AddressError(f"An element mask is `{{elements: {{file, key, sha256}}}}`, got {dict(raw)!r}.")
        ref = SidecarRef.parse(raw["elements"])
        return ref, ref.load_elements()

    @staticmethod
    def _indices(raw: Any) -> LayerSet:
        # unit indices share the layer set's grammar (indices, half-open slices), but never a parity
        try:
            parsed = LayerSet.parse(raw)
        except AddressError as err:
            raise AddressError(f"Cannot read the unit set {raw!r}: use a list (`[431, 1007]`) or a half-open slice"
                               " (`0:64`).") from err
        if parsed.parity is not None:
            raise AddressError(f"A unit set takes indices or a slice, not a parity ({raw!r}).")
        if parsed.depth_relative:
            raise AddressError(f"A unit set takes indices or a slice, not a fraction of a depth ({raw!r}).")
        return parsed

    @property
    def layers(self) -> tuple[int, ...] | None:
        """The layers a per-layer unit set names, or ``None`` for a flat one."""
        if self.element_masks:
            layers = [k for k, _, _ in self.element_masks]
            return None if None in layers else tuple(k for k in layers if k is not None)
        return None if self.per_layer is None else tuple(k for k, _ in self.per_layer)

    @property
    def is_elements(self) -> bool:
        """Whether this is an element mask rather than indices along an axis."""
        return bool(self.element_masks)

    def elements_for_layer(self, layer: int | None, shape: tuple[int, ...]) -> ElementMask:
        """The element mask at ``layer`` for a tensor of ``shape`` (keeping nothing at a layer the set does not name).

        Raises:
            AddressError: If this is not an element mask, or the mask was written for a tensor of another shape.
        """
        if not self.element_masks:
            raise AddressError(f"`units:{self.spec}` holds unit indices, not an element mask.")
        for at, ref, mask in self.element_masks:
            if at is None or at == layer:
                if mask.shape != tuple(shape):
                    raise AddressError(f"The element mask {ref.file}:{ref.key} is for a tensor of shape {mask.shape}, "
                                       f"but the tensor at layer {layer} has shape {tuple(shape)}.")
                return mask
        return ElementMask(tuple(shape))

    def for_layer(self, layer: int | None, width: int, *, unit_block: int | None = None) -> tuple[int, ...]:
        """The unit indices at ``layer`` along an axis of ``width`` units (empty for a layer the set does not name).

        Raises:
            AddressError: If an explicit index lies outside the axis, or a sidecar set for ``layer`` was written for an
                axis of another width, or this is an element mask, or whole heads cannot be resolved with the target
                row's ``unit_block``.
        """
        if self.heads is not None:
            if unit_block is None:
                raise AddressError(f"`units:{self.spec}` needs the target row's `unit_block`.")
            if type(unit_block) is not int or unit_block <= 0 or width <= 0 or width % unit_block:
                raise AddressError(f"`units:{self.spec}` cannot divide unit-axis width {width} into heads of "
                                   f"block size {unit_block!r}.")
            try:
                heads = self.heads.select(width // unit_block)
            except AddressError as err:
                raise AddressError(f"`units:{self.spec}` is outside the target's {width // unit_block} heads.") from err
            return tuple(i for h in heads for i in range(h * unit_block, (h + 1) * unit_block))
        if self.element_masks:
            raise AddressError(f"`units:{self.spec}` is an element mask: it keeps individual elements of one tensor's "
                               "gradient, not indices along an axis.")
        for at, ref, axis in self.sidecars:
            if (at is None or at == layer) and axis != width:
                raise AddressError(f"The sidecar unit set {ref.file}:{ref.key} indexes an axis of {axis} units, but "
                                   f"the target at layer {layer} has {width}.")
        outside = "Unit {i} is outside an axis of {n} units."
        if self.flat is not None:
            return self.flat._select(width, outside)
        for k, units in self.per_layer or ():
            if k == layer:
                return units._select(width, outside)
        return ()


def _check_field(name: str, value: Any) -> Any:
    if name == "layers":
        return LayerSet.parse(value)
    if name == "units":
        return UnitSet.parse(value)
    if name == "passes":
        if isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
            value = int(value)
        if type(value) is not int or value < 1:
            raise AddressError(f"`passes` selects a one-based execution pass, got {value!r}.")
        return value
    if name == "of" and value not in OF:
        raise AddressError(f"The `of` field is {' or '.join(OF)}, got {value!r}.")
    if name == "axis":
        if value == "unit":
            return value
        if isinstance(value, str) and re.fullmatch(r"\d+", value):
            return int(value)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        raise AddressError(f"The `axis` field is `unit` or a nonnegative dimension, got {value!r}.")
    if not isinstance(value, str) or not value:
        raise AddressError(f"The `{name}` field takes a non-empty string, got {value!r}.")
    if name == "role":
        parse_selector(f"role:{value}")
    if name == "name":
        try:
            re.compile(value)
        except re.error as err:
            raise AddressError(f"The `name` field {value!r} is not a valid regex: {err}.") from err
    return value


@dataclass(frozen=True, repr=False)
class Term:
    """One record: the intersection of the fields it sets (unset fields do not filter).

    Raises:
        AddressError: If a field's value is invalid, no field is set, or two target fields conflict.
    """

    role: str | None = None
    name: str | None = None
    module: str | None = None
    layers: LayerSet | None = None
    stack: str | None = None
    component: str | None = None
    point: str | None = None
    passes: int | None = None
    features: str | None = None
    subspace: str | None = None
    space: str | None = None
    leaf: str | None = None
    units: UnitSet | None = None
    of: str | None = None
    axis: str | int | None = None

    def __post_init__(self) -> None:
        for f in FIELDS:
            value = getattr(self, f)
            if value is not None:
                object.__setattr__(self, f, _check_field(f, value))
        if not any(getattr(self, f) is not None for f in FIELDS):
            raise AddressError("An address term must set at least one field.")

    def check_target(self) -> None:
        """Check the fields that only make sense together: run on a complete conjunction, since the string form writes
        each field as its own term.

        Raises:
            AddressError: If the term names both ``features`` and a ``subspace``, or a ``space`` without a ``point``.
        """
        if self.features is not None and self.subspace is not None:
            raise AddressError("An address names `features` or a `subspace`, not both: a featurizer block's span is "
                               "reached from its `features` address.")
        if self.passes is not None and self.target != "site":
            raise AddressError(f"`passes:{self.passes}` needs an activation `point`. Shared parameters are selected "
                               "by their weight layer.")
        if self.space is not None and self.point is None:
            raise AddressError(f"`space:{self.space}` reads a site through a linear map, so it needs a `point`.")
        if self.axis is not None and (self.units is None or self.target != "param"):
            raise AddressError(f"`axis:{self.axis}` says which dimension of a tensor's gradient its units index, so it "
                               "needs `units` and a tensor target (no `point`, `features` or `subspace`).")
        if self.units is not None and self.units.is_elements:
            if self.target != "param":
                raise AddressError("An element mask keeps elements of a tensor's gradient, so it needs a tensor target "
                                   "(no `point`, `features` or `subspace`).")
            if self.axis is not None:
                raise AddressError(f"An element mask covers every dimension of its tensor, so it takes no "
                                   f"`axis:{self.axis}`.")
        if self.units is not None and self.units.heads is not None:
            if self.target != "param" or self.axis not in (None, "unit"):
                raise AddressError(f"`units:{self.units.spec}` needs a tensor target and its recorded unit axis "
                                   "(`axis:unit`).")

    @property
    def target(self) -> str:
        """What the term addresses: ``param``, ``site``, ``feature`` or ``subspace``."""
        if self.features is not None:
            return "feature"
        if self.subspace is not None:
            return "subspace"
        return "site" if self.point is not None else "param"

    def set_fields(self) -> dict[str, Any]:
        """The fields this term sets, in canonical order."""
        return {f: getattr(self, f) for f in FIELDS if getattr(self, f) is not None}

    def __repr__(self) -> str:
        return "Term(" + ", ".join(f"{k}={v!r}" for k, v in self.set_fields().items()) + ")"


@dataclass(frozen=True)
class Waypoint:
    """One stop of a :class:`Path`: an ``address`` (with an optional ``anchor`` placing its token positions), or the
    ``nodes`` of the book's graph subset ``graph``."""

    address: "Expr | None" = None
    graph: str | None = None
    nodes: tuple[str, ...] = ()
    anchor: Anchor | None = None

    def to_mapping(self) -> Any:
        """The waypoint as a book stores it."""
        if self.graph is not None:
            out: dict[str, Any] = {"graph": self.graph, "nodes": list(self.nodes)}
        else:
            inner = to_mapping(self.address)  # type: ignore[arg-type]
            out = dict(inner) if isinstance(inner, dict) else {"all": [inner]}
        if self.anchor is not None:
            out["anchor"] = self.anchor.to_mapping()
        return out


@dataclass(frozen=True)
class Path:
    """The routes between ordered waypoints (see the module docs); an address of its own target kind, ``path``."""

    waypoints: tuple[Waypoint, ...]


@dataclass(frozen=True)
class Ref:
    """A reference to a named set (``@top``, ``@lora.top``)."""

    name: str

    def __post_init__(self) -> None:
        if not _SET_NAME.fullmatch(self.name):
            raise AddressError(f"`@{self.name}` is not a valid set reference (letters, digits, `_` and `-`, with `.`"
                               " between an import and its set).")


@dataclass(frozen=True)
class And:
    """The intersection of its items."""

    items: tuple["Expr", ...]


@dataclass(frozen=True)
class Or:
    """The union of its items."""

    items: tuple["Expr", ...]


@dataclass(frozen=True)
class Minus:
    """``left`` without ``right``."""

    left: "Expr"
    right: "Expr"


@dataclass(frozen=True)
class Guarded:
    """An expression with the ``optional`` or ``expect`` modifiers of the mapping that wrote it."""

    expr: "Expr"
    optional: bool = False
    expect: int | None = None


Expr = Union[Term, Ref, And, Or, Minus, Guarded, Path]


def is_address(entry: Any) -> bool:
    """Whether ``entry`` is an address rather than a bare name or regex.

    A mapping is always an address. A string is one only when, after any leading ``(``, it starts with a field prefix or
    ``@``, so every bare name and regex (including one that starts with a group, ``(q|k)_proj``) keeps its meaning.
    """
    if isinstance(entry, Mapping):
        return True
    if not isinstance(entry, str):
        return False
    body = entry.lstrip("( \t")
    return bool(_PREFIX.match(body)) or body.startswith("@")


def _tokenize(text: str) -> list[tuple[str, str]]:
    tokens, pos = [], 0
    while pos < len(text):
        if not text[pos:].strip():
            break
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise AddressError(f"Cannot parse the address {text!r} at {text[pos:].strip()!r}: a term is "
                               "`<field>:<value>` or `@<set>`, and operators (`&`, `|`, `-`) are delimited by spaces.")
        kind = m.lastgroup or ""
        tokens.append((kind, m.group(kind)))
        pos = m.end()
    return tokens


def _term_from_token(token: str) -> Term:
    field_name, _, value = token.partition(":")
    if field_name == "name":
        if not (len(value) >= 2 and value[0] == value[-1] == '"'):
            raise AddressError(f'A `name` value is quoted in the string form: name:"{value}".')
        value = value[1:-1].replace('\\"', '"')
    return Term(**{field_name: _check_field(field_name, value)})


class _Parser:
    def __init__(self, text: str) -> None:
        self.text = text
        self.tokens = _tokenize(text)
        self.pos = 0

    def parse(self) -> Expr:
        if not self.tokens:
            raise AddressError("An empty string is not an address.")
        expr = self._expr(1)
        if self.pos != len(self.tokens):
            raise AddressError(f"Unexpected {self.tokens[self.pos][1]!r} in the address {self.text!r}.")
        return expr

    def _atom(self) -> Expr:
        if self.pos >= len(self.tokens):
            raise AddressError(f"The address {self.text!r} ends where a term was expected.")
        kind, value = self.tokens[self.pos]
        self.pos += 1
        if kind == "op" and value == "(":
            expr = self._expr(1)
            if self.pos >= len(self.tokens) or self.tokens[self.pos] != ("op", ")"):
                raise AddressError(f"Unbalanced parentheses in the address {self.text!r}.")
            self.pos += 1
            return expr
        if kind == "ref":
            return Ref(value[1:])
        if kind == "term":
            return _term_from_token(value)
        raise AddressError(f"Unexpected {value!r} in the address {self.text!r}.")

    def _expr(self, min_prec: int) -> Expr:
        lhs = self._atom()
        while self.pos < len(self.tokens):
            kind, op = self.tokens[self.pos]
            if kind != "op" or op not in _PRECEDENCE or _PRECEDENCE[op] < min_prec:
                break
            self.pos += 1
            rhs = self._expr(_PRECEDENCE[op] + 1)
            lhs = _combine(op, lhs, rhs)
        return lhs


def _merge_terms(items: Sequence[Expr]) -> tuple[Expr, ...]:
    # a conjunction's terms merge into one record while their fields are disjoint (a CSS compound selector), so
    # `role:adapter & layers:-4:` is the record {role: adapter, layers: -4:}; a repeated field stays a separate term
    merged: list[Expr] = []
    current: dict[str, Any] = {}
    for item in items:
        if isinstance(item, Term) and not set(item.set_fields()) & set(current):
            current.update(item.set_fields())
            continue
        merged.append(item)
    if current:
        merged.insert(0, Term(**current))
    return tuple(merged)


def _combine(op: str, lhs: Expr, rhs: Expr) -> Expr:
    if op == "-":
        return Minus(lhs, rhs)
    cls = And if op == "&" else Or
    items = (lhs.items if isinstance(lhs, cls) else (lhs,)) + (rhs.items if isinstance(rhs, cls) else (rhs,))
    if cls is And:
        items = _merge_terms(items)
        if len(items) == 1:
            return items[0]
    return cls(items)


def _entries(raw: Any, key: str) -> tuple[Expr, ...]:
    items = raw if isinstance(raw, (list, tuple)) else [raw]
    if not items:
        raise AddressError(f"`{key}` needs at least one entry.")
    return tuple(parse(i) for i in items)


def _waypoint(raw: Any, i: int) -> Waypoint:
    where = f"path waypoint {i}"
    if isinstance(raw, str):
        address = parse(raw)
        anchor = None
    elif isinstance(raw, Mapping) and "graph" in raw:
        unknown = sorted(set(raw) - {"graph", "nodes", "anchor"})
        nodes = raw.get("nodes")
        good_nodes = isinstance(nodes, list) and bool(nodes) and all(isinstance(n, str) and n for n in nodes) \
            and len(set(nodes)) == len(nodes)
        if unknown or not isinstance(raw["graph"], str) or not raw["graph"] or not good_nodes:
            raise AddressError(f"The {where} selects a graph subset's nodes as {{graph, nodes, anchor}}, with `nodes` "
                               f"a non-empty list of distinct node ids, got {dict(raw)!r}.")
        anchor = Anchor.from_mapping(raw["anchor"], where) if "anchor" in raw else None
        return Waypoint(graph=raw["graph"], nodes=tuple(nodes or ()), anchor=anchor)
    elif isinstance(raw, Mapping):
        anchor = Anchor.from_mapping(raw["anchor"], where) if "anchor" in raw else None
        address = parse({k: v for k, v in raw.items() if k != "anchor"})
    else:
        raise AddressError(f"A {where} is an address or {{graph, nodes}}, got {raw!r}.")
    if _contains_path(address):
        raise AddressError(f"The {where} is itself a path; a waypoint is an address or a graph subset's nodes.")
    stated = sorted({f for t in terms(address) for f in ("of", "axis") if getattr(t, f) is not None})
    if stated:
        raise AddressError(f"The {where} sets {stated}: a waypoint names where a route passes, and what is done to the "
                           "gradient along it is the treatment op's.")
    return Waypoint(address=address, anchor=anchor)


def _path(raw: Any) -> Path:
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        raise AddressError(f"A `path` lists at least two waypoints in order, got {raw!r}.")
    return Path(tuple(_waypoint(w, i) for i, w in enumerate(raw)))


def _contains_path(expr: Expr) -> bool:
    if isinstance(expr, Path):
        return True
    if isinstance(expr, Guarded):
        return _contains_path(expr.expr)
    if isinstance(expr, Minus):
        return _contains_path(expr.left) or _contains_path(expr.right)
    if isinstance(expr, (And, Or)):
        return any(_contains_path(i) for i in expr.items)
    return False


def _from_mapping(raw: Mapping[str, Any]) -> Expr:
    if "path" in raw:
        if set(raw) != {"path"}:
            raise AddressError(f"A path is `{{path: [...]}}` alone, got the keys {sorted(raw)}: compose paths with "
                               "`any`, or name one in a book's set.")
        return _path(raw["path"])
    unknown = [k for k in raw if k not in FIELDS + COMBINATORS + MODIFIERS]
    if unknown:
        raise AddressError(f"Unknown address keys {unknown}: the fields are {', '.join(FIELDS)}, the combinators "
                           f"{', '.join(COMBINATORS)} and the modifiers {', '.join(MODIFIERS)}.")
    parts: list[Expr] = []
    field_values = {k: raw[k] for k in FIELDS if k in raw}
    if field_values:
        parts.append(Term(**field_values))
    if "all" in raw:
        parts.extend(_entries(raw["all"], "all"))
    if "any" in raw:
        alts = _entries(raw["any"], "any")
        parts.append(alts[0] if len(alts) == 1 else Or(alts))
    if not parts:
        raise AddressError(f"The address {dict(raw)!r} selects nothing: set a field, `all` or `any`.")
    merged = _merge_terms(parts)
    expr: Expr = merged[0] if len(merged) == 1 else And(merged)
    if "exclude" in raw:
        excluded = _entries(raw["exclude"], "exclude")
        expr = Minus(expr, excluded[0] if len(excluded) == 1 else Or(excluded))
    optional, expect = bool(raw.get("optional", False)), raw.get("expect")
    if optional or expect is not None:
        if expect is not None and (not isinstance(expect, int) or isinstance(expect, bool) or expect < 0):
            raise AddressError(f"`expect` is a member count, got {expect!r}.")
        expr = Guarded(expr, optional=optional, expect=expect)
    return expr


def parse(entry: Any) -> Expr:
    """Parse an address from its string or mapping form (an already parsed address is returned unchanged).

    Raises:
        AddressError: If ``entry`` is not a valid address. A bare name or regex is not an address: in an address, a
            regex is written ``name:"..."``.
    """
    if isinstance(entry, (Term, Ref, And, Or, Minus, Guarded, Path)):
        return entry
    if isinstance(entry, Mapping):
        return _from_mapping(entry)
    if not isinstance(entry, str):
        raise AddressError(f"An address is a string or a mapping, got {type(entry).__name__} ({entry!r}).")
    if not is_address(entry):
        raise AddressError(f"{entry!r} is not an address: a term is `<field>:<value>` or `@<set>`, and a regex over "
                           f'tensor names is written name:"{entry}".')
    return _Parser(entry).parse()


def _value_string(name: str, value: Any) -> str:
    if name == "name":
        return '"' + value.replace('"', '\\"') + '"'
    if isinstance(value, (LayerSet, UnitSet)):
        return value.spec.replace(" ", "")
    return str(value)


def _waypoint_string(w: Waypoint) -> str:
    out = f"{w.graph}:[{', '.join(w.nodes)}]" if w.graph is not None else to_string(w.address, 4)  # type: ignore
    return out + (f" @ {w.anchor.kind}" if w.anchor is not None else "")


def to_string(expr: Expr, _parent: int = 0) -> str:
    """The string form of ``expr`` (``optional`` and ``expect`` have no string form and are dropped). A path has only
    a mapping form: its string describes it (``path(<waypoint> -> <waypoint>)``) and does not parse."""
    if isinstance(expr, Guarded):
        return to_string(expr.expr, _parent)
    if isinstance(expr, Path):
        return "path(" + " -> ".join(_waypoint_string(w) for w in expr.waypoints) + ")"
    if isinstance(expr, Term):
        terms = [f"{k}:{_value_string(k, v)}" for k, v in expr.set_fields().items()]
        out, prec = " & ".join(terms), (_PRECEDENCE["&"] if len(terms) > 1 else 4)
    elif isinstance(expr, Ref):
        return f"@{expr.name}"
    elif isinstance(expr, Minus):
        prec = _PRECEDENCE["-"]
        out = f"{to_string(expr.left, prec)} - {to_string(expr.right, prec + 1)}"
    else:
        op = "&" if isinstance(expr, And) else "|"
        prec = _PRECEDENCE[op]
        out = f" {op} ".join(to_string(i, prec) for i in expr.items)  # both are associative
    return f"({out})" if prec < _parent else out


def _mapping_value(name: str, value: Any) -> Any:
    if isinstance(value, LayerSet):
        indices: tuple[int, ...] | None = value.indices
        if indices is None:
            return value.spec
        return indices[0] if len(indices) == 1 else list(indices)
    if isinstance(value, UnitSet):
        if value.heads is not None:
            return {"heads": _mapping_value("layers", value.heads)}
        refs = {at: ref.mapping() for at, ref, _ in value.sidecars}
        if value.per_layer is not None:
            return {k: refs[k] if k in refs else _mapping_value("layers", v) for k, v in value.per_layer}
        return refs[None] if None in refs else _mapping_value("layers", value.flat)
    return value


def to_mapping(expr: Expr) -> Any:
    """The canonical (mapping) form of ``expr``: what an address book stores. A reference stays a ``@`` string."""
    if isinstance(expr, Ref):
        return f"@{expr.name}"
    if isinstance(expr, Path):
        return {"path": [w.to_mapping() for w in expr.waypoints]}
    if isinstance(expr, Term):
        return {k: _mapping_value(k, v) for k, v in expr.set_fields().items()}
    if isinstance(expr, Guarded):
        inner = to_mapping(expr.expr)
        out: dict[str, Any] = dict(inner) if isinstance(inner, dict) else {"all": [inner]}
        if expr.optional:
            out["optional"] = True
        if expr.expect is not None:
            out["expect"] = expr.expect
        return out
    if isinstance(expr, Minus):
        excluded = [expr.right]
        left = expr.left
        while isinstance(left, Minus):  # a - b - c is a without (b or c)
            excluded.insert(0, left.right)
            left = left.left
        base = to_mapping(left)
        res: dict[str, Any] = dict(base) if isinstance(left, Term) else {"all": [base]}
        res["exclude"] = to_mapping(excluded[0]) if len(excluded) == 1 else {"any": [to_mapping(e) for e in excluded]}
        return res
    key = "all" if isinstance(expr, And) else "any"
    return {key: [to_mapping(i) for i in expr.items]}


def references(expr: Expr) -> list[str]:
    """Every set name ``expr`` references, in order of first appearance."""
    out: list[str] = []

    def walk(e: Expr) -> None:
        if isinstance(e, Ref):
            if e.name not in out:
                out.append(e.name)
        elif isinstance(e, Guarded):
            walk(e.expr)
        elif isinstance(e, Minus):
            walk(e.left)
            walk(e.right)
        elif isinstance(e, (And, Or)):
            for i in e.items:
                walk(i)
        elif isinstance(e, Path):
            for w in e.waypoints:
                if w.address is not None:
                    walk(w.address)

    walk(expr)
    return out


def rename_refs(expr: Expr, rename: Callable[[str], str]) -> Expr:
    """``expr`` with every reference renamed by ``rename`` (an imported book's sets are namespaced this way)."""
    if isinstance(expr, Ref):
        return Ref(rename(expr.name))
    if isinstance(expr, Guarded):
        return Guarded(rename_refs(expr.expr, rename), optional=expr.optional, expect=expr.expect)
    if isinstance(expr, Minus):
        return Minus(rename_refs(expr.left, rename), rename_refs(expr.right, rename))
    if isinstance(expr, (And, Or)):
        return type(expr)(tuple(rename_refs(i, rename) for i in expr.items))
    if isinstance(expr, Path):
        return Path(tuple(Waypoint(rename_refs(w.address, rename), anchor=w.anchor) if w.address is not None else w
                          for w in expr.waypoints))
    return expr


def terms(expr: Expr) -> list[Term]:
    """Every term in ``expr`` (references are not followed, and a path's waypoints are its own: see
    :func:`venngram.paths.paths`)."""
    if isinstance(expr, Term):
        return [expr]
    if isinstance(expr, Guarded):
        return terms(expr.expr)
    if isinstance(expr, Minus):
        return terms(expr.left) + terms(expr.right)
    if isinstance(expr, (And, Or)):
        return [t for i in expr.items for t in terms(i)]
    return []


def field_names() -> Sequence[str]:
    """The address fields, in canonical order."""
    return tuple(f.name for f in fields(Term) if f.name in FIELDS)


__all__ = [
    "And",
    "COMBINATORS",
    "Expr",
    "FIELDS",
    "field_names",
    "Guarded",
    "is_address",
    "LayerSet",
    "Minus",
    "MODIFIERS",
    "Or",
    "Path",
    "parse",
    "Ref",
    "references",
    "rename_refs",
    "OF",
    "TARGETS",
    "Term",
    "terms",
    "to_mapping",
    "to_string",
    "UnitSet",
    "Waypoint",
]
