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
Treatment Ops
^^^^^^^^^^^^^

What a treatment op may be, as declared specs: venngram validates and composes ops, and never executes one (applying
an op is the consumer's). An :class:`OpSpec` declares an op's operand kinds, its parameters, the declarations it
requires (a ``basis``), the targets it may act on, whether its value is required, whether it may override its stage's
token scope, and how two of it compose on one target (``sum``, ``product``, ``max``, ``min``, or ``ordered``: never
merged).

The core ops (:data:`OPS`): ``replace``, ``add`` (sums), ``scale`` (multiplies), ``project`` and ``reject`` (keep or
remove the component in a span, a ``fraction`` of it), ``patch`` (swap coordinates along a pair of directions),
``clamp`` (bound coordinates in a basis) and ``replace_with_error`` (a straight-through substitution: for an operand
``o`` at an activation ``x`` it gives ``o + sg(x - o)``, where ``sg`` stops the gradient, so the forward value is ``x``
and the gradient through the substitution reaches ``o``, not ``x``; the error term a spliced latent model trains
with), and ``low_rank_affine`` (an edit that depends on its input: for a ``low_rank_map`` operand with factors ``down``
(``A``, ``d x r``) and ``up`` (``B``, ``r x d``) and optional ``bias`` ``b``, ``mean`` ``m`` and ``scale`` ``s``, it
maps each position's activation ``x``, a row vector, to ``x + s * ((((x - m) / s) A) B) + b``, where ``*`` and ``/`` are
elementwise, an absent ``bias`` or ``mean`` is zero and an absent ``scale`` one; with both absent it is the plain ``x +
(x A) B + b``). An op's ``of`` says which target sets it may act on: values, gradients (``of: grad``), or both.

**Targets** are an activation (no target), the ``units`` or ``features`` a book set names at a site, or a **parameter**:
a whole tensor (``param``) or units of it along its unit axis (``param_units``; :data:`~venngram.maps.schema.UNIT_SIDES`
says which side, a map's ``layout`` which dimension). A parameter op lives in a treatment's ``weights`` section and is
materialized into the tensor, so it has no token scope but ``all``. ``add``, ``scale`` and ``replace`` declare both
parameter targets; ``project`` and ``reject`` declare ``param`` (for a matrix ``W`` and a direction ``u`` on its ``out``
side, ``reject`` with fraction ``a`` gives ``(I - a u u^T) W``: the activation ``reject`` at its output, folded in);
``patch`` and ``clamp`` declare none. A weight ``add`` or ``replace`` may take a ``delta`` operand: a weight patch
(:mod:`venngram.patches`). ``fraction`` may exceed 1 (over-rejection) on every target. An op whose spec declares a
parameter target and ``grad`` in its ``of`` may also act on parameter gradients, in a treatment's ``gradients`` section,
where a ``delta`` operand is refused; the parameter conformance vectors state its meaning there too, read with the
gradient as the tensor.
:func:`register_op` adds an op in code; :func:`read_op_specs` reads declarations published as an ``op_specs``
document, so a treatment naming a published op validates without its publisher's code. :func:`op_cases` and
:func:`check_ops` are conformance vectors for ops whose meaning is numeric, as :func:`transform_cases` and
:func:`check_transforms` are for transforms.

Values pass through a **transform pipeline** from a small declared vocabulary (:data:`TRANSFORMS`), applied in order
to each member of the op: each unit or feature its target set names, or the whole activation, one member, for an op
without a target. A member's value starts as the op's ``dose``, its own entry in ``doses``, or its own value in the
``from`` column of the ``from`` table, and each transform maps it to the next:

====================================  =============================================================================
transform                             value for a member, given ``v``
====================================  =============================================================================
``scale {factor: f}``                 ``v * f``
``abs``                               ``|v|``
``normalize {by: max_abs}``           ``v / max(|v_m|)`` over the op's members ``m`` (not the whole table);
                                      zero for every member when every value is zero
``normalize {by: <statistic>}``       ``v / t``: expresses ``v`` in units of the named statistic ``t``
``statistic {name: <statistic>}``     ``v * t``: ``v`` is a dose in units of the named statistic ``t``, made absolute
``sign_of {column: c}``               ``sign(e_c) * |v|``, for the member's value ``e_c`` in column ``c`` of the
                                      ``from`` table
``sign_aware_scale {factor: f}``      ``sign(s) * |v| * f``, for the member's score ``s`` in the ``from`` column:
                                      ``sign_of`` that column, then ``scale``
====================================  =============================================================================

``sign(0)`` is ``0``. ``sign_of`` and ``sign_aware_scale`` read the ``from`` table, so they apply only to a ``from``
value (a treatment giving them a ``dose`` or ``doses`` is refused when read). A statistic is computed from the model,
not recorded: the consumer supplies ``t`` for each member (a value per layer, or per unit, such as a layer's median
residual norm over a unit's output column norm), declares ``statistic`` in its support record, and refuses a
statistic it cannot compute, or one that is zero for ``normalize``, by name. ``statistic`` and ``normalize`` by the
same statistic are inverses. :func:`register_transform` adds a transform, with a stated meaning and conformance
vectors of its own.

:func:`transform_cases` returns conformance vectors (each a pipeline, its members' inputs and the expected values), and
:func:`check_transforms` runs a consumer's evaluator against them, so two consumers that honour a treatment are tested
to give it the same values.

A consumer declares what it honours as a :class:`Support` record, in code or as the ``treatments`` section of a
``support_record`` document (:mod:`venngram.support`); :func:`check_support` lists every refusal by name before anything
runs.

.. warning:: This is an experimental API and may change in a future release.
"""
import builtins
import fnmatch
import math
import re
from collections.abc import Callable, Mapping, Sequence
from importlib import resources
from dataclasses import dataclass, field
from typing import Any

import yaml

from venngram.address import OF
from venngram.paths import paths, WAYPOINT_KINDS, waypoint_kinds

#: The ``op_specs`` schema this venngram writes and reads, the only one it reads (:mod:`venngram.migrate` brings an
#: older document current).
OP_SPECS_SCHEMA_VERSION = 4

OPERAND_KINDS = ("none", "vector", "pair", "subspace", "delta", "low_rank_map")
#: What an op may act on at a site: the whole activation, a set's units, a latent space's features.
ACTIVATION_TARGETS = ("activation", "units", "features")
#: What an op in a treatment's ``weights`` section may act on: a whole tensor, or units of it along its unit axis.
PARAM_TARGETS = ("param", "param_units")
#: What a path op (a treatment's ``gradients`` section) acts on: the routes of a path set (:mod:`venngram.paths`).
PATH_TARGETS = ("path",)
TARGETS = ACTIVATION_TARGETS + PARAM_TARGETS + PATH_TARGETS
#: The targets an op on values or their gradients may act on (every target but a path's routes).
VALUE_TARGETS = ACTIVATION_TARGETS + PARAM_TARGETS
TOKEN_SCOPES = ("all", "last", "prompt", "generated", "positions", "slice")
VALUE_SOURCES = ("dose", "doses", "from")
COMPOSITION = ("sum", "product", "max", "min", "ordered")
_COMBINE: dict[str, Callable[[float, float], float]] = {"sum": lambda a, b: a + b, "product": lambda a, b: a * b,
                                                        "max": max, "min": min}


@dataclass(frozen=True)
class ParamSpec:
    """One op parameter: its type, whether it is required, and an optional inclusive range."""

    type: builtins.type = float
    required: bool = False
    range: tuple[float, float] | None = None
    choices: tuple[str, ...] | None = None
    """For a ``str`` parameter, the values it may take (any when ``None``)."""


@dataclass(frozen=True)
class OpSpec:
    """An op as data (see the module docstring)."""

    name: str
    operand: tuple[str, ...] = ("none",)
    params: Mapping[str, ParamSpec] = field(default_factory=dict)
    requires: tuple[str, ...] = ()
    targets: tuple[str, ...] = ACTIVATION_TARGETS
    """What it may act on (:data:`TARGETS`); left out, the activation targets, so a declaration written before
    parameter targets keeps its meaning."""
    value: str = "optional"
    """``required``, ``optional`` or ``none``."""
    token_override: bool = False
    composition: str = "ordered"
    at_least_one_of: tuple[str, ...] = ()
    """Parameters of which at least one must be given (a clamp needs a bound)."""
    of: tuple[str, ...] = OF
    """What its target sets may address: ``value`` (activations), ``grad`` (gradients), or both."""

    def combine(self, a: float, b: float) -> float:
        """Two values of this op on one target, combined (only for a ``sum``/``product``/``max``/``min`` op)."""
        return _COMBINE[self.composition](a, b)


_FRACTION = ParamSpec(float, False, (0.0, math.inf))  # above 1 over-projects (over-rejection keeps going past zero)
#: How a path op treats parallel routes between consecutive waypoints: on each route, or on their sum or mean.
_REDUCE = ParamSpec(str, False, choices=("each", "sum", "mean"))

#: The registered ops, by name.
OPS: dict[str, OpSpec] = {spec.name: spec for spec in (
    OpSpec("replace", ("none", "vector", "delta"), targets=VALUE_TARGETS),
    OpSpec("add", ("none", "vector", "delta"), targets=VALUE_TARGETS, composition="sum"),
    OpSpec("scale", ("none",), targets=VALUE_TARGETS, value="required", composition="product"),
    OpSpec("project", ("vector", "subspace"), {"fraction": _FRACTION}, ("basis",), ("activation", "param"), "none"),
    OpSpec("reject", ("vector", "subspace"), {"fraction": _FRACTION}, ("basis",), ("activation", "param"), "none"),
    OpSpec("patch", ("pair",), {}, ("basis",), ("activation",), "none"),
    OpSpec("clamp", ("vector", "subspace"), {"min": ParamSpec(), "max": ParamSpec()}, ("basis",), ("activation",),
           "none", at_least_one_of=("min", "max")),
    OpSpec("replace_with_error", ("none", "vector"), of=("value",)),
    OpSpec("low_rank_affine", ("low_rank_map",), {}, ("basis",), ("activation",), "none", of=("value",)),
    OpSpec("stop", ("none",), {"reduce": _REDUCE}, (), PATH_TARGETS, "none", of=("grad",)),
    OpSpec("route", ("none",), {"reduce": _REDUCE}, (), PATH_TARGETS, "none", of=("grad",)),
)}

#: The ops venngram defines; a document may not redeclare one.
CORE_OPS = frozenset(OPS)

#: Retired op names, each refused by name with the op that replaced it.
ALIASES = {"mul": "scale"}

#: Value transforms, by name, with their parameters (what each computes: the module docstring).
TRANSFORMS: dict[str, Mapping[str, ParamSpec]] = {
    "scale": {"factor": ParamSpec(float, True)},
    "abs": {},
    "normalize": {"by": ParamSpec(str, True)},          # max_abs over the op's members, or v / a named statistic
    "sign_of": {"column": ParamSpec(str, True)},
    "sign_aware_scale": {"factor": ParamSpec(float, True)},
    "statistic": {"name": ParamSpec(str, True)},        # v * a statistic the consumer computes, e.g. a layer median
}

#: What each transform computes, by name (the table above for the core ones; :func:`register_transform` adds one).
TRANSFORM_MEANINGS: dict[str, str] = {
    "scale": "v * factor",
    "abs": "|v|",
    "normalize": "by max_abs: v / max |v_m| over the op's members (zero throughout when every value is zero); by a "
                 "statistic t: v / t",
    "sign_of": "sign(e_c) * |v|, for the member's value e_c in `column` of the `from` table",
    "sign_aware_scale": "sign(s) * |v| * factor, for the member's score s in the `from` column",
    "statistic": "v * t, for the named statistic t the consumer supplies",
}

#: Transforms that read the ``from`` table, so apply only to a ``from`` value.
TABLE_TRANSFORMS: set[str] = {"sign_of", "sign_aware_scale"}

_REGISTERED_CASES: dict[str, tuple[Any, ...]] = {}


@dataclass(frozen=True)
class Transform:
    """One step of a value's transform pipeline: a :data:`TRANSFORMS` name and its parameters."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransformMember:
    """One member's inputs to a conformance vector: its starting value, its row of the ``from`` table, and
    the statistics the consumer would supply for it."""

    start: float
    columns: Mapping[str, float] = field(default_factory=dict)
    statistics: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TransformCase:
    """A conformance vector: a pipeline over an op's members, and the value each member must end with.

    ``source`` is ``dose``, ``doses`` or ``from``; ``column`` is the ``from`` column (``None`` otherwise), whose value
    in each member's ``columns`` is that member's ``start``.
    """

    name: str
    source: str
    column: str | None
    transform: tuple[Transform, ...]
    members: tuple[TransformMember, ...]
    expect: tuple[float, ...]


def transform_cases() -> tuple[TransformCase, ...]:
    """The transform conformance vectors: venngram's own (``data/transform_vectors.yaml``, covering every core
    transform), then those each :func:`register_transform` supplied."""
    doc = yaml.safe_load((resources.files("venngram") / "data" / "transform_vectors.yaml").read_text("utf-8"))
    return tuple(_case(raw) for raw in doc["cases"]) + tuple(c for cs in _REGISTERED_CASES.values() for c in cs)


def register_transform(name: str, params: Mapping[str, ParamSpec], *, meaning: str,
                       cases: Sequence[Mapping[str, Any]], reads_table: bool = False, replace: bool = False) -> None:
    """Register a value transform, so treatments may name it and consumers may declare it.

    A transform is shared only with what it computes: ``meaning`` states it, and ``cases`` are conformance vectors in
    the ``data/transform_vectors.yaml`` form (each a pipeline using it, its members' inputs and the expected values),
    which :func:`check_transforms` then runs against every consumer's evaluator.

    Raises:
        ValueError: If the name is taken and ``replace`` is not set, ``meaning`` is empty, no case uses the transform,
            a case is malformed, or a transform that reads the ``from`` table has a case whose value is not ``from``.
    """
    if name in TRANSFORMS and not replace:
        raise ValueError(f"transform {name!r} is already registered; pass replace=True to replace it")
    if not isinstance(meaning, str) or not meaning.strip():
        raise ValueError(f"transform {name!r}: state what it computes (`meaning`)")
    known = {**TRANSFORMS, name: params}
    try:
        parsed = tuple(_case(c) for c in cases)
    except (KeyError, StopIteration, TypeError, ValueError) as err:
        raise ValueError(f"transform {name!r}: a conformance case is malformed ({type(err).__name__}: {err})") from err
    if not any(t.name == name for c in parsed for t in c.transform):
        raise ValueError(f"transform {name!r}: no conformance case uses it")
    for c in parsed:
        unknown = [t.name for t in c.transform if t.name not in known]
        if unknown:
            raise ValueError(f"transform {name!r}: case {c.name!r} uses unknown transforms {unknown}")
        if len(c.expect) != len(c.members):
            raise ValueError(f"transform {name!r}: case {c.name!r} expects {len(c.expect)} values for "
                             f"{len(c.members)} members")
        if reads_table and c.source != "from":
            raise ValueError(f"transform {name!r} reads the ``from`` table, so case {c.name!r} needs a `from` value")
    TRANSFORMS[name] = params
    TRANSFORM_MEANINGS[name] = meaning
    _REGISTERED_CASES[name] = parsed
    if reads_table:
        TABLE_TRANSFORMS.add(name)
    else:
        TABLE_TRANSFORMS.discard(name)


def _case(raw: Mapping[str, Any]) -> TransformCase:
    value = raw["value"]
    source = next(iter(value))
    column = value["from"] if source == "from" else None
    members = []
    for i, m in enumerate(raw["members"]):
        columns = {str(k): float(v) for k, v in (m.get("columns") or {}).items()}
        start = {"dose": lambda: value["dose"], "doses": lambda: value["doses"][i],
                 "from": lambda: columns[str(column)]}[source]()
        members.append(TransformMember(float(start), columns,
                                       {str(k): float(v) for k, v in (m.get("statistics") or {}).items()}))
    transform = tuple(Transform(item, {}) if isinstance(item, str) else Transform(*next(iter(item.items())))
                      for item in raw["transform"])
    return TransformCase(raw["name"], source, column, transform, tuple(members), tuple(float(e) for e in raw["expect"]))


def check_transforms(evaluate: Callable[[TransformCase], Sequence[float]], *, rel_tol: float = 1e-9,
                     abs_tol: float = 1e-12) -> list[str]:
    """Every conformance vector ``evaluate`` (a consumer's evaluator, adapted to take a :class:`TransformCase` and
    return one value per member) gets wrong, by name; empty when it agrees with venngram's meanings."""
    out: list[str] = []
    for case in transform_cases():
        try:
            got = [float(v) for v in evaluate(case)]
        except Exception as err:  # a consumer's refusal or bug, reported by case rather than raised
            out.append(f"{case.name}: raised {type(err).__name__}: {err}")
            continue
        ok = len(got) == len(case.expect) and all(
            math.isclose(g, e, rel_tol=rel_tol, abs_tol=abs_tol) for g, e in zip(got, case.expect))
        if not ok:
            out.append(f"{case.name}: expected {list(case.expect)}, got {got}")
    return out


def register_op(spec: OpSpec, *, replace: bool = False) -> None:
    """Register an op spec.

    Raises:
        ValueError: If the name is taken and ``replace`` is not set, or the spec names an unknown operand kind, target
            or composition.
    """
    if spec.name in OPS and not replace:
        raise ValueError(f"op {spec.name!r} is already registered; pass replace=True to replace it")
    _check_spec(spec)
    OPS[spec.name] = spec


def _check_spec(spec: OpSpec) -> None:
    bad = ([k for k in spec.operand if k not in OPERAND_KINDS] + [t for t in spec.targets if t not in TARGETS]
           + ([spec.composition] if spec.composition not in COMPOSITION else [])
           + ([spec.value] if spec.value not in ("required", "optional", "none") else [])
           + [o for o in spec.of if o not in OF])
    if bad:
        raise ValueError(f"op {spec.name!r}: unknown {bad}")


_PARAM_TYPES: dict[str, builtins.type] = {"float": float, "int": int, "str": str, "bool": bool}
_OP_KEYS = ("name", "operand", "params", "requires", "targets", "value", "token_override", "composition",
            "at_least_one_of", "of")


def op_spec_from_mapping(raw: Any, *, source: str = "<inline>") -> OpSpec:
    """One op declaration from an ``op_specs`` document (see :func:`read_op_specs`).

    Raises:
        ValueError: If it has unknown keys, no name, a parameter of an unknown type, or a malformed field.
    """
    if not isinstance(raw, Mapping) or not isinstance(raw.get("name"), str) or not raw["name"]:
        raise ValueError(f"{source}: an op declaration is a mapping with a `name`.")
    where = f"{source}: op `{raw['name']}`"
    unknown = sorted(set(raw) - set(_OP_KEYS))
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown} (known: {list(_OP_KEYS)}).")

    def names(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
        value = raw.get(key, list(default))
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"{where}: `{key}` is a list of names, got {value!r}.")
        return tuple(value)

    params: dict[str, ParamSpec] = {}
    raw_params = raw.get("params") or {}
    if not isinstance(raw_params, Mapping):
        raise ValueError(f"{where}: `params` maps a parameter's name to {{type, required, range, choices}}.")
    for pname, p in raw_params.items():
        p = p or {}
        if not isinstance(p, Mapping) or set(p) - {"type", "required", "range", "choices"}:
            raise ValueError(f"{where}: parameter `{pname}` is {{type, required, range, choices}}, got {p!r}.")
        choices = p.get("choices")
        if choices is not None and (p.get("type") != "str" or not isinstance(choices, list) or not choices
                                    or not all(isinstance(c, str) for c in choices)):
            raise ValueError(f"{where}: parameter `{pname}`'s `choices` is a non-empty list of names, for a `str` "
                             f"parameter, got {choices!r}.")
        ptype = p.get("type", "float")
        if ptype not in _PARAM_TYPES:
            raise ValueError(f"{where}: parameter `{pname}` has type {ptype!r}; known: {list(_PARAM_TYPES)}.")
        rng = p.get("range")
        if rng is not None and not (isinstance(rng, list) and len(rng) == 2
                                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rng)):
            raise ValueError(f"{where}: parameter `{pname}`'s `range` is [low, high], got {rng!r}.")
        params[str(pname)] = ParamSpec(_PARAM_TYPES[ptype], bool(p.get("required", False)),
                                       (float(rng[0]), float(rng[1])) if rng is not None else None,
                                       tuple(choices) if choices is not None else None)
    for key in ("value", "composition"):
        if key in raw and not isinstance(raw[key], str):
            raise ValueError(f"{where}: `{key}` is a name, got {raw[key]!r}.")
    if not isinstance(raw.get("token_override", False), bool):
        raise ValueError(f"{where}: `token_override` is true or false.")
    default = OpSpec(raw["name"])
    return OpSpec(raw["name"], names("operand", default.operand), params, names("requires", default.requires),
                  names("targets", default.targets), raw.get("value", default.value),
                  raw.get("token_override", default.token_override), raw.get("composition", default.composition),
                  names("at_least_one_of", default.at_least_one_of), names("of", default.of))


def op_spec_to_mapping(spec: OpSpec) -> dict[str, Any]:
    """An op declaration as an ``op_specs`` document writes it."""
    type_names = {t: n for n, t in _PARAM_TYPES.items()}
    params = {}
    for name, p in spec.params.items():
        if p.type not in type_names:
            raise ValueError(f"op {spec.name!r}: parameter `{name}` has type {p.type.__name__}, which a document "
                             f"cannot carry (known: {list(_PARAM_TYPES)}).")
        params[name] = {"type": type_names[p.type], "required": p.required,
                        **({"range": list(p.range)} if p.range is not None else {}),
                        **({"choices": list(p.choices)} if p.choices is not None else {})}
    return {"name": spec.name, "operand": list(spec.operand), "params": params, "requires": list(spec.requires),
            "targets": list(spec.targets), "value": spec.value, "token_override": spec.token_override,
            "composition": spec.composition, "at_least_one_of": list(spec.at_least_one_of), "of": list(spec.of)}


def write_op_specs(specs: Sequence[OpSpec], *, name: str, description: str | None = None) -> dict[str, Any]:
    """An ``op_specs`` document declaring ``specs``, for a consumer to publish the ops it registered, of the current
    schema (:data:`OP_SPECS_SCHEMA_VERSION`)."""
    doc: dict[str, Any] = {"schema_version": OP_SPECS_SCHEMA_VERSION, "kind": "op_specs", "name": name}
    if description is not None:
        doc["description"] = description
    doc["ops"] = [op_spec_to_mapping(s) for s in specs]
    return doc


def read_op_specs(doc: Any, *, source: str = "<inline>", register: bool = True) -> tuple[OpSpec, ...]:
    """Read an ``op_specs`` document and, unless ``register`` is false, register its ops, so a treatment naming them
    validates and is checked against support records exactly as one naming a code-registered op.

    .. code-block:: yaml

        schema_version: 4
        kind: op_specs
        name: example-tensor-ops
        ops:
          - name: soft_clip
            operand: [none]
            params: {bound: {type: float, required: true, range: [0.0, 100.0]}}
            targets: [activation, units]
            value: none
            composition: ordered

    Fields left out take :class:`OpSpec`'s defaults. Reading a declaration identical to the registered one is a
    no-op, so a document can be read more than once.

    Raises:
        OlderSchemaError: If the document is of an older schema (:mod:`venngram.migrate` brings it current).
        NewerSchemaError: If it is of a newer schema than this venngram reads.
        ValueError: If it is malformed, redeclares a core op, or declares an op already registered differently (by
            name, as :func:`register_op` refuses).
    """
    from venngram.errors import NewerSchemaError, OlderSchemaError

    if not isinstance(doc, Mapping) or doc.get("kind") != "op_specs":
        raise ValueError(f"{source}: an op declaration document is `kind: op_specs`.")
    version, current = doc.get("schema_version"), OP_SPECS_SCHEMA_VERSION
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError(f"{source}: `schema_version` is required and is an integer (currently {current}), got "
                         f"{version!r}.")
    if version > current:
        raise NewerSchemaError(f"{source}: op_specs schema {version} is newer than this venngram reads ({current}); "
                               "upgrade venngram.", kind="op_specs", version=version, newest=current)
    if version < current:
        raise OlderSchemaError(source, kind="op_specs", version=version, current=current, label="op_specs document")
    unknown = sorted(set(doc) - {"schema_version", "kind", "name", "description", "ops"})
    if unknown:
        raise ValueError(f"{source}: unknown keys {unknown}.")
    raw = doc.get("ops")
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{source}: `ops` is a non-empty list of op declarations.")
    specs = tuple(op_spec_from_mapping(r, source=source) for r in raw)
    seen: set[str] = set()
    for spec in specs:
        if spec.name in seen:
            raise ValueError(f"{source}: declares `{spec.name}` twice.")
        seen.add(spec.name)
        if spec.name in CORE_OPS:
            raise ValueError(f"{source}: `{spec.name}` is a core op; a document cannot redeclare it.")
        if spec.name in OPS and OPS[spec.name] != spec:
            raise ValueError(f"{source}: op `{spec.name}` is already registered with a different declaration.")
        if spec.name not in OPS:
            _check_spec(spec)  # every declaration is checked before any is registered
    if register:
        for spec in specs:
            if spec.name not in OPS:
                register_op(spec)
    return specs


@dataclass(frozen=True)
class OpCase:
    """A conformance vector for an op: its inputs, and what a consumer must compute from them."""

    name: str
    op: str
    inputs: Mapping[str, tuple[float, ...]]
    expect: Mapping[str, tuple[float, ...]]
    target: str = "activation"
    """The target kind the case exercises (:data:`TARGETS`), for an evaluator that implements only some."""


def op_cases(op: str | None = None, *, target: str | None = None) -> tuple[OpCase, ...]:
    """venngram's op conformance vectors (``data/op_vectors.yaml``), all of them or ``op``'s (and ``target``'s)."""
    doc = yaml.safe_load((resources.files("venngram") / "data" / "op_vectors.yaml").read_text("utf-8"))
    cases = tuple(OpCase(c["name"], c["op"], {k: tuple(float(x) for x in v) for k, v in c["inputs"].items()},
                         {k: tuple(float(x) for x in v) for k, v in c["expect"].items()},
                         c.get("target", "activation")) for c in doc["cases"])
    return tuple(c for c in cases if (op is None or c.op == op) and (target is None or c.target == target))


def check_ops(evaluate: Callable[[OpCase], Mapping[str, Sequence[float]]], *, op: str | None = None,
              target: str | None = None, rel_tol: float = 1e-9, abs_tol: float = 1e-12) -> list[str]:
    """Every op conformance vector ``evaluate`` (a consumer's implementation, adapted to take an :class:`OpCase` and
    return each expected quantity by name) gets wrong, by name; empty when it agrees. ``op`` and ``target`` limit
    the vectors to the ones a consumer implements."""
    out: list[str] = []
    for case in op_cases(op, target=target):
        try:
            got = {k: tuple(float(x) for x in v) for k, v in evaluate(case).items()}
        except Exception as err:  # a consumer's refusal or bug, reported by case rather than raised
            out.append(f"{case.name}: raised {type(err).__name__}: {err}")
            continue
        for key, want in case.expect.items():
            have = got.get(key)
            if have is None or len(have) != len(want) or not all(
                    math.isclose(h, w, rel_tol=rel_tol, abs_tol=abs_tol) for h, w in zip(have, want)):
                out.append(f"{case.name}: `{key}` expected {list(want)}, got {None if have is None else list(have)}")
    return out


@dataclass(frozen=True)
class Support:
    """What a consumer honours. ``sites`` is a set of site names, or a predicate over them; ``None`` fields mean any.

    A consumer publishes it as the ``treatments`` section of its ``support_record`` document
    (:class:`venngram.support.SupportRecord`), so a treatment can be checked against it without the consumer installed;
    :meth:`from_mapping` reads that section:

    .. code-block:: yaml

        ops: [add, scale]
        targets: [units]                  # default: every activation target
        tokens: [all, prompt]             # default: [all]
        values: [dose, doses]             # default: [dose, doses]
        transforms: [statistic]           # default: none
        sites: [mlp.out.hook_in, "blocks.*"]   # names or fnmatch patterns; default: any
        bases: [unfolded]                 # default: any
        passes: true                      # default: false

    ``of`` lists what its ops may act on: ``value`` (default) and, for a consumer that acts on the backward pass,
    ``grad`` (a target set with ``of: grad``). A parameter target (``param``, ``param_units``: a treatment's
    ``weights`` section) is declared in ``targets``. ``gradient_ops`` lists the ops it applies to parameter gradients (a
    treatment's ``gradients`` section, on targets it declares), and ``readouts`` the reductions it computes a readout
    with (:mod:`venngram.readouts`); none of either by default. ``routes`` lists the path waypoint kinds its route
    resolver places (:mod:`venngram.paths`); none by default. ``passes`` says whether it binds a stage to one execution
    visit (a stage's ``visit``): a consumer that edits every call of a module leaves it false, and a treatment with such
    a stage is refused rather than applied at every pass.
    """

    ops: frozenset[str]
    targets: frozenset[str] = frozenset(ACTIVATION_TARGETS)
    tokens: frozenset[str] = frozenset({"all"})
    values: frozenset[str] = frozenset({"dose", "doses"})
    transforms: frozenset[str] = frozenset()
    sites: frozenset[str] | Callable[[str], bool] | None = None
    bases: frozenset[str] | None = None
    name: str | None = None
    of: frozenset[str] = frozenset({"value"})
    gradient_ops: frozenset[str] = frozenset()
    readouts: frozenset[str] = frozenset()
    routes: frozenset[str] = frozenset()
    """The waypoint kinds its route resolver places (:data:`venngram.paths.WAYPOINT_KINDS`: ``address``,
    ``graph_nodes``, ``anchor``); a path op on a path using another is refused. None by default."""
    passes: bool = False
    """Whether it applies a stage at the one execution visit the stage names (:class:`venngram.treatment.Visit`)."""

    def site_ok(self, site: str) -> bool:
        if self.sites is None:
            return True
        if callable(self.sites):
            return self.sites(site)
        return site in self.sites or any(fnmatch.fnmatchcase(site, p) for p in self.sites if _GLOB.search(p))

    @classmethod
    def from_mapping(cls, doc: Any, *, source: str = "<inline>") -> "Support":
        """Read the ``treatments`` section of a support record, refusing a malformed one by name (a whole
        ``support_record`` document is read by :meth:`venngram.support.SupportRecord.from_mapping`).

        Raises:
            ValueError: If the section is not a mapping, has unknown keys, or names a target, token scope or value
                source venngram does not define.
        """
        if not isinstance(doc, Mapping):
            raise ValueError(f"{source}: a `treatments` section is a mapping, got {type(doc).__name__}.")
        if "kind" in doc or "schema_version" in doc:
            raise ValueError(f"{source}: this is a whole document, not a `treatments` section; read a "
                             "`kind: support_record` document with `venngram.support.SupportRecord.from_mapping`.")
        unknown = set(doc) - {"name", "ops", "passes", *_SUPPORT_FIELDS}
        if unknown:
            raise ValueError(f"{source}: unknown `treatments` section keys {sorted(unknown)}.")
        if "ops" not in doc:
            raise ValueError(f"{source}: a `treatments` section lists the `ops` its consumer honours.")
        fields: dict[str, Any] = {}
        for key in ("ops", *_SUPPORT_FIELDS):
            if key not in doc:
                continue
            raw = doc[key]
            if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
                raise ValueError(f"{source}: `{key}` is a list of names, got {raw!r}.")
            allowed = _SUPPORT_FIELDS.get(key)
            bad = sorted(set(raw) - set(allowed)) if allowed else []
            if bad:
                raise ValueError(f"{source}: `{key}` names {bad}, which venngram does not define (known: "
                                 f"{list(allowed or ())}).")
            fields[key] = frozenset(raw)
        if "passes" in doc:
            if not isinstance(doc["passes"], bool):
                raise ValueError(f"{source}: `passes` is true or false, got {doc['passes']!r}.")
            fields["passes"] = doc["passes"]
        name = doc.get("name")
        return cls(**fields, name=str(name) if name is not None else None)


#: Support record fields beyond ``ops``, with the names each may take (``None``: any name).
_SUPPORT_FIELDS: dict[str, tuple[str, ...] | None] = {"targets": TARGETS, "tokens": TOKEN_SCOPES,
                                                      "values": VALUE_SOURCES, "transforms": None, "sites": None,
                                                      "bases": None, "of": OF, "gradient_ops": None,
                                                      "readouts": None, "routes": WAYPOINT_KINDS}
_GLOB = re.compile(r"[*?\[]")


def check_support(treatment: Any, support: Support) -> list[str]:
    """Every way ``treatment`` (a :class:`venngram.treatment.Treatment`) asks for something ``support`` does not
    honour."""
    out: list[str] = []
    for j, op in enumerate(getattr(treatment, "weights", ())):
        at = f"weights op {j} (`{op.op}`)"
        if op.op not in support.ops:
            out.append(f"{at}: the op is not supported (supported: {sorted(support.ops)})")
        if op.target_kind(treatment.book) not in support.targets:
            out.append(f"{at}: target `{op.target_kind(treatment.book)}` is not supported")
        out += _value_and_operand(op, treatment, support, at)
    for j, op in enumerate(getattr(treatment, "gradients", ())):
        at = f"gradients op {j} (`{op.op}`)"
        if op.op not in support.gradient_ops:
            out.append(f"{at}: the op is not applied to parameter gradients (`gradient_ops`: "
                       f"{sorted(support.gradient_ops)})")
        if op.target_kind(treatment.book) not in support.targets:
            out.append(f"{at}: target `{op.target_kind(treatment.book)}` is not supported")
        if op.target_kind(treatment.book) == "path":
            sets = treatment.book.sets()
            used = frozenset().union(*(waypoint_kinds(p) for p in paths(sets[op.target], sets)))
            if used - support.routes:
                out.append(f"{at}: its path uses the waypoint kinds {sorted(used - support.routes)}, which this "
                           f"consumer's route resolver does not place (`routes`: {sorted(support.routes)})")
            continue
        out += _value_and_operand(op, treatment, support, at)
    for where, readout in [("readout", getattr(treatment, "readout", None))] + [
            (f"stage {i} ({s.site}) readout", s.readout) for i, s in enumerate(treatment.stages)]:
        for k, term in enumerate(readout.terms if readout is not None else ()):
            if term.reduce not in support.readouts:
                out.append(f"{where} term {k}: reduction `{term.reduce}` is not computed (`readouts`: "
                           f"{sorted(support.readouts)})")
    for i, stage in enumerate(treatment.stages):
        where = f"stage {i} ({stage.site})"
        if not support.site_ok(stage.site):
            out.append(f"{where}: the site `{stage.site}` is not one this consumer reaches")
        visit = getattr(stage, "visit", None)
        if visit is not None and not support.passes:
            out.append(f"{where}: it applies at pass {visit.passes} of layers {list(visit.layers)} alone, and this "
                       "consumer does not bind a stage to an execution pass (`passes` is false)")
        for j, op in enumerate(stage.ops):
            if getattr(op, "graph", None) is not None:
                continue  # a graph op is checked against a `circuits` section's `subsets`
            at = f"{where} op {j} (`{op.op}`)"
            tokens = (op.tokens or stage.tokens).kind
            if op.op not in support.ops:
                out.append(f"{at}: the op is not supported (supported: {sorted(support.ops)})")
            if op.target_kind(treatment.book) not in support.targets:
                out.append(f"{at}: target `{op.target_kind(treatment.book)}` is not supported")
            of = op.target_of(treatment.book)
            if of not in support.of:
                out.append(f"{at}: target set `{op.target}` addresses `of: {of}`, which this consumer does not act on "
                           f"(it declares {sorted(support.of)})")
            if tokens not in support.tokens:
                out.append(f"{at}: token scope `{tokens}` is not supported")
            out += _value_and_operand(op, treatment, support, at)
    return out


def _value_and_operand(op: Any, treatment: Any, support: Support, at: str) -> list[str]:
    out: list[str] = []
    if op.value is not None:
        if op.value.source not in support.values:
            out.append(f"{at}: value source `{op.value.source}` is not supported")
        for t in op.value.transform:
            if t.name not in support.transforms:
                out.append(f"{at}: transform `{t.name}` is not supported")
    if op.operand is not None and support.bases is not None and treatment.operands[op.operand].kind != "delta":
        basis = treatment.operands[op.operand].basis  # a weight patch is in the tensor's own coordinates, not a basis
        if basis not in support.bases:
            out.append(f"{at}: operand `{op.operand}` is in basis `{basis}`, which is not supported")
    return out


__all__ = [
    "ACTIVATION_TARGETS",
    "ALIASES",
    "check_ops",
    "check_support",
    "check_transforms",
    "CORE_OPS",
    "COMPOSITION",
    "TABLE_TRANSFORMS",
    "OPERAND_KINDS",
    "OPS",
    "op_cases",
    "op_spec_from_mapping",
    "op_spec_to_mapping",
    "OP_SPECS_SCHEMA_VERSION",
    "OpCase",
    "OpSpec",
    "PATH_TARGETS",
    "PARAM_TARGETS",
    "ParamSpec",
    "read_op_specs",
    "register_op",
    "register_transform",
    "Support",
    "TARGETS",
    "VALUE_TARGETS",
    "TOKEN_SCOPES",
    "Transform",
    "TransformCase",
    "TRANSFORM_MEANINGS",
    "TransformMember",
    "transform_cases",
    "TRANSFORMS",
    "VALUE_SOURCES",
    "write_op_specs",
]
