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
Verifying a Map
^^^^^^^^^^^^^^^

Deterministic checks that a component map describes an architecture, run without downloading weights: a meta-device
model built from the configuration carries every check but the last, which runs a forward on a small random-init model
of the same architecture.

- **exists**: every row's module exists for every layer it covers
  (:func:`~venngram.maps.check.check_map_against_model`);
- **partition**: every parameter is located at a component, and no two rows name the same module. A coarse map passes
  this trivially, which is why it is not the only check;
- **shapes**: the widths each row's module must have, as expressions over meanings read from the configuration (under
  grouped-query attention ``attn.q`` and ``attn.k`` differ, so a swap fails);
- **order**: forward pre-hooks on the modules no other mapped module sits under record when each component starts,
  and every order chain is checked where its components fired, which catches swapped labels that widths cannot
  (``ln1`` for ``ln2``);
- **layout**: every row's recorded ``layout`` is the one its module's weight has
  (:func:`measure_layout`). A row that records none is counted, not failed: a unit along its tensor's axis is then
  refused where it is asked for. :func:`with_layouts` records the measured layouts into a map document.
- **execution**: a map with an ``execution`` section declares the weight-layer depth the model has, and every site's
  module exists. Given a forward (:func:`check_execution` with ``run``), it also observes the calls: the layer visits
  in order, each module's call count, the visit each bound call runs at and that each site's path reaches a tensor;
- **unit_block**: when a map records head sizes, each size divides its projection's unit-axis width
  and agrees with the measured size where available. The query and output head counts must match, as must the key
  and value head counts. Query heads must divide into equal groups over key/value heads.

What the shapes and order checks expect is data, not code: a rule set (:mod:`~venngram.maps.rules`), layered from the
bundled ``core`` set, the map's own ``verification:`` section and any the caller passes. So a map for an architecture
nobody anticipated states its own widths and orders, or removes a core rule that does not hold for it. A rule applies
only where the map names its component and the configuration states what it needs; a map is verified as far as its
rules reach and reported ``partial``, never failed for what nothing claims.

A report produces a verification record (:meth:`VerificationReport.record`): every check, the rule sets applied, the
order observed in the first block of each stack that ran, the configuration's fingerprint, venngram's version and the
date. The observed order is evidence a later run is compared against without any rule (``verify(..., against=record)``,
the **against_record** check).

Building a model from a configuration needs ``transformers`` (the ``hf`` extra); a model passed in directly does not.

.. warning:: This is an experimental API and may change in a future release.
"""
import argparse
import copy
import datetime
import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
import yaml
from torch import nn

from venngram.__about__ import __version__
from venngram.errors import NewerSchemaError
from venngram.maps.check import check_map_against_model, MapProblem, stack_length, submodule
from venngram.maps.rules import config_field, core_rules, evaluate, layered, RuleSet, Unstated
from venngram.maps.schema import (ATTENTION_PROJECTIONS, component_map_for, ComponentMap, from_document,
                                  load_component_map, PRIMARY_STACK)
from venngram.maps.structure import head_size, map_for, MapStructure
from venngram.maps.structure import unit_width as _unit_width
from venngram.resolve import component_matches

#: The schema of a verification record.
RECORD_SCHEMA_VERSION = 1


def read_record(doc: Any, source: str = "<record>") -> dict[str, Any]:
    """A stored verification record, checked against the schemas this venngram reads (keys it does not know are
    ignored: a record is descriptive).

    Raises:
        NewerSchemaError: If the record's schema is newer than this venngram reads.
        ValueError: If the record is unversioned, of a schema older than any this venngram reads, or names no
            architecture.
    """
    if not isinstance(doc, dict):
        raise ValueError(f"{source}: a verification record is a mapping, got {type(doc).__name__}.")
    version = doc.get("schema_version")
    if version is None:
        raise ValueError(f"{source}: the verification record has no `schema_version`; one written by venngram states "
                         f"it (this venngram writes {RECORD_SCHEMA_VERSION}).")
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError(f"{source}: `schema_version` is an integer, got {version!r}.")
    if version > RECORD_SCHEMA_VERSION:
        raise NewerSchemaError(f"{source}: verification record schema {version} is newer than this venngram reads "
                               f"({RECORD_SCHEMA_VERSION}); upgrade venngram to read it.",
                               kind="verification_record", version=version, newest=RECORD_SCHEMA_VERSION)
    if version < 1:
        raise ValueError(f"{source}: verification record schema {version} is older than any this venngram reads "
                         f"(1 to {RECORD_SCHEMA_VERSION}).")
    if not isinstance(doc.get("architecture"), str) or not doc["architecture"]:
        raise ValueError(f"{source}: the verification record names no `architecture`.")
    return doc


@dataclass(frozen=True)
class CheckResult:
    """One check's outcome: ``passed``, ``failed`` or ``skipped``, its problems, and what it covered or why it was
    skipped."""

    name: str
    status: str
    problems: tuple[MapProblem, ...] = ()
    note: str = ""
    detail: dict[str, Any] = field(default_factory=dict)
    """Evidence beyond pass or fail (the order check's observed order)."""


@dataclass(frozen=True)
class VerificationReport:
    """Every check's result for one map against one architecture."""

    architecture: str
    checks: tuple[CheckResult, ...]
    config: dict[str, Any] = field(default_factory=dict)
    """Where the configuration came from (``source``) and its fingerprint (``sha256``)."""
    rules: tuple[str, ...] = ()
    """The rule sets applied, in layering order."""

    @property
    def status(self) -> str:
        """``failed`` if any check failed, ``partial`` if any was skipped, else ``verified``."""
        statuses = {c.status for c in self.checks}
        return "failed" if "failed" in statuses else "partial" if "skipped" in statuses else "verified"

    @property
    def passed(self) -> bool:
        """Whether no check failed."""
        return self.status != "failed"

    def check(self, name: str) -> CheckResult:
        """The result of the check ``name``."""
        return next(c for c in self.checks if c.name == name)

    def problems(self) -> list[MapProblem]:
        """Every problem of every check."""
        return [p for c in self.checks for p in c.problems]

    def record(self) -> dict[str, Any]:
        """The verification record: a plain mapping, safe to write as YAML or JSON."""
        return {
            "schema_version": RECORD_SCHEMA_VERSION,
            "architecture": self.architecture,
            "status": self.status,
            "checks": {c.name: {"status": c.status, "note": c.note, "problems": [str(p) for p in c.problems],
                                **c.detail} for c in self.checks},
            "rules": list(self.rules),
            "config": dict(self.config),
            "venngram_version": __version__,
            "date": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }

    def __str__(self) -> str:
        lines = [f"{self.architecture}: {self.status}"]
        for c in self.checks:
            lines.append(f"  {c.name}: {c.status}" + (f" ({c.note})" if c.note else ""))
            lines += [f"    {p}" for p in c.problems]
        return "\n".join(lines)


def rules_for(cmap: ComponentMap, rules: Iterable[Any] = (), *, core: bool = True) -> RuleSet:
    """The rule set verifying ``cmap``: the core set (unless ``core`` is false), the map's own ``verification:``
    section, then ``rules`` (rule sets, documents or paths), each layered over the last."""
    return layered(core_rules() if core else None, cmap.verification, *rules)


def _stack_config(config: Any, stack: str) -> Any | None:
    if stack == PRIMARY_STACK:
        return getattr(config, "text_config", None) or config
    return getattr(config, f"{stack}_config", None)


def _measure(module: Any, what: str) -> int | None:
    """A module's width: ``in``/``out`` of a projection (``nn.Linear``'s, or a transposed ``Conv1D``'s, as GPT-2's), or
    its weight's ``rows``, ``numel`` or ``ndim``; ``None`` when the module has no such width."""
    weight = getattr(module, "weight", None)
    if what in ("in", "out"):
        if isinstance(getattr(module, "in_features", None), int) and isinstance(getattr(module, "out_features", None),
                                                                               int):
            return module.in_features if what == "in" else module.out_features
        if isinstance(getattr(module, "nf", None), int) and weight is not None and weight.dim() == 2:
            return int(weight.shape[0 if what == "in" else 1])
        return None
    if not isinstance(weight, torch.Tensor):
        return None
    if what == "rows":
        return int(weight.shape[0]) if weight.dim() >= 1 else None
    return weight.numel() if what == "numel" else weight.dim()


def measure_layout(module: Any) -> str | None:
    """How ``module``'s two-dimensional weight lays out its sides: ``out_in`` (``nn.Linear``), ``in_out`` (GPT-2's
    transposed ``Conv1D``, ``nn.Embedding``), or ``None`` when it has no weight whose sides can be told apart.

    >>> measure_layout(nn.Linear(3, 5)), measure_layout(nn.Embedding(7, 3)), measure_layout(nn.LayerNorm(3))
    ('out_in', 'in_out', None)
    """
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2:
        return None
    shape = tuple(weight.shape)
    sides = ((getattr(module, "in_features", None), getattr(module, "out_features", None)),  # nn.Linear
             (getattr(module, "num_embeddings", None), getattr(module, "embedding_dim", None)),  # nn.Embedding
             (getattr(module, "nx", None), getattr(module, "nf", None)))  # Conv1D: weight is [nx, nf]
    for (n_in, n_out), declared in zip(sides, ("out_in", "in_out", "in_out")):
        if isinstance(n_in, int) and isinstance(n_out, int):
            # the module says which side is which; the shape must agree with what its type stores
            expect = (n_out, n_in) if declared == "out_in" else (n_in, n_out)
            return declared if shape == expect else None
    return None


def _row_modules(cmap: ComponentMap, model: nn.Module) -> Iterable[tuple[str, int | None, Any]]:
    """Every (row key, layer, module) the map places in ``model``, for the layers each row covers."""
    for key, entry in cmap.components.items():
        k = cmap.key(key)
        template = cmap.block_template(k.stack or PRIMARY_STACK)
        depth = stack_length(model, template) if k.in_block and template else 0
        for layer in [i for i in range(depth) if entry.layers is None or entry.layers.covers(i)] if k.in_block \
                else [None]:
            module = submodule(model, entry.module if layer is None else entry.module.replace("{i}", str(layer)))
            if module is not None:
                yield key, layer, module


def check_layout(cmap: ComponentMap, model: nn.Module) -> CheckResult:
    """The **layout** check: every recorded row ``layout`` is the one :func:`measure_layout` finds on its module."""
    problems: list[MapProblem] = []
    checked = unrecorded = 0
    for key, layer, module in _row_modules(cmap, model):
        declared, measured = cmap.components[key].layout, measure_layout(module)
        if declared is None:
            unrecorded += measured is not None
            continue
        checked += 1
        if measured is None:
            problems.append(MapProblem(key, layer, f"records layout {declared}, but its module has no weight whose "
                                       "sides can be told apart"))
        elif measured != declared:
            problems.append(MapProblem(key, layer, f"records layout {declared}, its weight is {measured}"))
    note = f"{checked} layouts checked" + (f", {unrecorded} two-dimensional weights record none" if unrecorded else "")
    return CheckResult("layout", "failed" if problems else "passed", tuple(problems), note)


def _measure_unit_block(cmap: ComponentMap, model: nn.Module, key: str, layer: int | None,
                        module: Any, width: int) -> int | None:
    loc = cmap.key(key)
    if loc.component not in ATTENTION_PROJECTIONS:
        return None
    attention = cmap.module_for("attn", layer, loc.stack)
    if attention is None:
        path = cmap.components[key].module
        if layer is not None:
            path = path.replace("{i}", str(layer))
        attention = path.rpartition(".")[0]
    owner = submodule(model, attention)
    return head_size(loc.component, (module, owner, getattr(owner, "config", None)), width)


def check_unit_blocks(cmap: ComponentMap, model: nn.Module) -> CheckResult:
    """Validate recorded head sizes, projection widths and grouped-query head counts."""
    problems: list[MapProblem] = []
    counts: dict[tuple[str | None, int | None], dict[str, tuple[str, int, int]]] = {}
    checked = 0
    for key, layer, module in _row_modules(cmap, model):
        entry = cmap.components[key]
        size = entry.unit_block
        if size is None:
            continue
        checked += 1
        loc = cmap.key(key)
        width = _unit_width(module, loc.component, entry.layout)
        if type(size) is not int or size <= 0 or width is None or width <= 0 or width % size:
            problems.append(MapProblem(key, layer, f"unit-axis width {width} cannot be divided into `unit_block` "
                                       f"of {size}"))
            continue
        measured = _measure_unit_block(cmap, model, key, layer, module, width)
        if measured is not None and measured != size:
            problems.append(MapProblem(key, layer, f"records `unit_block` {size}, but its measured size is {measured}"))
        counts.setdefault((loc.stack, layer), {})[loc.component] = (key, width // size, size)
    for (_stack, layer), projections in counts.items():  # head counts agree; a head's width may differ by projection
        queries = [projections[c] for c in ("attn.q", "attn.o") if c in projections]
        keys_values = [projections[c] for c in ("attn.k", "attn.v") if c in projections]
        for pair in (queries, keys_values):
            if len(pair) == 2 and pair[0][1] != pair[1][1]:
                key, count, size = pair[0]
                peer, peer_count, peer_size = pair[1]
                problems.append(MapProblem(key, layer, f"its {count} heads of width {size} do not match "
                                           f"{peer}'s {peer_count} heads of width {peer_size}"))
        if "attn.v" in projections and "attn.o" in projections \
                and projections["attn.v"][2] != projections["attn.o"][2]:  # o reads the heads v writes
            key, count, size = projections["attn.o"]
            v_key, _, v_size = projections["attn.v"]
            problems.append(MapProblem(key, layer, f"its heads of width {size} do not match the width {v_size} of "
                                       f"{v_key}'s heads, which it reads"))
        for key, query, q_size in queries:
            for kv_key, kv, kv_size in keys_values:
                if query % kv:
                    problems.append(MapProblem(key, layer, f"its {query} heads of width {q_size} cannot be grouped "
                                               f"over {kv_key}'s {kv} heads of width {kv_size}"))
    return CheckResult("unit_block", "failed" if problems else "passed", tuple(problems),
                       f"{checked} head block sizes checked")


def with_layouts(doc: Any, model: nn.Module, source: str = "<document>") -> dict[str, Any]:
    """``doc`` with measured weight layouts and attention head sizes recorded where they can be determined.

    This is how the map builder records layouts, so a published map never states one by hand. A row whose module has
    no measurable weight records none; a row whose layers disagree is refused, since one row has one layout.

    Raises:
        ValueError: If the document is malformed, or a row's modules measure different layouts on different layers.
    """
    out = copy.deepcopy(doc)
    cmap = from_document(out, source)
    found: dict[str, set[str]] = {}
    blocks: dict[str, set[int | None]] = {}
    for key, layer, module in _row_modules(cmap, model):
        measured = measure_layout(module)
        if measured is not None:
            found.setdefault(key, set()).add(measured)
        component = cmap.key(key).component
        if component in ATTENTION_PROJECTIONS:
            width = _unit_width(module, component, measured)
            size = _measure_unit_block(cmap, model, key, layer, module, width) if width is not None else None
            blocks.setdefault(key, set()).add(size)
    for key, layouts in found.items():
        if len(layouts) > 1:
            raise ValueError(f"{source}: component {key!r} measures layouts {sorted(layouts)} on different layers; "
                             "one row has one layout, so split it by `layers`")
        out["components"][key]["layout"] = layouts.pop()
    for key, sizes in blocks.items():
        known = sizes - {None}
        if len(known) > 1:
            raise ValueError(f"{source}: component {key!r} measures different `unit_block` sizes on different layers")
        if None not in sizes:
            out["components"][key]["unit_block"] = known.pop()
    from_document(out, source)
    return out


def check_shapes(cmap: ComponentMap, model: nn.Module, config: Any, rules: RuleSet | None = None) -> CheckResult:
    """The **shapes** check: every width ``rules`` expects of a row's module, wherever the configuration states it."""
    rules = rules if rules is not None else rules_for(cmap)
    if config is None:
        return CheckResult("shapes", "skipped", note="no configuration to read widths from")
    problems: list[MapProblem] = []
    checked = unstated = 0
    for stack in cmap.stack_names():
        cfg, template = _stack_config(config, stack), cmap.block_template(stack)
        if cfg is None:
            continue
        value, depth = rules.resolver(cfg), stack_length(model, template) if template else 0
        for key, entry in cmap.components.items():
            k = cmap.key(key)
            spec = rules.widths_for(k.component, entry.kind) if (k.stack or PRIMARY_STACK) == stack else {}
            layers = [None] if not k.in_block else [i for i in range(depth)
                                                     if entry.layers is None or entry.layers.covers(i)]
            for layer in layers if spec else ():
                module = submodule(model, entry.module if layer is None else entry.module.replace("{i}", str(layer)))
                for what, expr in spec.items() if module is not None else ():  # the exists check names a missing one
                    try:
                        expected = evaluate(expr, value)
                    except Unstated:
                        unstated += 1
                        continue
                    actual = _measure(module, what)
                    if actual is None:
                        continue
                    checked += 1
                    if actual != expected:
                        problems.append(MapProblem(key, layer, f"{what} is {actual}, the rules expect {expected} "
                                                   f"({expr})"))
    note = f"{checked} widths checked" + (f", {unstated} not stated by the configuration" if unstated else "")
    if not checked:
        return CheckResult("shapes", "skipped", note=f"no width the rules expect could be measured; {note}")
    return CheckResult("shapes", "failed" if problems else "passed", tuple(problems), note)


def check_partition(cmap: ComponentMap, model: nn.Module) -> CheckResult:
    """The **partition** check: every parameter is located at a component, and no two rows name one module."""
    structure = MapStructure(model, cmap)
    if structure.refusal is not None:
        return CheckResult("partition", "failed", (MapProblem("map", None, structure.refusal.reason),))
    problems = [MapProblem(name, structure.locate(name).layer, "is located at no component")
                for name, _ in model.named_parameters() if structure.locate(name).component is None]
    owners: dict[str, str] = {}
    for key, entry in cmap.components.items():
        k = cmap.key(key)
        depth = structure.depth(k.stack) if k.in_block else None
        for layer in (range(depth) if isinstance(depth, int) else ()) if k.in_block else (None,):
            if entry.layers is not None and layer is not None and not entry.layers.covers(layer):
                continue
            path = entry.module if layer is None else entry.module.replace("{i}", str(layer))
            if path in owners:
                problems.append(MapProblem(key, layer, f"names {path!r}, which {owners[path]!r} already names"))
            owners[path] = key
    total = sum(1 for _ in model.parameters())
    return CheckResult("partition", "failed" if problems else "passed", tuple(problems), f"{total} parameters")


def check_execution(cmap: ComponentMap, model: nn.Module, run: Callable[[nn.Module], Any] | None = None) -> CheckResult:
    """Verify the execution map's weight-layer depth and all of its hook module paths and, given ``run``, the calls.

    With ``run``, ``run(model)`` performs one forward (of a small, randomly initialized instance with the
    architecture's layer count, loops and module classes) while hooks record every call of the weight layers' modules
    and of each site's module, in order. The map is refused when the observed (layer, pass) sequence differs from its
    visits, when a module is called more or fewer times than its timeline binds, when a bound call starts outside its
    visit, or when a site's path does not reach a tensor. A call belongs to the visit whose layer call is the first to
    end after the call starts, so work done for a layer before it is entered (a message computed for it) counts toward
    that layer's visit. Each module reports its first mismatch, the modules in forward order. A call index is the whole
    address of a visit on a looped model, so a timeline off by one call edits the wrong pass with no error anywhere:
    this is the check that rules that out.
    """
    execution = cmap.execution
    if execution is None:
        return CheckResult("execution", "skipped", note="no execution map")
    problems = []
    depth = MapStructure(model, cmap).depth()
    if execution.depth != depth:
        problems.append(MapProblem("execution", None, f"declares {execution.depth} weight layers, model has {depth}"))
    paths = {site.module for site in execution.sites}
    for path in sorted(paths):
        if not isinstance(submodule(model, path), nn.Module):
            problems.append(MapProblem(path, None, "execution site module does not exist"))
    note = f"{len(paths)} hook modules for {len(execution.visits)} declared layer visits"
    if run is None or problems:
        return CheckResult("execution", "failed" if problems else "passed", tuple(problems), note)
    template = cmap.block_template()
    if template is None:
        return CheckResult("execution", "failed", (MapProblem("execution", None, "the map has no `blocks.{i}` row, so "
                                                              "its layer visits cannot be observed"),), note)
    blocks = {template.replace("{i}", str(layer)): layer for layer in range(execution.depth)}
    missing = sorted(p for p in blocks if not isinstance(submodule(model, p), nn.Module))
    if missing:
        return CheckResult("execution", "failed", tuple(MapProblem(p, None, "weight layer module does not exist")
                                                        for p in missing), note)
    try:
        calls = _record_calls(model, run, set(blocks) | paths, execution.sites)
    except Exception as err:  # the caller asked for the forward, so one that fails is a failed check, not a skip
        return CheckResult("execution", "failed", (MapProblem("execution", None, f"the forward failed: "
                                                              f"{type(err).__name__}: {err}"[:300]),), note)
    problems = _call_problems(execution, blocks, calls)
    return CheckResult("execution", "failed" if problems else "passed", tuple(problems),
                       f"{note}; {sum(len(c) for p, c in calls.items() if p in paths)} calls observed")


@dataclass
class _Call:
    """One observed module call: when it started and ended (ticks of one clock) and whether each bound site's path
    reached a tensor."""

    index: int
    start: int
    end: int = -1
    unreadable: list[str] = field(default_factory=list)


def _record_calls(model: nn.Module, run: Callable[[nn.Module], Any], paths: set[str],
                  sites: Sequence[Any]) -> dict[str, list[_Call]]:
    """Run ``run(model)`` once with hooks on ``paths``, returning each module's calls in order."""
    calls: dict[str, list[_Call]] = {p: [] for p in paths}
    open_calls: dict[str, list[_Call]] = {p: [] for p in paths}
    bound: dict[tuple[str, int], list[Any]] = {}
    for site in sites:
        bound.setdefault((site.module, site.call_index), []).append(site)
    tick = iter(range(1 << 62))

    def read(path: str, call: _Call, index: int, hook: str, value: Any) -> None:
        for site in bound.get((path, index), ()):
            if site.hook != hook:
                continue
            try:
                found = site.read(value)
            except (IndexError, TypeError, KeyError, RuntimeError) as err:
                call.unreadable.append(f"`{site.point}` path {list(site.path)} fails: {type(err).__name__}: {err}")
                continue
            if not isinstance(found, torch.Tensor):
                call.unreadable.append(f"`{site.point}` path {list(site.path)} reaches a {type(found).__name__}, "
                                       "not a tensor")

    def before(path: str):
        def hook(_m, args):
            call = _Call(len(calls[path]), next(tick))
            calls[path].append(call)
            open_calls[path].append(call)
            read(path, call, call.index, "input", args)
        return hook

    def after(path: str):
        def hook(_m, _args, output):
            call = open_calls[path].pop()
            call.end = next(tick)
            read(path, call, call.index, "output", output)
        return hook

    handles = []
    for path in sorted(paths):
        module = submodule(model, path)
        assert isinstance(module, nn.Module)  # check_execution refused a missing module before this runs
        handles += [module.register_forward_pre_hook(before(path)), module.register_forward_hook(after(path))]
    try:
        with torch.no_grad():
            run(model)
    finally:
        for handle in handles:
            handle.remove()
    return calls


def _call_problems(execution: Any, blocks: dict[str, int], calls: dict[str, list[_Call]]) -> list[MapProblem]:
    """Compare the observed calls with the map's visits and site timelines (see :func:`check_execution`)."""
    passes: dict[int, int] = {}
    observed = []
    for start, end, layer in sorted((c.start, c.end, blocks[p]) for p in blocks for c in calls[p]):
        passes[layer] = passes.get(layer, 0) + 1
        observed.append((layer, passes[layer], end))
    declared = [(v.layer, v.pass_number) for v in execution.visits]
    for step in range(max(len(declared), len(observed))):
        want = declared[step] if step < len(declared) else None
        got = observed[step][:2] if step < len(observed) else None
        if want != got:
            seen = "nothing" if got is None else f"layer {got[0]} pass {got[1]}"
            wanted = "no further visit" if want is None else f"layer {want[0]} pass {want[1]}"
            return [MapProblem("execution", None, f"visit {step} declares {wanted}, the forward ran {seen}")]
    ends = [end for *_, end in observed]

    def visit_of(start: int) -> int | None:
        return next((step for step, end in enumerate(ends) if end > start), None)

    def order(step: int | None) -> int:
        return len(ends) if step is None else step

    def name(step: int | None) -> str:
        if step is None:
            return "after the last visit"
        visit = execution.visits[step]
        return f"at layer {visit.layer} pass {visit.pass_number}"

    by_module: dict[str, list[Any]] = {}
    for site in execution.sites:
        by_module.setdefault(site.module, []).append(site)
    found: list[tuple[int, MapProblem]] = []
    for path, sites in by_module.items():
        seen, problem = calls[path], None
        for site in sorted(sites, key=lambda s: (s.call_index, s.point)):
            i, step = site.call_index, site.visit.step if site.visit is not None else None
            if i >= len(seen):
                where = f" {name(step)}" if step is not None else ""
                problem = order(step), f"`{site.point}` binds call {i}{where}, the module ran only {len(seen)} times"
                break
            ran = visit_of(seen[i].start)
            if step is not None and ran != step:
                problem = step, f"`{site.point}` call {i} is bound {name(step)}, the forward ran it {name(ran)}"
                break
        bound = 1 + max(site.call_index for site in sites)
        if problem is None and len(seen) > bound:
            ran = visit_of(seen[bound].start)
            problem = order(ran), (f"ran {len(seen)} times in one forward, its timeline binds {bound} calls (call "
                                   f"{bound} runs {name(ran)})")
        unreadable = next((call for call in seen if call.unreadable), None)
        if problem is None and unreadable is not None:
            problem = (order(visit_of(unreadable.start)),
                       f"call {unreadable.index}: {'; '.join(unreadable.unreadable)}")
        if problem is not None:
            found.append((problem[0], MapProblem(path, None, problem[1])))
    return [problem for _, problem in sorted(found, key=lambda item: item[0])]


def _leaves(placed: dict[str, Any]) -> dict[str, Any]:
    """The placed modules inside a block that no other placed module sits under (a container's pre-hook fires before
    its children, so only leaves say when a component's own computation starts)."""
    containers = {p for q in placed for p in placed if p != q and q.startswith(f"{p}.")}
    return {p: loc for p, loc in placed.items() if p not in containers and loc.layer is not None and loc.component}


def check_order(cmap: ComponentMap, model: nn.Module, run: Callable[[nn.Module], Any],
                rules: RuleSet | None = None) -> CheckResult:
    """The **order** check: ``run(model)`` performs one forward while pre-hooks record when each mapped leaf component
    of every block first starts; each consecutive pair of groups in each order chain is checked where both fired in
    the same block."""
    rules = rules if rules is not None else rules_for(cmap)
    started: dict[tuple[str | None, int], dict[str, int]] = {}
    handles = []
    tick = iter(range(1 << 30))
    for path, loc in _leaves(MapStructure(model, cmap).placed()).items():
        module = submodule(model, path)
        if not isinstance(module, nn.Module):
            continue
        block, component = (loc.stack, int(loc.layer)), str(loc.component)

        def hook(_m, _a, block=block, component=component):
            started.setdefault(block, {}).setdefault(component, next(tick))
        handles.append(module.register_forward_pre_hook(hook))
    try:
        with torch.no_grad():
            run(model)
    except Exception as err:  # a model the default inputs cannot drive is a skipped check, not a failed map
        return CheckResult("order", "skipped", note=f"the forward failed: {type(err).__name__}: {err}"[:300])
    finally:
        for h in handles:
            h.remove()
    observed: dict[str, list[str]] = {}
    for (stack, _layer), times in sorted(started.items(), key=lambda kv: (kv[0][0] or "", kv[0][1])):
        observed.setdefault(stack or PRIMARY_STACK, sorted(times, key=times.__getitem__))
    problems, compared = [], 0
    for (stack, layer), times in sorted(started.items(), key=lambda kv: (kv[0][0] or "", kv[0][1])):
        for name, chain in rules.order.items():
            for earlier, later in zip(chain, chain[1:]):
                a = [c for c in times if any(component_matches(p, c) for p in earlier)]
                b = [c for c in times if any(component_matches(p, c) for p in later)]
                if not (a and b):
                    continue
                compared += 1
                last_a, first_b = max(a, key=times.__getitem__), min(b, key=times.__getitem__)
                if times[last_a] > times[first_b]:
                    where = f"{stack}.blocks.{{i}}" if stack else "blocks.{i}"
                    problems.append(MapProblem(f"{where}.{last_a}", layer, f"started after {first_b!r}, against "
                                               f"order chain {name!r} ({'/'.join(earlier)} before {'/'.join(later)})"))
    detail = {"observed_order": observed}
    if not compared:
        return CheckResult("order", "skipped", note="no order chain had both sides fire in one block", detail=detail)
    return CheckResult("order", "failed" if problems else "passed", tuple(problems),
                       f"{compared} ordered pairs over {len(started)} blocks", detail)


#: The small sizes :func:`tiny_config` sets, by meaning; the key-value head count keeps grouped queries grouped.
TINY: dict[str, int] = {"heads": 4, "head_dim": 8, "hidden": 32, "intermediate": 64}


def tiny_config(config: Any, layers: int = 4, rules: RuleSet | None = None) -> Any:
    """A copy of ``config`` small enough to run on a CPU, for the order check: the configuration fields ``rules`` (the
    core set by default) names for each :data:`TINY` meaning are set to its size, the key-value head count to 2 where
    the original groups its queries (4 otherwise), and the layer count to at most ``layers``. Nested ``*_config``
    sections are shrunk too; a field the configuration does not have is left alone."""
    rules = rules if rules is not None else core_rules()
    config = copy.deepcopy(config)
    for section in [config, *(v for k, v in vars(config).items() if k.endswith("_config") and v is not None)]:
        value = rules.resolver(section)
        try:
            grouped = value("kv_heads") < value("heads")
        except Unstated:
            grouped = False
        sizes = {**TINY, "kv_heads": 2 if grouped else TINY["heads"]}
        for meaning, size in sizes.items():
            for source in rules.config.get(meaning, ()):
                if isinstance(source, str) and config_field(section, source) is not None:
                    setattr(section, source, size)
        for name in ("num_hidden_layers", "n_layer", "num_layers"):
            n = config_field(section, name)
            if n is not None and n > layers:
                setattr(section, name, layers)
                if isinstance(getattr(section, "layer_types", None), list):
                    section.layer_types = section.layer_types[:layers]
    return config


def _build(config: Any, architecture: str, device: str) -> nn.Module:
    import transformers  # an optional dependency: building from a configuration needs it

    cls = getattr(transformers, architecture, None)
    if cls is None:
        raise KeyError(f"transformers has no class {architecture!r} to build the model from")
    with torch.device(device):
        return cls(config)


def default_inputs(model: nn.Module) -> None:
    """A forward of four tokens, for a model whose configuration states a vocabulary size."""
    config = getattr(model, "config", None)
    cfg = getattr(config, "text_config", None) or config
    vocab = config_field(cfg, "vocab_size") if cfg is not None else None
    if not vocab:
        raise ValueError("the model states no vocabulary size; pass `inputs`")
    model(input_ids=torch.randint(0, min(vocab, 32), (1, 4)))


def check_against(report_order: CheckResult, record: dict[str, Any], architecture: str) -> CheckResult:
    """The **against_record** check: the order this run observed equals the one a stored verification record observed
    (a later checkpoint or library release that reorders a block is caught without any order rule)."""
    if record.get("architecture") != architecture:
        return CheckResult("against_record", "failed", (MapProblem("record", None, f"is for "
                           f"{record.get('architecture')!r}, not {architecture!r}"),))
    expected = ((record.get("checks") or {}).get("order") or {}).get("observed_order")
    observed = report_order.detail.get("observed_order")
    if not expected or not observed:
        return CheckResult("against_record", "skipped", note="the record or this run observed no order")
    problems = tuple(MapProblem(f"stack {stack!r}", None, f"observed {observed.get(stack)}, the record observed "
                                f"{expected.get(stack)}")
                     for stack in sorted({*expected, *observed}) if expected.get(stack) != observed.get(stack))
    return CheckResult("against_record", "failed" if problems else "passed", problems,
                       f"record of {record.get('date', '?')}")


def _fingerprint(config: Any) -> str | None:
    to_dict = getattr(config, "to_dict", None)
    if to_dict is None:
        return None
    return hashlib.sha256(json.dumps(to_dict(), sort_keys=True, default=str).encode()).hexdigest()


def verify(target: Any, cmap: ComponentMap | None = None, *, architecture: str | None = None, config: Any = None,
           rules: Iterable[Any] = (), core: bool = True, inputs: Callable[[nn.Module], Any] | None = None,
           order: bool = True, against: dict[str, Any] | None = None) -> VerificationReport:
    """Verify a component map against an architecture.

    Args:
        target: A Hugging Face model id (only its configuration is fetched), a ``transformers`` configuration, or a
            model. A model is checked as it is; a configuration is built on the meta device.
        cmap: The map; looked up from ``architecture`` or the target (:func:`~venngram.maps.map_for`) when ``None``.
        architecture: The architecture class name, when the target does not state it.
        config: The configuration widths are read from, for a model without a ``config`` of its own (an object or a
            mapping).
        rules: Further rule sets (:class:`~venngram.maps.rules.RuleSet`, documents or paths), layered over the core set
            and the map's own section.
        core: Start from the bundled core rule set; ``False`` verifies against the map's and ``rules`` alone.
        inputs: Runs one forward of a model for the order check (``inputs(model)``); the default feeds four tokens.
            The order check runs on ``target`` itself when it is a model and ``inputs`` is given, and otherwise on a
            small random-init model built from the configuration (:func:`tiny_config`).
        order: Run the order check.
        against: A stored verification record (:meth:`VerificationReport.record`) whose observed order this run's must
            equal (the ``against_record`` check; needs ``order``). It is read with :func:`read_record` first.

    Returns:
        The report; :attr:`VerificationReport.passed` is false when any check failed.
    """
    if against is not None:
        against = read_record(against, "against")
    model, source = None, "module"
    if isinstance(target, str):
        from transformers import AutoConfig  # an optional dependency

        config, source = AutoConfig.from_pretrained(target), f"hf:{target}"
    elif isinstance(target, nn.Module):
        model, config = target, config if config is not None else getattr(target, "config", None)
    else:
        config, source = target, "config"
    if architecture is None and model is None:
        architecture = cmap.architecture if cmap is not None else (getattr(config, "architectures", None) or [None])[0]
    if cmap is None:
        cmap = map_for(model, architecture) if model is not None else component_map_for(str(architecture))
    arch = architecture or cmap.architecture
    ruleset = rules_for(cmap, rules, core=core)
    if model is None:
        model = _build(config, arch, "meta")
    checks = [CheckResult("exists", *_status(check_map_against_model(cmap, model))), check_partition(cmap, model),
              check_shapes(cmap, model, config, ruleset), check_layout(cmap, model)]
    if any(entry.unit_block is not None for entry in cmap.components.values()):
        checks.append(check_unit_blocks(cmap, model))
    if cmap.execution is not None:
        checks.append(check_execution(cmap, model))
    if order:
        checks.append(_order(cmap, target, config, arch, inputs, ruleset))
        if against is not None:
            checks.append(check_against(checks[-1], against, cmap.architecture))
    return VerificationReport(cmap.architecture, tuple(checks), {"source": source, "sha256": _fingerprint(config)},
                              ruleset.sources)


def _status(problems: list[MapProblem]) -> tuple[str, tuple[MapProblem, ...]]:
    return ("failed" if problems else "passed"), tuple(problems)


def _order(cmap: ComponentMap, target: Any, config: Any, arch: str, inputs: Callable[[nn.Module], Any] | None,
           rules: RuleSet) -> CheckResult:
    if isinstance(target, nn.Module) and inputs is not None:
        return check_order(cmap, target, inputs, rules)
    if config is None or not hasattr(config, "to_dict"):
        return CheckResult("order", "skipped", note="no configuration to build a small model from; pass `inputs`")
    try:
        small = _build(tiny_config(config, rules=rules), arch, "cpu").eval()
    except Exception as err:
        return CheckResult("order", "skipped", note=f"could not build a small model: {type(err).__name__}: {err}"[:300])
    return check_order(cmap, small, inputs or default_inputs, rules)


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m venngram.maps.verification <model id> [--map FILE] [--rules FILE ...] [--record FILE]
    [--against RECORD]``: exit 1 when a check fails, 2 when there is no map to verify."""
    parser = argparse.ArgumentParser(prog="python -m venngram.maps.verification", description=main.__doc__)
    parser.add_argument("model", help="a Hugging Face model id (only its configuration is fetched)")
    parser.add_argument("--map", help="a component map document (default: the registered or indexed one)")
    parser.add_argument("--architecture", help="the architecture class name, when the configuration lacks it")
    parser.add_argument("--rules", action="append", default=[], help="a rule set document to layer on (repeatable)")
    parser.add_argument("--no-core", action="store_true", help="do not start from the bundled core rule set")
    parser.add_argument("--record", help="write the verification record to this YAML file")
    parser.add_argument("--no-order", action="store_true", help="skip the forward-order check")
    parser.add_argument("--against", help="a stored verification record whose observed order this run's must equal")
    args = parser.parse_args(argv)
    cmap = load_component_map(args.map) if args.map else None
    against = None
    if args.against:
        with open(args.against, encoding="utf-8") as fh:
            against = read_record(yaml.safe_load(fh), args.against)
    try:
        report = verify(args.model, cmap, architecture=args.architecture, rules=args.rules, core=not args.no_core,
                        order=not args.no_order, against=against)
    except KeyError as err:
        print(f"{args.model}: {err.args[0]}", file=sys.stderr)
        return 2
    print(report)
    if args.record:
        with open(args.record, "w", encoding="utf-8") as fh:
            yaml.safe_dump(report.record(), fh, sort_keys=False)
    return 0 if report.passed else 1


__all__ = [
    "check_against",
    "check_execution",
    "check_layout",
    "check_unit_blocks",
    "check_order",
    "check_partition",
    "check_shapes",
    "CheckResult",
    "default_inputs",
    "measure_layout",
    "read_record",
    "RECORD_SCHEMA_VERSION",
    "rules_for",
    "TINY",
    "tiny_config",
    "verify",
    "VerificationReport",
    "with_layouts",
]

if __name__ == "__main__":
    sys.exit(main())
