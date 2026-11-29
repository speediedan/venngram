import types

import pytest
import torch
from torch import nn

from venngram import Location, ParamSpace, Refusal, select
from venngram import view as venngram_view
from venngram.maps import (check_map_against_model, component_map_for, ComponentMapModelMismatch, from_document,
                           map_for, MappedView, MapStructure, register,
                           validate_map_against_model)
from venngram.maps.overlay import overlays_for
from venngram.maps.schema import _REGISTRY, ComponentKey
from venngram.maps.transformer_lens import from_transformer_lens
from venngram.tuning import BoundView
from venngram.tuning.errors import TunableViewError

transformers = pytest.importorskip("transformers")

TEXT = dict(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=4)


def _gemma3_multimodal():
    return transformers.Gemma3Config(
        text_config=dict(TEXT), vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                                   num_attention_heads=4, image_size=28, patch_size=14,
                                                   vision_use_head=False),  # as the released checkpoints
        mm_tokens_per_image=4)


def _qwen3_5():
    text = dict(TEXT, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=4, linear_value_head_dim=4,
                full_attention_interval=2)  # layers: linear, full, linear
    return transformers.Qwen3_5Config(text_config=text, vision_config=dict(
        depth=2, hidden_size=16, intermediate_size=32, num_heads=4, out_hidden_size=16, num_position_embeddings=16,
        patch_size=4))


CONFIGS = {
    "LlamaForCausalLM": lambda: transformers.LlamaConfig(**TEXT),
    "Qwen3ForCausalLM": lambda: transformers.Qwen3Config(**TEXT),
    "Gemma2ForCausalLM": lambda: transformers.Gemma2Config(**TEXT),
    "Gemma3ForCausalLM": lambda: transformers.Gemma3TextConfig(**TEXT),
    "Gemma3ForConditionalGeneration": _gemma3_multimodal,
    "Qwen3_5ForConditionalGeneration": _qwen3_5,
    "GPT2LMHeadModel": lambda: transformers.GPT2Config(vocab_size=64, n_embd=16, n_layer=3, n_head=4, n_positions=32,
                                                       bos_token_id=0, eos_token_id=0),
    "OPTForCausalLM": lambda: transformers.OPTConfig(vocab_size=64, hidden_size=16, ffn_dim=32, num_hidden_layers=3,
                                                     num_attention_heads=4, word_embed_proj_dim=16,
                                                     max_position_embeddings=32),
}


def tiny(architecture: str, device: str = "meta") -> nn.Module:
    with torch.device(device):
        return getattr(transformers, architecture)(CONFIGS[architecture]())


def without_unit_blocks(doc: dict) -> dict:
    """A map document without its recorded head sizes (``unit_block``), which are its pinned checkpoint's."""
    import copy

    out = copy.deepcopy(doc)
    for row in out.get("components", {}).values():
        if isinstance(row, dict):
            row.pop("unit_block", None)
    return out


def measured_for(architecture: str, model: nn.Module | None = None):
    """The registry's map for ``architecture`` with its head sizes measured on ``model`` (a tiny one by default): a
    published map records its pinned checkpoint's head sizes, which a tiny model does not share, so a test that
    verifies the map on a tiny model measures them on that model, as the map builder would."""
    import yaml
    from pathlib import Path

    from venngram.maps.verification import with_layouts

    model = model if model is not None else tiny(architecture)
    doc = yaml.safe_load(Path(component_map_for(architecture).source).read_text(encoding="utf-8"))
    return from_document(with_layouts(without_unit_blocks(doc), model))


# A deliberately varied, bounded sample, independent of how many maps a registry contains.
SAMPLED_ARCHITECTURES = ("GPT2LMHeadModel", "LlamaForCausalLM", "Qwen3_5ForConditionalGeneration")


def test_a_wrong_map_is_refused_naming_every_problem():
    model = tiny("LlamaForCausalLM")
    wrong = component_map_for("OPTForCausalLM")
    problems = check_map_against_model(wrong, model)
    assert any("addresses no layer" in str(p) for p in problems)
    with pytest.raises(ComponentMapModelMismatch, match="OPTForCausalLM"):
        validate_map_against_model(wrong, model)


def test_a_layer_predicate_is_checked_both_ways():
    model = tiny("LlamaForCausalLM")
    doc = {"schema_version": 7, "architecture": "X", "components": {
        "blocks.{i}": {"module": "model.layers.{i}", "kind": "block"},
        "blocks.{i}.attn": {"module": "model.layers.{i}.self_attn", "kind": "attn", "layers": "odd"}}}
    problems = check_map_against_model(from_document(doc), model)
    assert [(p.row, p.layer) for p in problems] == [("blocks.{i}.attn", 0), ("blocks.{i}.attn", 2)]


@pytest.mark.parametrize("doc, match", [
    ({"architecture": "X", "components": {}}, "integer `schema_version`"),
    ({"schema_version": 99, "architecture": "X", "components": {}}, "newer than this venngram"),
    ({"schema_version": 7, "architecture": "X", "components": {"embed": {"module": "e", "kind": "nope"}}},
     "unknown component kind"),
    ({"schema_version": 7, "architecture": "X", "components": {"embed": {"module": "e", "kind": "embed",
                                                                          "layout": "rows"}}}, "`layout` is one of"),
    ({"schema_version": 7, "architecture": "X", "stacks": {"v": {"module": "v"}}, "components": {}},
     "needs a `module` template"),
    ({"schema_version": 7, "architecture": "X", "components": {"vision.blocks.{i}": {"module": "v.{i}",
                                                                                     "kind": "block"}}},
     "does not declare"),
    ({"schema_version": 7, "architecture": "X", "facts": {}, "components": {}}, "`facts` is named `properties`"),
    ({"schema_version": 7, "architecture": "X", "properties": {"sandwich_norms": "yes"}, "components": {}},
     "must be bool"),
])
def test_malformed_documents_are_refused_by_name(doc, match):
    with pytest.raises(ValueError, match=match):
        from_document(doc)


def test_keys_split_into_stack_and_component():
    assert ComponentKey.parse("blocks.{i}", ()) == ComponentKey(None, True, "")
    assert ComponentKey.parse("vision.embed", {"vision"}) == ComponentKey("vision", False, "embed")
    assert ComponentKey.parse("pos_embed", {"vision"}) == ComponentKey(None, False, "pos_embed")


def test_a_base_model_inside_a_task_head_is_located_without_its_prefix():
    model = tiny("LlamaForCausalLM").model  # the LlamaModel, whose own paths lack `model.`
    structure = MapStructure(model, component_map_for("LlamaForCausalLM"))
    assert structure.prefix == "model"
    assert structure.locate("layers.2.self_attn.q_proj.weight") == Location(layer=2, component="attn.q")
    assert structure.locate("norm.weight") == Location(component="ln_final")
    with pytest.raises(KeyError, match="Pass `architecture`"):
        map_for(nn.Linear(2, 2))


class _Wrapper(nn.Module):
    """A framework module carrying the mapped model under `model.`, with a steering vector of its own beside it."""

    def __init__(self, model: nn.Module, **others: nn.Module) -> None:
        super().__init__()
        self.model = model
        for name, module in others.items():
            self.add_module(name, module)
        self.steer = nn.Parameter(torch.zeros(16))


def test_a_map_is_mounted_under_a_wrapper_root():
    wrapper = _Wrapper(tiny("GPT2LMHeadModel", "cpu"))
    s = space(MappedView(wrapper, roles={"steer": "intervention:steer"}))  # the mount is found: the one mapped child
    assert MappedView(wrapper).structure().mount == "model"
    assert sorted(select("layers:-1: & component:attn.*", s)) == sorted(
        n for n, _ in wrapper.named_parameters() if n.startswith("model.transformer.h.2.attn."))
    assert select("role:intervention", s) == ["steer"]
    assert MappedView(wrapper).structure().locate("steer") == Location()  # outside every structure field
    explicit = MappedView(wrapper, mount="model").structure()
    assert explicit.placed() == MappedView(wrapper).structure().placed()
    assert all(path.startswith("model.") for path in explicit.placed())
    # The shape of the issue: an explicit base map for the wrapped model, with the wrapper's overlays and roles.
    named = MappedView(wrapper, maps=[map_for(wrapper.model), *overlays_for(wrapper)],
                       roles={"steer": "intervention:steer"})
    assert named.structure().mount == "model"
    assert select("layers:-1: & component:attn.*", space(named)) == select("layers:-1: & component:attn.*", s)


def test_a_bare_base_model_under_a_wrapper_is_mounted_from_its_structure():
    cmap = component_map_for("LlamaForCausalLM")
    wrapper = _Wrapper(nn.Identity(), backbone=tiny("LlamaForCausalLM").model)  # a LlamaModel: no map for its class
    structure = MapStructure(wrapper, cmap)
    assert (structure.mount, structure.prefix) == ("backbone", "model")
    assert structure.locate("backbone.layers.2.self_attn.q_proj.weight") == Location(layer=2, component="attn.q")
    assert structure.depth() == 3
    # Held under `model.`, the same LlamaModel has the paths the map is written for, so it is placed at the root.
    same_paths = MapStructure(_Wrapper(tiny("LlamaForCausalLM").model), cmap)
    assert (same_paths.mount, same_paths.prefix) == (None, "")
    assert same_paths.locate("model.layers.2.self_attn.q_proj.weight") == Location(layer=2, component="attn.q")


def test_two_mapped_models_under_one_root_are_refused_by_name():
    wrapper = _Wrapper(tiny("GPT2LMHeadModel"), teacher=tiny("GPT2LMHeadModel"))
    structure = MapStructure(wrapper, component_map_for("GPT2LMHeadModel"))
    assert isinstance(structure.depth(), Refusal) and "`mount=`" in structure.depth().reason
    with pytest.raises(TunableViewError, match="name the one this view describes with `mount=`"):
        MappedView(wrapper)
    assert MappedView(wrapper, mount="teacher").structure().depth() == 3
    assert MapStructure(wrapper, component_map_for("GPT2LMHeadModel"), mount="absent").refusal is not None


class _Forwarding(nn.Module):
    """A wrapper that, like PEFT's ``PeftModel``, holds models deeper down and forwards the first one's ``config``."""

    def __init__(self, **models: nn.Module) -> None:
        super().__init__()
        self.base_model = nn.Module()
        for name, model in models.items():
            self.base_model.add_module(name, model)

    @property
    def config(self):
        return next(iter(self.base_model.children())).config


def _pretrained(architecture: str) -> nn.Module:
    model = tiny(architecture)
    model.config.architectures = [architecture]  # as from_pretrained leaves it, so a forwarding wrapper reports it
    return model


def test_a_wrapper_forwarding_its_models_config_is_mounted_through_to_the_model():
    plain = MappedView(_Wrapper(_Forwarding(model=tiny("LlamaForCausalLM")))).structure()
    assert plain.mount == "model.base_model.model"  # found from the structure: the wrapper names no architecture
    forwarded = MappedView(_Wrapper(_Forwarding(model=_pretrained("LlamaForCausalLM")))).structure()
    assert (forwarded.mount, forwarded.refusal, forwarded.depth()) == ("model.base_model.model", None, 3)
    assert forwarded.locate("model.base_model.model.model.layers.2.self_attn.q_proj.weight") == Location(
        layer=2, component="attn.q")
    # A mount the caller names is kept exactly, even where the map does not describe it.
    named = MappedView(_Wrapper(_Forwarding(model=_pretrained("LlamaForCausalLM"))), mount="model").structure()
    assert named.mount == "model" and named.refusal is not None
    with pytest.raises(TunableViewError, match="name the one meant with `mount=`"):
        MappedView(_Wrapper(_Forwarding(model=_pretrained("LlamaForCausalLM"), teacher=tiny("LlamaForCausalLM"))))


def test_a_peft_wrapped_pretrained_model_is_mounted_at_the_model_it_wraps():
    peft = pytest.importorskip("peft")
    for architectures in (None, ["Qwen2ForCausalLM"]):
        config = transformers.Qwen2Config(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                                          num_attention_heads=2, num_key_value_heads=1, architectures=architectures)
        wrapped = peft.get_peft_model(transformers.Qwen2ForCausalLM(config),
                                      peft.LoraConfig(r=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        structure = venngram_view(_Wrapper(wrapped)).structure()
        assert (structure.mount, structure.refusal) == ("model.base_model.model", None), architectures


def test_an_empty_mount_keeps_the_map_at_the_root():
    wrapper = _Wrapper(tiny("GPT2LMHeadModel"))
    assert isinstance(MapStructure(wrapper, component_map_for("GPT2LMHeadModel"), mount="").depth(), Refusal)
    with pytest.raises(KeyError, match="no component map"):
        MappedView(wrapper, mount="")


class _SAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.W_enc = nn.Parameter(torch.zeros(16, 8))
        self.W_dec = nn.Parameter(torch.zeros(8, 16))


def _spliced() -> nn.Module:
    """An interpretune-shaped root: SAEs registered beside the model under `latent_models.`, spliced at layers 2 and 0
    by hooks, so they nest under no module of the model."""
    return _Wrapper(tiny("GPT2LMHeadModel", "cpu"), latent_models=nn.ModuleDict({"sae2": _SAE(), "sae0": _SAE()}))


ATTACHED = {"latent_models.sae2": "model.transformer.h.2", "latent_models.sae0": "model.transformer.h.0.mlp"}
LATENT_ROLES = {f"latent_models.{k}.{p}": f"latent:{k}" for k in ("sae2", "sae0") for p in ("W_enc", "W_dec")}


def test_modules_beside_the_mapped_model_are_placed_where_they_are_attached():
    root = _spliced()
    unplaced = MappedView(root, roles=LATENT_ROLES).structure()
    assert unplaced.locate("latent_models.sae2.W_enc") == Location()  # the gap: selectable by role, not by depth
    view = MappedView(root, roles=LATENT_ROLES, attached=ATTACHED)
    structure = view.structure()
    assert structure.locate("latent_models.sae2.W_enc") == Location(layer=2)
    assert structure.locate("latent_models.sae0.W_dec") == Location(layer=0, component="mlp")
    assert structure.attached() == {"latent_models.sae2": Location(layer=2),
                                    "latent_models.sae0": Location(layer=0, component="mlp")}
    assert structure.placed() == unplaced.placed()  # the map's own rows are unchanged
    s = space(view)
    assert sorted(select("role:latent & layers:2:", s)) == ["latent_models.sae2.W_dec", "latent_models.sae2.W_enc"]
    assert sorted(select("role:latent & component:mlp", s)) == ["latent_models.sae0.W_dec",
                                                                "latent_models.sae0.W_enc"]
    assert "latent_models.sae2.W_enc" not in select("layers:2 & role:base", s)
    unit = structure.unit_dim("latent_models.sae0.W_enc", 2)
    assert isinstance(unit, Refusal) and "attached" in unit.reason  # an attached module has no unit axis
    via_view = venngram_view(root, roles=LATENT_ROLES, attached=ATTACHED).structure()
    assert via_view.attached() == structure.attached()


def test_a_module_registered_on_the_mapped_model_itself_is_attached_outside_its_rows():
    model = tiny("GPT2LMHeadModel", "cpu")
    model.add_module("sae", _SAE())  # on the mapped model, under none of its rows
    structure = MapStructure(model, component_map_for("GPT2LMHeadModel"), attached={"sae": "transformer.h.1.attn"})
    assert structure.locate("sae.W_enc") == Location(layer=1, component="attn")


@pytest.mark.parametrize("attached, match", [
    ({"latent_models.absent": "model.transformer.h.0"}, "no module 'latent_models.absent' to attach"),
    ({"": "model.transformer.h.0"}, "no module '' to attach"),
    ({"model": "model.transformer.h.0"}, "is or holds part of the mapped model"),
    ({"model.transformer.h.1.attn": "model.transformer.h.0"}, "is or holds part of the mapped model"),
    ({"model.transformer.drop": "model.transformer.h.0"}, "is or holds part of the mapped model"),  # inside the mount
    ({"latent_models.sae2": "model.transformer.h.9"}, "no module 'model.transformer.h.9' to attach"),
    ({"latent_models.sae2": "latent_models.sae0"}, "places no module at or above 'latent_models.sae0'"),
    ({"latent_models.sae2": "model.transformer.drop"}, "places no module at or above"),
])
def test_an_invalid_attachment_is_refused_by_name(attached, match):
    with pytest.raises(TunableViewError, match=match):
        MappedView(_spliced(), attached=attached)


def test_a_compiled_model_is_mounted_through_its_wrapper_segment():
    model = tiny("GPT2LMHeadModel", "cpu")
    compiled = torch.compile(model)  # an OptimizedModule holding the model as `_orig_mod`, stripped from names
    structure = MappedView(compiled).structure()
    assert structure.mount == "_orig_mod"
    assert structure.locate("_orig_mod.transformer.h.1.attn.c_attn.weight").layer == 1


def test_a_model_without_the_maps_blocks_is_refused_at_depth():
    structure = MapStructure(nn.Sequential(nn.Linear(2, 2)), component_map_for("LlamaForCausalLM"))
    assert isinstance(structure.depth(), Refusal) and "does not describe it" in structure.depth().reason
    assert structure.locate("0.weight") == Location()


def lora(model: nn.Module, targets=("q_proj", "v_proj", "down_proj", "fc2")) -> nn.Module:
    """PEFT-shaped adapters: `lora_A` / `lora_B` children under each target module."""
    for module in list(model.modules()):
        for target in targets:
            child = getattr(module, target, None)
            if isinstance(child, nn.Linear):
                child.add_module("lora_A", nn.ModuleDict({"default": nn.Linear(child.in_features, 2, bias=False)}))
                child.add_module("lora_B", nn.ModuleDict({"default": nn.Linear(2, child.out_features, bias=False)}))
    return model


def space(view) -> ParamSpace:
    bound = BoundView(view)
    return ParamSpace([n for n, _ in bound.root.named_parameters()], roles=bound.roles(), structure=bound.structure())


def test_components_mean_the_same_tensors_across_architectures():
    for architecture, mlp_out in (("LlamaForCausalLM", "mlp.down_proj"), ("OPTForCausalLM", "fc2")):
        model = lora(tiny(architecture, "cpu"))
        view = MappedView(model)  # the base map from the model's class, the peft.lora overlay from its adapters
        s = space(view)
        top_q = select("role:adapter & component:attn.q & layers:-1:", s)
        assert len(top_q) == 2 and all(".2.self_attn.q_proj.lora_" in n for n in top_q)
        out = select("role:base & component:mlp.out", s)
        assert len(out) == 3 * (2 if architecture == "OPTForCausalLM" else 1)  # OPT's linears carry a bias
        assert all(mlp_out in n for n in out)
        assert set(select("component:attn.*", s)) >= set(select("role:adapter & component:attn.*", s))


def test_a_second_stack_is_addressed_only_by_name():
    model = tiny("Gemma3ForConditionalGeneration")
    s = ParamSpace([n for n, _ in model.named_parameters()], structure=MapStructure(model, map_for(model)))
    vision_q = select("stack:vision & component:attn.q", s)
    text_q = select("component:attn.q", s)
    assert vision_q and all("vision_tower" in n for n in vision_q)
    assert text_q and not set(text_q) & set(vision_q)
    assert len(select("stack:vision & layers:-1: & component:attn.q", s)) == 2  # weight and bias
    with pytest.raises(Exception, match="no block stack `audio`"):
        select("stack:audio & layers:0", s)


def test_a_registration_takes_precedence_over_a_bundled_map():
    bundled = component_map_for("LlamaForCausalLM")
    mine = from_document({"schema_version": 7, "architecture": "LlamaForCausalLM",
                          "components": {"embed": {"module": "model.embed_tokens", "kind": "embed"}}}, source="mine")
    register(mine)
    try:
        assert component_map_for("LlamaForCausalLM") is mine
    finally:
        _REGISTRY.pop("LlamaForCausalLM")
    assert component_map_for("LlamaForCausalLM") is bundled


def test_a_map_derives_from_a_transformer_lens_adapter():
    bridge = lambda cls, name=None, **subs: type(cls, (), {})() if name is None else _named(cls, name, subs)
    adapter = types.SimpleNamespace(component_mapping={
        "embed": bridge("EmbeddingBridge", "model.embed_tokens"),
        "rotary_emb": bridge("RotaryEmbeddingBridge", "model.rotary_emb"),
        "blocks": bridge("BlockBridge", "model.layers", ln1=bridge("RMSNormalizationBridge", "input_layernorm"),
                         attn=bridge("AttentionBridge", "self_attn", q=bridge("LinearBridge", "q_proj"))),
        "unembed": bridge("UnembeddingBridge", "lm_head"),
    })
    cmap = from_transformer_lens(adapter, "LlamaForCausalLM")
    assert {k: e.module for k, e in cmap.components.items()} == {
        "embed": "model.embed_tokens", "blocks.{i}": "model.layers.{i}",
        "blocks.{i}.ln1": "model.layers.{i}.input_layernorm", "blocks.{i}.attn": "model.layers.{i}.self_attn",
        "blocks.{i}.attn.q": "model.layers.{i}.self_attn.q_proj", "unembed": "lm_head"}
    bundled = component_map_for("LlamaForCausalLM").components
    assert all(bundled[k].module == e.module and bundled[k].kind == e.kind for k, e in cmap.components.items())
    with pytest.raises(ValueError, match="does not know"):
        from_transformer_lens(types.SimpleNamespace(component_mapping={"x": bridge("MysteryBridge", "x")}), "X")


def _named(cls: str, name: str, subs: dict):
    return type(cls, (), {"name": name, "submodules": subs})()


def test_optional_rows_place_each_mixer_on_the_layers_that_have_it():
    model = tiny("Qwen3_5ForConditionalGeneration")
    structure = MapStructure(model, map_for(model))
    layer = "model.language_model.layers.{}.{}.weight"
    assert structure.locate(layer.format(1, "self_attn.q_proj")) == Location(layer=1, component="attn.q")
    assert structure.locate(layer.format(0, "linear_attn.out_proj")) == Location(layer=0, component="linear_attn.out")
    assert structure.locate(layer.format(2, "mlp.down_proj")) == Location(layer=2, component="mlp.out")
    s = ParamSpace([n for n, _ in model.named_parameters()], structure=structure)
    assert {n.split(".")[3] for n in select("component:attn.q", s)} == {"1"}
    assert {n.split(".")[3] for n in select("component:linear_attn.*", s)} == {"0", "2"}


def test_an_optional_row_must_exist_somewhere_and_is_a_boolean():
    model = tiny("LlamaForCausalLM")
    rows = {"blocks.{i}": {"module": "model.layers.{i}", "kind": "block"},
            "blocks.{i}.mixer": {"module": "model.layers.{i}.mixer", "kind": "linear", "optional": True}}
    problems = check_map_against_model(from_document({"schema_version": 7, "architecture": "X", "components": rows}),
                                       model)
    assert [p.row for p in problems] == ["blocks.{i}.mixer"] and "exists on no layer" in problems[0].reason
    with pytest.raises(ValueError, match="`optional` is a boolean"):
        from_document({"schema_version": 7, "architecture": "X",
                       "components": {**rows, "blocks.{i}.mixer": {**rows["blocks.{i}.mixer"], "optional": "yes"}}})
