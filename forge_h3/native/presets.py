"""The "h3", "ph3" and "h3i" UI presets, added at runtime, in whichever preset system the installed Forge Neo has:
  - the preset registry (Forge Neo's presets rewrite): presets are JSON files, and an extension adds an architecture
    with register_arch from on_ui_settings, since Forge clears them before every UI build. The presets then show in
    the Preset Editor, where the user can change them (user.json keeps the changes);
  - before it: PresetArch gains a member each and the presets' options are registered through Forge Neo's own
    presets.register, so they match every other preset (as in the Qwen-Image 2.1 extension).
Forge keeps a checkpoint and VAE / Text Encoder selection per preset, so "h3" (video), "ph3" (P-H3-Image stills) and
"h3i" (MiniMax-H3-Image stills) switch between their sets of files in one click; the files still decide the variant.
The rest of the extension reads the selected preset through preset_arch, preset_name, preset_values and preset_fps,
which answer the same way in both systems; preset_sampling, shows_preset and entered_from_another answer only with the
registry.

Frames are left out on purpose: Forge's video presets step the Frames slider by the frame rate, while H3 needs its
17n + 5 grid, which the H3 panel sets when an H3 checkpoint is selected.
"""

from enum import Enum

from modules_forge import presets

PRESET = "h3"
NAME = "MiniMax H3"  # the preset's name in the registry: the UI Preset dropdown shows it

# the base settings of the reference workflows; with the 8-step turbo LoRA, 8 steps (12 for usable speech)
SAMPLER = "Res Multistep"
SCHEDULER = "Simple"
STEPS = 20
CFG = 1.0
# the video flow shift of the model definition; the 768p turbo LoRA wants 6, FastH3 10
SHIFT = 12.0

# P-H3-Image: Euler, 8 steps, CFG 1 (PrunaAI's workflows). It samples on its own sigma grid with both flow shifts at 1,
# so the schedule is not used and the preset has no Shift slider
PH3_PRESET = "ph3"
PH3_NAME = "P-H3-Image"
PH3_SAMPLER = "Euler"
PH3_SCHEDULER = "Simple"
PH3_STEPS = 8
PH3_CFG = 1.0
# 4 megapixels, PrunaAI's size for edits (8 MP, 2912x2912, is past the 2048 the preset sliders allow)
PH3_SIZE = 2048
PH3_SIZE_OPTIONS = tuple(f"{PH3_PRESET}_{kind}_{side}" for kind in ("t2i", "i2i") for side in ("width", "height"))

# MiniMax-H3-Image: the H3-Image LCM sampler (native/lcm.py) on Simple at 6 steps, the checkpoint's own grid, CFG 1,
# with no shift, so no Shift slider (aoleg's same-seed tests, #8: cleaner than Euler or Heun on any schedule). The
# H3-Image schedules (native/schedules.py) are for Euler and Heun, which leave speckle at the grid's last sigma; Forge's
# own schedules follow the grid too. It works from about 4 MP and is best around 16 MP; 2048x2048 is ComfyUI's default
# and the largest the sliders allow
H3I_PRESET = "h3i"
H3I_NAME = "MiniMax-H3-Image"
H3I_SAMPLER = "H3-Image LCM"
H3I_SCHEDULER = "Simple"
H3I_STEPS = 6
H3I_CFG = 1.0
H3I_SIZE = 2048
H3I_SIZE_OPTIONS = tuple(f"{H3I_PRESET}_{kind}_{side}" for kind in ("t2i", "i2i") for side in ("width", "height"))

PRESETS = (PRESET, PH3_PRESET, H3I_PRESET)


def _add_enum_member(enum_cls: type[Enum], name: str) -> Enum:
    if name in enum_cls.__members__:
        return enum_cls[name]

    value = max(m.value for m in enum_cls) + 1
    member = object.__new__(enum_cls)
    member._name_ = name
    member._value_ = value
    member.__objclass__ = enum_cls
    member._sort_order_ = len(enum_cls._member_names_)

    # EnumType.__setattr__ refuses new members, so go through type
    type.__setattr__(enum_cls, name, member)
    enum_cls._member_map_[name] = member
    enum_cls._member_names_.append(name)
    enum_cls._value2member_map_[value] = member
    if hasattr(enum_cls, "_hashable_values_"):
        enum_cls._hashable_values_.append(value)
    return member


def _is_preset_option(key: str) -> bool:
    return any(key.startswith(f"{name}_") or key.endswith(f"_{name}") for name in PRESETS)


def _forge_presets():
    # looked up at every call rather than kept from the import, so the answer is always the running Forge's
    from modules_forge import presets as forge_presets

    return forge_presets


def uses_registry() -> bool:
    """Whether this Forge Neo has the preset registry (register_arch) rather than the per-architecture tables."""
    return hasattr(_forge_presets(), "register_arch")


# The selected UI preset, as Forge keeps it in shared.opts.forge_preset and the UI Preset dropdown (#forge_ui_preset)
# shows it: with the registry, the preset's name ("MiniMax H3", or a user's own "MiniMax H3 Turbo"), whose arch is a
# field of the preset; before it, the name was the arch ("h3"). The helpers below take that name, or the selected one
# when it is left out, and work out the rest in either system.

# the options of the per-architecture tables for each part of a preset: txt2img, its Hires. fix, img2img
_TABLE_PARTS = {"t2i": "t2i", "hr": "t2i_hr", "i2i": "i2i"}
# the keys preset_values returns, and the option (tables) or Sampling field (registry) each comes from
_VALUE_KEYS = {"sampler": ("sampler", "sampler"), "scheduler": ("scheduler", "scheduler"), "steps": ("step", "step"),
               "cfg": ("cfg", "cfg"), "shift": ("dcfg", "shift")}


def _selected(name: str | None) -> str:
    if name is None:
        from modules import shared

        name = getattr(shared.opts, "forge_preset", None)
    return name or ""


def _registry_presets() -> tuple[dict, dict]:
    """Forge's presets by name and its default preset of each arch, read at call time: main_entry rebinds both
    globals at every UI build (make_checkpoint_manager_ui)."""
    from modules_forge import main_entry

    return getattr(main_entry, "ALL_PRESETS", None) or {}, getattr(main_entry, "DEFAULTS", None) or {}


def preset_arch(name: str | None = None) -> str:
    """The arch of a UI preset ("h3", "ph3", "h3i", "wan"...), by the name the UI Preset dropdown shows; the selected
    preset when name is left out. With the registry, "" for a name Forge does not have; before it, the name itself."""
    name = _selected(name)
    if not uses_registry():
        return name
    preset = _registry_presets()[0].get(name)
    return str(getattr(preset, "arch", "") or "") if preset is not None else ""


def preset_name(arch: str) -> str:
    """The UI preset to read an arch's values from: the selected one when it is of that arch (a user's own "MiniMax H3
    Turbo" too), else the one Forge loaded for it by default, under its name, so that the changes made to it in the
    Preset Editor count; any preset of the arch after that, and "" when there is none. Before the registry, the arch
    itself, which was the name."""
    if not uses_registry():
        return arch
    try:
        selected = _selected(None)
    except (ImportError, AttributeError):
        selected = ""
    all_presets, defaults = _registry_presets()
    if selected and getattr(all_presets.get(selected), "arch", None) == arch:
        return selected
    default = getattr(defaults.get(arch), "name", None)
    if default in all_presets:
        return default
    return next((name for name, preset in all_presets.items() if getattr(preset, "arch", None) == arch), "")


def preset_values(kind: str = "t2i", name: str | None = None) -> dict:
    """The sampler, scheduler, steps, cfg and shift a UI preset sets for one part, "t2i" (txt2img), "hr" (its Hires.
    fix) or "i2i" (img2img); the selected preset when name is left out. With the registry they are the preset's own
    values (preset.t2i, preset.hr, preset.i2i), and {} for a name Forge does not have. Before it they are the options of
    Settings' preset page ({arch}_t2i_sampler, {arch}_t2i_hr_step, {arch}_i2i_dcfg...), None for one the preset does
    not have (no Hires. sampler, no shift without the Shift slider), and {} when it has none of them. Either way a
    steps or cfg of 0 means "keep the one on screen", as Forge's presets do."""
    name = _selected(name)
    if uses_registry():
        part = getattr(_registry_presets()[0].get(name), kind, None)
        if part is None:
            return {}
        return {key: getattr(part, field, None) for key, (_, field) in _VALUE_KEYS.items()}
    from modules import shared

    prefix = f"{name}_{_TABLE_PARTS[kind]}"
    values = {key: getattr(shared.opts, f"{prefix}_{option}", None) for key, (option, _) in _VALUE_KEYS.items()}
    return values if any(value is not None for value in values.values()) else {}


def preset_fps(name: str | None = None) -> int:
    """The frame rate of a video UI preset, which makes Batch Size the Frames slider (stepped by it), and 0 or 1 for an
    image preset; the selected preset when name is left out. With the registry, preset.fps, or that of the arch's
    default preset when the preset leaves it at 0, as Forge's own preset switch does (main_entry.on_preset_change);
    before it, presets.is_video."""
    name = _selected(name)
    if not uses_registry():
        return int(_forge_presets().is_video(name))
    all_presets, defaults = _registry_presets()
    preset = all_presets.get(name)
    if preset is None:
        return 0
    default = defaults.get(getattr(preset, "arch", None), preset)
    return int(getattr(preset, "fps", 0) or getattr(default, "fps", 0) or 0)


def preset_sampling(name: str, is_img2img: bool):
    """The registry preset's values for the tab (its Sampling), as Forge's preset switch puts them on screen; a cfg of 0
    is one the preset leaves alone. None before the registry or for a name Forge does not have."""
    return getattr(_registry_presets()[0].get(name), "i2i" if is_img2img else "t2i", None) if uses_registry() else None


def shows_preset(name: str, is_img2img: bool, values) -> bool:
    """Whether the controls on screen (batch size, batch count, sampler, schedule, CFG) are the ones the UI preset sets,
    as right after Forge's preset switch. Without the registry there is no telling: False."""
    own = preset_sampling(name, is_img2img)
    if own is None:
        return False
    batch_size, _, sampler, scheduler, cfg = values
    return ((batch_size, sampler, scheduler) == (own.batch_size, own.sampler, own.scheduler)
            and (own.cfg <= 0 or cfg == own.cfg))


def entered_from_another(name: str, is_img2img: bool, values, is_h3) -> bool:
    """Whether the controls on screen on entering H3 (as in shows_preset) were another preset's while the dropdown
    already showed name: a second preset switch came before the first was done, so they are not what the user had under
    it. The other one brought the H3 checkpoint: one of H3's presets, or one Forge keeps an H3 checkpoint for (is_h3
    tells, from its name). False without the registry."""
    if not uses_registry() or preset_arch(name) in ("", *PRESETS):
        return False
    from modules import shared

    models = getattr(shared.opts, "forge_preset_models", None) or {}
    return any(other != name and shows_preset(other, is_img2img, values)
               and (preset_arch(other) in PRESETS or is_h3((models.get(other) or {}).get("checkpoint")))
               for other in _registry_presets()[0])


def _preset(arch: str, name: str, sampler: str, scheduler: str, steps: int, cfg: float, size: int = 0,
            shift: float | None = None) -> dict:
    first = {"sampler": sampler, "scheduler": scheduler, "step": steps, "cfg": cfg, "width": size, "height": size,
             "batch_size": 1}
    hires = {"sampler": "Use same sampler", "scheduler": "Use same scheduler", "step": steps, "cfg": cfg,
             "width": 0, "height": 0}
    result = {"name": name, "arch": arch}
    if shift is not None:
        # as in the tables: a negative shift is used without showing the slider
        result["shift"] = shift > 0
        first["shift"] = hires["shift"] = abs(shift)
    return {**result, "t2i": first, "hr": hires, "i2i": dict(first)}


def preset(arch: str = PRESET) -> dict:
    """The preset of one of the three architectures for register_arch: the same values in txt2img, Hires. fix and
    img2img. h3 keeps the size on screen (0, as in Forge's own presets) and shows the Shift slider; ph3 and h3i start at
    2048x2048 and have no shift, so no Shift slider."""
    if arch == PH3_PRESET:
        return _preset(PH3_PRESET, PH3_NAME, PH3_SAMPLER, PH3_SCHEDULER, PH3_STEPS, PH3_CFG, size=PH3_SIZE)
    if arch == H3I_PRESET:
        return _preset(H3I_PRESET, H3I_NAME, H3I_SAMPLER, H3I_SCHEDULER, H3I_STEPS, H3I_CFG, size=H3I_SIZE)
    return _preset(PRESET, NAME, SAMPLER, SCHEDULER, STEPS, CFG, shift=SHIFT)


def _register_arch() -> None:
    for arch in PRESETS:
        # one at a time, so a preset Forge already has (its own, or registered this UI build) leaves the others alone
        try:
            if arch not in presets.PresetArch.choices():
                presets.register_arch(arch, preset(arch))
        except Exception as e:
            # the model still works: the preset's sampler, schedule, steps and CFG by hand
            print(f"[MiniMax H3] could not add the {preset(arch)['name']} UI preset: {e}")


def hook() -> None:
    """With the preset registry, register the presets at every UI build. scripts/forge_h3.py calls this on every load of
    the extension's scripts, a UI reload included, since Forge clears the callbacks then."""
    if not uses_registry():
        return
    from modules import script_callbacks

    script_callbacks.on_ui_settings(_register_arch)


def register() -> None:
    """The per-architecture tables of a Forge Neo without the preset registry (with it, hook() does the work)."""
    if uses_registry():
        return
    arch = _add_enum_member(presets.PresetArch, PRESET)

    presets.SAMPLERS[arch] = SAMPLER
    presets.SCHEDULERS[arch] = SCHEDULER
    presets.STEPS[arch] = STEPS
    presets.CFG[arch] = CFG
    presets.SHIFT[arch] = SHIFT

    ph3 = _add_enum_member(presets.PresetArch, PH3_PRESET)
    presets.SAMPLERS[ph3] = PH3_SAMPLER
    presets.SCHEDULERS[ph3] = PH3_SCHEDULER
    presets.STEPS[ph3] = PH3_STEPS
    presets.CFG[ph3] = PH3_CFG

    h3i = _add_enum_member(presets.PresetArch, H3I_PRESET)
    presets.SAMPLERS[h3i] = H3I_SAMPLER
    presets.SCHEDULERS[h3i] = H3I_SCHEDULER
    presets.STEPS[h3i] = H3I_STEPS
    presets.CFG[h3i] = H3I_CFG

    from modules import shared

    templates: dict = {}
    presets.register(templates)
    for key, info in templates.items():
        if _is_preset_option(key) and key not in shared.opts.data_labels:
            if key in PH3_SIZE_OPTIONS and hasattr(info, "default"):
                info.default = PH3_SIZE
            if key in H3I_SIZE_OPTIONS and hasattr(info, "default"):
                info.default = H3I_SIZE
            shared.opts.add_option(key, info)
