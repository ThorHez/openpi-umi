"""Real NumPy composition and retained UMI equivalence without JAX or GPUs."""
from __future__ import annotations

import ast
from copy import deepcopy
import dataclasses
from functools import partial
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "src/openpi/training/composed_processing.py"
SPEC = importlib.util.spec_from_file_location("composed_processing_under_test", MODULE_PATH)
COMPOSED = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = COMPOSED
SPEC.loader.exec_module(COMPOSED)


def composition(bimanual=False):
    states, cameras, actions = [], [], []
    for robot in range(2 if bimanual else 1):
        arm = "left" if robot == 0 else "right"
        if bimanual:
            fields = [("eef_pos", 3, "position", True), ("eef_pos_wrt_start", 3, "position", True),
                      ("eef_rot_axis_angle", 6, "rotation", False),
                      ("eef_rot_axis_angle_wrt_start", 6, "rotation", False),
                      (f"eef_pos_wrt{1-robot}", 3, "position", True),
                      (f"eef_rot_axis_angle_wrt{1-robot}", 6, "rotation", False),
                      ("gripper_width", 1, "gripper", False)]
        else:
            fields = [("eef_pos", 3, "position", True), ("eef_rot_axis_angle", 6, "rotation", False),
                      ("eef_rot_axis_angle_wrt_start", 6, "rotation", False), ("gripper_width", 1, "gripper", False)]
        prefix = "" if bimanual else "observation."
        states.extend({"key": prefix + f"robot{robot}_{key}", "width": width, "arm": arm, "kind": kind, "normalize": norm}
                      for key, width, kind, norm in fields)
        cameras.append({"key": prefix + f"{arm}_wrist_0_rgb_0", "slot": f"{arm}_wrist_0_rgb", "kind": "rgb", "layout": "chw",
                        "time_index": None, "depth_min": 0.0, "depth_max": 1.0})
        actions.extend({"arm": arm, "kind": kind, "width": width, "normalize": norm}
                       for kind, width, norm in (("position", 3, True), ("rotation", 6, False), ("gripper", 1, False)))
    return {"schema_version": 1, "robot_model": "UMI", "arm_mode": "bimanual" if bimanual else "single",
            "state_representation": "eef", "state_fields": states, "state_history": 2,
            "action_representation": "eef", "action_key": "actions", "action_layout": actions,
            "action_mode": "absolute", "rotation_representation": "rotation_6d", "position_unit": "m", "joint_unit": "rad",
            "coordinate_frame": "dataset_declared_base", "gripper_range": [0, 0.1], "cameras": cameras,
            "prompt_key": "task", "normalization": "quantile", "model_transform": "standard", "aux_keys": []}


def joint_composition():
    spec = composition()
    spec.update(state_history=1, state_representation="joint", action_representation="joint", rotation_representation="none")
    spec["state_fields"] = [{"key": "observation.state", "width": 6, "arm": "shared", "kind": "joint", "normalize": True}]
    spec["action_layout"] = [{"arm": "left", "kind": "joint", "width": 6, "normalize": True}]
    return spec


def composite_composition():
    spec = composition()
    spec.update(robot_model="ARX5", arm_mode="bimanual", state_history=1,
                state_representation="composite", action_representation="composite",
                rotation_representation="", position_unit="", joint_unit="", coordinate_frame="",
                gripper_range=None)
    spec["state_fields"] = [{"key": "observation.state", "width": 14, "arm": "shared", "kind": "other", "normalize": True}]
    spec["action_layout"] = [{"arm": "shared", "kind": "shared", "width": 14, "normalize": True}]
    return spec


class SchemaTests(unittest.TestCase):
    def test_single_arm_accepts_right_only_and_rejects_conflicting_sides(self):
        spec = composition()
        for field in spec["state_fields"] + spec["action_layout"]:
            field["arm"] = "right"
        self.assertEqual(COMPOSED.normalize_composition(spec), spec)

        mixed = deepcopy(spec)
        mixed["action_layout"][0]["arm"] = "left"
        with self.assertRaisesRegex(ValueError, "只能属于同一侧机械臂"):
            COMPOSED.normalize_composition(mixed)

        for field in spec["state_fields"]:
            field["arm"] = "shared"
        self.assertEqual(COMPOSED.normalize_composition(spec), spec)

    def test_schema_is_complete_strict_and_does_not_import_numpy_or_training_backends(self):
        result = subprocess.run([sys.executable, "-I", "-c",
            "import runpy,sys;runpy.run_path(" + repr(str(MODULE_PATH)) + ");assert 'numpy' not in sys.modules;assert 'jax' not in sys.modules"],
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        spec = composition()
        normalized = COMPOSED.normalize_composition(spec)
        self.assertEqual(spec["gripper_range"], [0, 0.1])
        self.assertIs(type(normalized["gripper_range"][0]), float)
        for key in spec.keys() - {"position_unit", "joint_unit", "coordinate_frame", "gripper_range",
                                  "action_mode", "rotation_representation", "prompt_key"}:
            bad = deepcopy(spec);bad.pop(key)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                COMPOSED.normalize_composition(bad)

    def test_optional_declarations_are_canonical_without_guessing_for_any_layout(self):
        optional = {"position_unit": "", "joint_unit": "", "coordinate_frame": "", "gripper_range": None,
                    "action_mode": "", "rotation_representation": "", "prompt_key": ""}
        for factory in (composition, lambda: composition(bimanual=True), joint_composition):
            original = factory()
            # Existing explicit declarations retain their values and normalized shape.
            self.assertEqual(COMPOSED.normalize_composition(original), original)
            missing = {key: value for key, value in original.items() if key not in optional}
            expected = {**original, **optional}
            self.assertEqual(COMPOSED.normalize_composition(missing), expected)
            for blank in (None, "", " \u00a0\ufeff "):
                explicit = {**original, **{key: blank for key in optional if key != "gripper_range"}, "gripper_range": None}
                with self.subTest(layout=original["arm_mode"], representation=original["action_representation"], blank=blank):
                    normalized = COMPOSED.normalize_composition(explicit)
                    self.assertEqual(normalized, expected)
                    self.assertEqual(COMPOSED.normalize_composition(normalized), expected)
                    self.assertEqual(set(normalized), set(original))
                    self.assertEqual(COMPOSED.normalization_masks(normalized), COMPOSED.normalization_masks(original))

    def test_optional_camera_augmentation_preserves_explicit_choices_and_numeric_projection(self):
        legacy = composition()
        self.assertNotIn("augmentation", COMPOSED.normalize_composition(legacy)["cameras"][0])
        for kind in ("rgb", "depth"):
            for augmentation in ("default", "none", "color", "crop_rotate_color", "", None, True, " default "):
                spec = deepcopy(legacy)
                spec["cameras"][0].update(kind=kind, augmentation=augmentation)
                with self.subTest(kind=kind, augmentation=augmentation):
                    supported = augmentation in ("default", "none") or (
                        kind == "rgb" and augmentation in ("color", "crop_rotate_color")
                    )
                    if supported:
                        normalized = COMPOSED.normalize_composition(spec)
                        self.assertEqual(normalized["cameras"][0]["augmentation"], augmentation)
                        self.assertEqual(COMPOSED.normalize_composition(normalized), normalized)
                        self.assertEqual(COMPOSED.normalization_masks(spec), COMPOSED.normalization_masks(legacy))
                    else:
                        with self.assertRaisesRegex(ValueError, "视觉增强"):
                            COMPOSED.normalize_composition(spec)
                    self.assertEqual(COMPOSED.normalize_composition(spec, norm_stats=True),
                                     COMPOSED.normalize_composition(legacy, norm_stats=True))

    def test_camera_slot_names_use_trimmed_ascii_identifiers(self):
        spec = composition(bimanual=True)
        for slot in ("Camera-1_wrist", "3d", "a" * 256):
            spec["cameras"][0]["slot"] = " \u00a0" + slot + "\ufeff "
            self.assertEqual(COMPOSED.normalize_composition(spec)["cameras"][0]["slot"], slot)
        for slot in ("", "-wrist", "_wrist", "cam.front", "cam/front", "摄像头", "a" * 257):
            spec["cameras"][0]["slot"] = slot
            with self.subTest(slot=slot), self.assertRaisesRegex(ValueError, "模型视觉槽位"):
                COMPOSED.normalize_composition(spec)
        spec["cameras"][0]["slot"] = " right_wrist_0_rgb "
        with self.assertRaisesRegex(ValueError, "模型视觉槽位不能重复"):
            COMPOSED.normalize_composition(spec)

    def test_shared_action_mask_canonicalizes_uniform_values_and_keeps_stats_projection(self):
        legacy = composite_composition()
        mixed = [True, False] * 7
        for mask in ([True] * 14, [False] * 14, mixed):
            with self.subTest(mask=mask):
                spec = deepcopy(legacy)
                spec["action_layout"][0]["normalize_mask"] = mask
                expected = deepcopy(legacy)
                block = expected["action_layout"][0]
                if mask == mixed:
                    block["normalize_mask"] = mixed
                else:
                    block["normalize"] = all(mask)
                self.assertEqual(COMPOSED.normalize_composition(spec), expected)
                self.assertEqual(COMPOSED.normalize_composition(expected), expected)
                self.assertEqual(COMPOSED.normalization_masks(spec)["actions"], tuple(mask))
                self.assertEqual(COMPOSED.normalize_composition(spec, norm_stats=True),
                                 COMPOSED.normalize_composition(legacy, norm_stats=True))

    def test_shared_action_mask_requires_boolean_width_and_an_enabled_mixed_block(self):
        for mask, normalize in (([True] * 13, True), ([True] * 13 + [0], True), (None, True),
                                (tuple([True] * 14), True), ([True, False] * 7, False)):
            spec = composite_composition()
            spec["action_layout"][0].update(normalize_mask=mask, normalize=normalize)
            for stats in (False, True):
                with self.subTest(mask=mask, normalize=normalize, stats=stats), self.assertRaisesRegex(ValueError, "掩码"):
                    COMPOSED.normalize_composition(spec, norm_stats=stats)
        spec = joint_composition()
        spec["action_layout"][0]["normalize_mask"] = [True] * 6
        with self.assertRaisesRegex(ValueError, "掩码"):
            COMPOSED.normalize_composition(spec)

    def test_supplied_optional_declarations_are_still_validated(self):
        for key, invalid_values in {
            "position_unit": ("cm", " m ", False, 0, [], "m\x1f"),
            "joint_unit": ("degrees", " rad ", False, 0, {}, "rad\x85"),
            "coordinate_frame": (False, 0, [], {}, "x" * 101, "base\x1f", "\x85"),
            "action_mode": ("infer", " absolute ", False, 0, [], "delta\x1f"),
            "rotation_representation": ("euler", " rotation_6d ", False, 0, [], "none\x85"),
            "prompt_key": (False, 0, [], {}, "x" * 257, "task\x1f", "/tmp/task", "task/../prompt"),
            "gripper_range": ("", [], [0], [0, 1, 2], (0, 1), [False, 1], [0, float("nan")],
                              [0, float("inf")], [0, 10**1000], [1, 1], [2, 1]),
        }.items():
            for invalid in invalid_values:
                for factory in (composition, joint_composition):
                    spec = factory();spec[key] = invalid
                    with self.subTest(key=key, value=invalid, representation=spec["action_representation"]), self.assertRaises(ValueError):
                        COMPOSED.normalize_composition(spec)

    def test_unlabeled_rotation_keeps_real_width_checks_and_explicit_encoding_contracts(self):
        for width in (3, 4, 6):
            spec = composition();spec.pop("rotation_representation")
            spec["action_layout"][1]["width"] = width
            with self.subTest(width=width):
                self.assertEqual(COMPOSED.normalize_composition(spec)["rotation_representation"], "")
        for kind, width in (("position", 4), ("rotation", 2), ("rotation", 5)):
            spec = composition();spec["rotation_representation"] = ""
            next(block for block in spec["action_layout"] if block["kind"] == kind)["width"] = width
            with self.subTest(kind=kind, width=width), self.assertRaises(ValueError):
                COMPOSED.normalize_composition(spec)
        for representation, encoding in (("eef", "none"), ("joint", "axis_angle"), ("joint", "quaternion"), ("joint", "rotation_6d")):
            spec = composition() if representation == "eef" else joint_composition()
            spec["rotation_representation"] = encoding
            with self.subTest(representation=representation, encoding=encoding), self.assertRaises(ValueError):
                COMPOSED.normalize_composition(spec)

    def test_unknown_code_paths_and_false_numeric_types_are_rejected(self):
        mutations = [lambda s: s.update(extra=1), lambda s: s.update(schema_version=True),
                     lambda s: s.update(state_history=True), lambda s: s.update(action_mode="infer"),
                     lambda s: s.update(position_unit="cm"), lambda s: s.update(model_transform="memory"),
                     lambda s: s["state_fields"][0].update(normalize=1), lambda s: s["action_layout"][0].update(width=True),
                     lambda s: s["cameras"][0].update(time_index=True), lambda s: s["cameras"][0].update(depth_max=float("inf")),
                     lambda s: s.update(gripper_range=[False, 1]), lambda s: s.update(gripper_range=[0, float("nan")]),
                     lambda s: s.update(action_key="/data/actions"), lambda s: s.update(action_key="../actions"),
                     lambda s: s.update(action_key="C:/actions"), lambda s: s.update(action_key="__import__('os')"),
                     lambda s: s.update(action_key="model:weights"), lambda s: s.update(action_key="state/../actions"),
                     lambda s: s.update(gripper_range=[0, 10**1000]), lambda s: s.update(aux_keys=["exec"])]
        for index, mutate in enumerate(mutations):
            spec = composition();mutate(spec)
            with self.subTest(index=index), self.assertRaises(ValueError):
                COMPOSED.normalize_composition(spec)

    def test_text_trimming_matches_ecmascript_without_silently_removing_controls(self):
        trim_chars = "\u0009\u000a\u000b\u000c\u000d\u0020\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
        for character in trim_chars:
            spec = composition();spec["robot_model"] = character + "UMI" + character
            spec["action_key"] = character + "actions" + character
            with self.subTest(character=hex(ord(character))):
                actual = COMPOSED.normalize_composition(spec)
                self.assertEqual(actual["robot_model"], "UMI")
                self.assertEqual(actual["action_key"], "actions")
        for character in ("\u001c", "\u001d", "\u001e", "\u001f", "\u0085"):
            spec = composition();spec["robot_model"] = character + "UMI" + character
            with self.subTest(control=hex(ord(character))), self.assertRaises(ValueError):
                COMPOSED.normalize_composition(spec)
        for character in ("\u180e", "\u200b"):
            spec = composition();spec["robot_model"] = character + "UMI" + character
            with self.subTest(preserved=hex(ord(character))):
                self.assertEqual(COMPOSED.normalize_composition(spec)["robot_model"], spec["robot_model"])

    def test_layout_and_input_collisions_are_rejected_while_shared_state_is_explicit(self):
        self.assertEqual(COMPOSED.normalize_composition(joint_composition())["state_fields"][0]["arm"], "shared")
        for mutate in (lambda s: s.update(arm_mode="bimanual"),
                       lambda s: s["action_layout"][1].update(width=4),
                       lambda s: s["action_layout"].append(deepcopy(s["action_layout"][0])),
                       lambda s: s["state_fields"][0].update(arm="right"),
                       lambda s: s["cameras"].append(deepcopy(s["cameras"][0])),
                       lambda s: s.update(action_key=s["state_fields"][0]["key"]),
                       lambda s: s.update(prompt_key=s["cameras"][0]["key"]),
                       lambda s: s.update(prompt_key="is_positive", aux_keys=["is_positive"])):
            spec = composition();mutate(spec)
            with self.subTest(spec=spec), self.assertRaises(ValueError):COMPOSED.normalize_composition(spec)

    def test_stage_progress_source_column_is_a_training_only_mapping(self):
        spec = composition()
        spec["aux_keys"] = ["stage_progress_gt"]
        legacy = COMPOSED.normalize_composition(spec)
        self.assertEqual(COMPOSED.normalize_composition({**spec, "stage_progress_key": "stage_progress_gt"}), legacy)

        alias = {**spec, "stage_progress_key": " annotation.progress "}
        self.assertEqual(COMPOSED.normalize_composition(alias)["stage_progress_key"], "annotation.progress")
        self.assertEqual(COMPOSED.normalize_composition(alias, norm_stats=True),
                         COMPOSED.normalize_composition(spec, norm_stats=True))
        for invalid in ("actions", "timestamp", "absolute_advantage", "annotation/progress", ""):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                COMPOSED.normalize_composition({**spec, "stage_progress_key": invalid})
        with self.assertRaises(ValueError):
            COMPOSED.normalize_composition({**alias, "aux_keys": []})


def actual_definitions(path, names, namespace):
    nodes = [node for node in ast.parse(path.read_text()).body if getattr(node, "name", None) in names]
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)


@unittest.skipIf(np is None, "NumPy required for real sample checks")
class NumericTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.legacy = {"np": np, "dataclasses": dataclasses, "transforms": types.SimpleNamespace(DataTransformFn=object),
                      "einops": types.SimpleNamespace(rearrange=lambda x, pattern: np.transpose(x, (1, 2, 0)))}
        actual_definitions(ROOT / "src/openpi/policies/umi_policy.py",
                           {"_parse_image", "UmiInputsV4_Horizon1", "UmiInputsV4_Bimanual_Horizon1"}, cls.legacy)
        cls.transforms = {"np": np, "dataclasses": dataclasses, "partial": partial, "DataTransformFn": object}
        actual_definitions(ROOT / "src/openpi/transforms.py", {"Normalize", "FlattenState"}, cls.transforms)

    def sample(self, spec):
        data = {field["key"]: np.full((spec["state_history"], field["width"]),
                0.025 if field["kind"] == "gripper" else (index + 1) / 100.0, dtype=np.float32)
                for index, field in enumerate(spec["state_fields"])}
        width = sum(field["width"] for field in spec["action_layout"])
        data[spec["action_key"]] = np.arange(16 * width, dtype=np.float32).reshape(16, width) / 1000
        start = 0
        for field in spec["action_layout"]:
            if field["kind"] == "gripper": data[spec["action_key"]][:, start:start+field["width"]] = 0.025
            start += field["width"]
        for index, camera in enumerate(spec["cameras"]):data[camera["key"]] = np.full((3, 224, 224), 30 + index, dtype=np.uint8)
        data[spec["prompt_key"]] = "move the cloth"
        return data

    def apply(self, spec, data, horizon=16, action_dim=32):
        return COMPOSED.ComposedInputs(spec, horizon, action_dim)(COMPOSED.ComposedRepack(spec)(data))

    def test_right_only_state_and_shared_action_are_repacked_without_conversion(self):
        spec = composition()
        spec.update(state_history=1, action_representation="composite", rotation_representation="")
        spec["state_fields"] = [
            {"key": "observation.robot0_eef_pos_wrt_start", "arm": "right", "kind": "position", "width": 3, "normalize": True},
            {"key": "observation.robot0_eef_rot_6d_wrt_start", "arm": "right", "kind": "rotation", "width": 6, "normalize": False},
            {"key": "observation.robot0_gripper_width", "arm": "right", "kind": "gripper", "width": 1, "normalize": False},
        ]
        spec["action_layout"] = [{"arm": "shared", "kind": "shared", "width": 10, "normalize": True}]

        sample = self.sample(spec)
        result = self.apply(spec, sample)
        expected_state = np.concatenate([sample[field["key"]] for field in spec["state_fields"]], axis=-1)
        np.testing.assert_array_equal(result["state"], expected_state)
        np.testing.assert_array_equal(result["actions"], sample[spec["action_key"]])

    def test_single_and_bimanual_umi_horizon1_are_numerically_equivalent(self):
        config_tree = ast.parse((ROOT / "src/openpi/training/config.py").read_text())
        for bimanual, processor, factory in ((False, "UmiInputsV4_Horizon1", "LeRobotUmiDataConfigPadded_V4_ImageHorizon1"),
                                            (True, "UmiInputsV4_Bimanual_Horizon1", "LeRobotUmiDataConfigPadded_V4_Bimanual_Horizon1")):
            with self.subTest(bimanual=bimanual):
                spec = composition(bimanual);data = self.sample(spec)
                if bimanual:legacy_data = dict(data)
                else:legacy_data = {key.removeprefix("observation."): value for key, value in data.items()}
                legacy_data["prompt"] = legacy_data.pop("task")
                expected = self.legacy[processor]()(deepcopy(legacy_data));actual = self.apply(spec, data)
                np.testing.assert_array_equal(actual["state"], expected["state"])
                np.testing.assert_array_equal(actual["actions"], expected["actions"])
                self.assertIs(actual["actions"], data["actions"])
                self.assertEqual(list(actual["image"]), ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"])
                for key in actual["image"]:
                    np.testing.assert_array_equal(actual["image"][key], expected["image"][key])
                    self.assertEqual(actual["image_mask"][key], expected["image_mask"][key])
                node = next(node for node in config_tree.body if isinstance(node, ast.ClassDef) and node.name == factory)
                masks = next(node.value for node in node.body if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "normalize_masks" for t in node.targets))
                legacy_masks = eval(compile(ast.Expression(masks), "<retained-masks>", "eval"),
                                    {"make_bool_mask": lambda *runs: tuple(bit for run in runs for bit in [run > 0] * abs(run))})
                self.assertEqual(COMPOSED.normalization_masks(spec), legacy_masks)
                normalizer = self.transforms["Normalize"](None)
                for key in ("state", "actions"):
                    size = actual[key].shape[-1]
                    stats = types.SimpleNamespace(mean=np.zeros(size), std=np.ones(size), q01=np.zeros(size), q99=np.ones(size), min=None, max=None)
                    for method in ("_normalize", "_normalize_quantile"):
                        expected_normal = getattr(normalizer, method)(expected[key], stats, norm_mask=legacy_masks[key])
                        actual_normal = getattr(normalizer, method)(actual[key], stats, norm_mask=COMPOSED.normalization_masks(spec)[key])
                        np.testing.assert_array_equal(actual_normal, expected_normal)
                np.testing.assert_array_equal(self.transforms["FlattenState"]()(dict(actual))["state"], expected["state"].flatten())

    def test_joint_state_action_and_history_keep_the_declared_axes(self):
        spec = joint_composition();sample = self.sample(spec);sample["observation.state"] = np.arange(6, dtype=np.float32)
        actual = self.apply(spec, sample)
        self.assertEqual(actual["state"].shape, (1, 6));self.assertEqual(actual["actions"].shape, (16, 6))
        np.testing.assert_array_equal(actual["state"][0], sample["observation.state"])
        spec["state_history"] = 3;sample["observation.state"] = np.arange(18).reshape(3, 6)
        self.assertEqual(self.apply(spec, sample)["state"].shape, (3, 6))
        spec["state_representation"] = "eef"  # A shared preconcatenated vector remains explicitly declared.
        self.assertEqual(self.apply(spec, sample)["state"].shape, (3, 6))

    def test_shared_raw_actions_keep_all_values_order_width_and_normalization_flags(self):
        for representation in ("eef", "joint", "composite"):
            for normalized in (True, False):
                spec = composition(bimanual=True)
                spec.update(action_representation=representation)
                spec["action_layout"] = [{"arm": "shared", "kind": "shared", "width": 14, "normalize": normalized}]
                sample = self.sample(spec)
                # Values exceed the declared gripper range; opaque shared
                # vectors must never be treated as implicit gripper blocks.
                sample["actions"] = np.arange(16 * 14, dtype=np.float64).reshape(16, 14)
                actual = self.apply(spec, sample)
                self.assertIs(actual["actions"], sample["actions"])
                np.testing.assert_array_equal(actual["actions"], sample["actions"])
                self.assertEqual(actual["actions"].shape, (16, 14))
                self.assertEqual(COMPOSED.normalization_masks(spec)["actions"], (normalized,) * 14)
                with self.assertRaisesRegex(ValueError, "action_dim"):
                    self.apply(spec, sample, action_dim=13)
                with self.assertRaisesRegex(ValueError, "action_horizon"):
                    self.apply(spec, sample, horizon=15)

    def test_mixed_shared_values_do_not_shift_explicit_gripper_validation(self):
        spec = composition()
        spec["action_layout"].insert(1, {"arm": "shared", "kind": "shared", "width": 4,
            "normalize": True, "normalize_mask": [True, False, False, True]})
        sample = self.sample(spec)
        sample["actions"][:, 3:7] = 200.0
        result = self.apply(spec, sample)
        np.testing.assert_array_equal(result["actions"], sample["actions"])
        self.assertEqual(COMPOSED.normalization_masks(spec)["actions"][3:7], (True, False, False, True))
        sample["actions"][:, -1] = 200.0
        with self.assertRaisesRegex(ValueError, "夹爪"):
            self.apply(spec, sample)

    def test_visual_layout_history_float_rgb_and_explicit_depth_scaling(self):
        spec = composition();sample = self.sample(spec);key = spec["cameras"][0]["key"]
        spec["cameras"][0].update(layout="hwc", time_index=-1)
        sample[key] = np.stack([np.zeros((4, 5, 3), dtype=np.float32), np.ones((4, 5, 3), dtype=np.float32)])
        result = self.apply(spec, sample);np.testing.assert_array_equal(result["image"]["left_wrist_0_rgb"], 255)
        spec["cameras"][0].update(kind="depth", layout="chw", time_index=None, depth_min=100, depth_max=300)
        sample[key] = np.asarray([[100, 200, 300]], dtype=np.float32)
        image = self.apply(spec, sample)["image"]["left_wrist_0_rgb"]
        np.testing.assert_array_equal(image[0, :, 0], [0, 127, 255]);np.testing.assert_array_equal(image[..., 0], image[..., 2])

    def test_bad_shapes_nonfinite_gripper_and_implicit_frame_selection_are_rejected(self):
        spec = composition();sample = self.sample(spec);state_key = spec["state_fields"][0]["key"];image_key = spec["cameras"][0]["key"]
        mutations = [lambda d: d.update(actions=np.zeros((15, 10))), lambda d: d.update(actions=np.zeros((16, 11))),
                     lambda d: d["actions"].__setitem__((0, 0), np.nan), lambda d: d["actions"].__setitem__((0, 9), 1.0),
                     lambda d: d.update({state_key: np.zeros((3, 3))}), lambda d: d.update({image_key: np.zeros((2, 3, 224, 224))}),
                     lambda d: d.update({image_key: np.full((3, 224, 224), 2.0)}), lambda d: d.update(task=["bad"])]
        for index, mutate in enumerate(mutations):
            bad = deepcopy(sample);mutate(bad)
            with self.subTest(index=index), self.assertRaises(ValueError):self.apply(spec, bad)
        with self.assertRaises(ValueError):self.apply(spec, sample, action_dim=9)

    def test_missing_gripper_range_skips_only_bounds_checks_and_keeps_real_values(self):
        spec = composition();spec.pop("gripper_range")
        for key in ("position_unit", "joint_unit", "coordinate_frame"):spec.pop(key)
        sample = self.sample(spec)
        state_key = next(field["key"] for field in spec["state_fields"] if field["kind"] == "gripper")
        sample[state_key][:] = 1200.0
        sample["actions"][:, -1] = -50.0
        output = self.apply(spec, sample)
        np.testing.assert_array_equal(output["state"][:, -1], [1200.0, 1200.0])
        self.assertIs(output["actions"], sample["actions"])
        for field in (state_key, "actions"):
            for nonfinite in (np.nan, np.inf, -np.inf):
                bad = deepcopy(sample);bad[field].flat[-1] = nonfinite
                with self.subTest(field=field, value=nonfinite), self.assertRaisesRegex(ValueError, "有限实数"):
                    self.apply(spec, bad)
        spec["gripper_range"] = None
        np.testing.assert_array_equal(self.apply(spec, sample)["state"], output["state"])

    def test_declared_gripper_range_checks_both_state_and_actions(self):
        spec = composition();sample = self.sample(spec)
        state_key = next(field["key"] for field in spec["state_fields"] if field["kind"] == "gripper")
        for field in (state_key, "actions"):
            for outside in (-0.1, 0.2):
                bad = deepcopy(sample);bad[field].flat[-1] = outside
                with self.subTest(field=field, value=outside), self.assertRaisesRegex(ValueError, "超出显式声明范围"):
                    self.apply(spec, bad)
        sample[state_key][0, 0] = 0.0;sample[state_key][-1, 0] = 0.1
        sample["actions"][0, -1] = 0.0;sample["actions"][-1, -1] = 0.1
        self.apply(spec, sample)

    def test_automatic_prompt_prefers_task_then_prompt_and_allows_no_language(self):
        spec = composition();sample = self.sample(spec);spec["prompt_key"] = ""
        cases = [({"task": "task text", "prompt": "fallback"}, "task text"),
                 ({"task": np.asarray("scalar task"), "prompt": "fallback"}, "scalar task"),
                 ({"prompt": "prompt text"}, "prompt text"),
                 ({"task": " \t", "prompt": np.asarray("scalar fallback")}, "scalar fallback"),
                 ({"task": "", "prompt": " \t"}, ""), ({}, "")]
        for candidates, expected in cases:
            data = {key: value for key, value in sample.items() if key != "task"};data.update(candidates)
            with self.subTest(candidates=candidates):
                output = self.apply(spec, data)
                self.assertEqual(output["prompt"], expected)
                self.assertIs(output["actions"], data["actions"])

    def test_automatic_prompt_rejects_bad_types_instead_of_stringifying_or_falling_back(self):
        spec = composition();sample = self.sample(spec);spec["prompt_key"] = None
        for key in ("task", "prompt"):
            for invalid in (1, False, None, {}, [], ["text"], np.asarray(["text"]), np.asarray(1)):
                bad = {name: value for name, value in sample.items() if name != "task"}
                bad[key] = invalid
                if key == "task":bad["prompt"] = "must not hide invalid task"
                with self.subTest(key=key, value=invalid), self.assertRaisesRegex(ValueError, "标量文本"):
                    self.apply(spec, bad)

    def test_automatic_prompt_skips_task_and_prompt_claimed_as_numeric_sources(self):
        spec = composition();sample = self.sample(spec);spec["prompt_key"] = ""
        spec["action_key"] = "task";sample["task"] = sample.pop("actions")
        sample["prompt"] = "free prompt"
        self.assertEqual(self.apply(spec, sample)["prompt"], "free prompt")
        old_key = spec["state_fields"][0]["key"]
        spec["state_fields"][0]["key"] = "prompt";sample["prompt"] = sample.pop(old_key)
        self.assertEqual(self.apply(spec, sample)["prompt"], "")
        spec = composition();sample = self.sample(spec);spec["prompt_key"] = ""
        old_key = spec["cameras"][0]["key"]
        spec["cameras"][0]["key"] = "task";sample["task"] = sample.pop(old_key)
        sample["prompt"] = "camera name does not imply text"
        self.assertEqual(self.apply(spec, sample)["prompt"], sample["prompt"])

    def test_automatic_prompt_skips_namespaces_claimed_by_nested_or_literal_slash_sources(self):
        for nested in (True, False):
            spec = composition();sample = self.sample(spec);spec["prompt_key"] = ""
            state_key = spec["state_fields"][0]["key"]
            state = sample.pop(state_key);actions = sample.pop("actions")
            spec["state_fields"][0]["key"] = "task/joints";spec["action_key"] = "prompt/actions"
            sample["task"] = {"joints": state};sample["prompt"] = {"actions": actions}
            if not nested:
                sample["task/joints"] = state;sample["prompt/actions"] = actions
                # The declared literal source still reserves the parent namespace.
                sample["task"] = 42;sample["prompt"] = np.asarray([1, 2])
            with self.subTest(nested=nested):
                output = self.apply(spec, sample)
                self.assertEqual(output["prompt"], "")
                np.testing.assert_array_equal(output["state"][:, :3], state)
                self.assertIs(output["actions"], actions)

    def test_explicit_prompt_never_falls_back_or_accepts_empty_text(self):
        spec = composition();sample = self.sample(spec);sample["prompt"] = "fallback"
        for value in ("", " \t", 1, None, np.asarray(["text"])):
            bad = dict(sample);bad["task"] = value
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "文本"):
                self.apply(spec, bad)
        sample.pop("task")
        with self.assertRaisesRegex(ValueError, "样本缺少声明的数据字段"):
            self.apply(spec, sample)
        spec["prompt_key"] = "language/text";sample["language"] = {"text": np.asarray("nested explicit")}
        self.assertEqual(self.apply(spec, sample)["prompt"], "nested explicit")

    def test_auxiliary_labels_are_explicit_and_numeric(self):
        spec = composition();spec["aux_keys"] = ["value_target", "is_positive"]
        sample = self.sample(spec);sample.update(value_target=np.asarray([-0.5]), is_positive=np.asarray([1]))
        self.assertEqual(self.apply(spec, sample)["value_target"][0], -0.5)
        sample["is_positive"] = np.asarray([2])
        with self.assertRaises(ValueError):self.apply(spec, sample)

    def test_stage_progress_repack_uses_selected_physical_column(self):
        spec = composition()
        spec.update(aux_keys=["stage_progress_gt"], stage_progress_key="annotation.progress")
        sample = self.sample(spec)
        sample.update({"stage_progress_gt": 0.5, "annotation.progress": 0.25})
        self.assertEqual(self.apply(spec, sample)["stage_progress_gt"].item(), 0.25)
        for invalid in (True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "annotation.progress"):
                self.apply(spec, {**sample, "annotation.progress": invalid})
        del sample["annotation.progress"]
        with self.assertRaisesRegex(ValueError, "annotation.progress"):
            self.apply(spec, sample)


@unittest.skipIf(np is None, "NumPy required for real pipeline checks")
class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory();self.addCleanup(self.directory.cleanup)
        self.repo = Path(self.directory.name);(self.repo / "meta").mkdir()
        self.tokenizer_calls = []
        namespace = {"np": np, "dataclasses": dataclasses, "random": random, "DataTransformFn": object,
                     "image_tools": types.SimpleNamespace(resize_with_pad=lambda image, h, w: image),
                     "ACP_POSITIVE_TAG": "Advantage: positive", "ACP_NEGATIVE_TAG": "Advantage: negative"}
        actual_definitions(ROOT / "src/openpi/transforms.py", {
            "Group", "InjectDefaultPrompt", "ResizeImages", "TokenizePrompt", "PadActionsOnly", "PadStatesAndActions",
            "FlattenState", "PadKai0StateTokens", "PadKai0Actions", "KeepModelKeys", "ACPConditionPrompt", "InjectActionLossMask",
            "build_acp_tagged_task", "pad_to_dim"}, namespace)
        namespace["MODEL_KEYS"] = {"state", "actions", "image", "image_mask", "tokenized_prompt", "tokenized_prompt_mask", "value_target"}
        transforms = types.ModuleType("openpi.transforms")
        transforms.__dict__.update(namespace)
        transforms.TokenizeFASTInputs = type("TokenizeFASTInputs", (), {})
        transforms.TokenizeHybridInput = type("TokenizeHybridInput", (), {})
        @dataclasses.dataclass
        class Pi0Config:
            action_dim: int = 32
            action_horizon: int = 16
            max_token_len: int = 32
            pi05: bool = True
            discrete_state_input: bool = False
            image_keys: tuple[str, ...] | None = None
            depth_keys: tuple[str, ...] | None = None
        @dataclasses.dataclass
        class Pi0GripperConfig(Pi0Config):
            gripper_binary_indices: tuple[int, ...] | None = None
        class Pi0ValueConfig(Pi0Config):pass
        @dataclasses.dataclass
        class Pi0StageProgressConfig(Pi0Config):
            stage_count: int = 1
        class Pi0MemConfig(Pi0Config):pass
        class Pi0RTCConfig(Pi0Config):pass
        self.models = types.SimpleNamespace(Pi0Config=Pi0Config, Pi0ValueConfig=Pi0ValueConfig,
                                            Pi0GripperConfig=Pi0GripperConfig, Pi0MemConfig=Pi0MemConfig,
                                            Pi0RTCConfig=Pi0RTCConfig, Pi0StageProgressConfig=Pi0StageProgressConfig)
        @dataclasses.dataclass(frozen=True)
        class DataConfig:
            repo_id: str
            norm_stats: object = None
            asset_id: str | None = None
            repack_transforms: object = None
            data_transforms: object = None
            model_transforms: object = None
            normalize_masks: object = None
            use_quantile_norm: bool = False
            action_sequence_keys: tuple = ()
            action_loss_mask: tuple | None = None
            prompt_from_task: bool = False
            robot_type: str | None = None
        self.base = DataConfig(str(self.repo), norm_stats={"state": object(), "actions": object()},
                               asset_id="registered-norm", robot_type="ARM=1,G=0,H=0")
        calls = self.tokenizer_calls
        class PaligemmaTokenizer:
            def __init__(self, max_len):self.max_len = max_len
            def tokenize(self, prompt, state=None, robot_type=None):
                calls.append({"prompt": prompt, "state": state, "robot_type": robot_type})
                return np.asarray([1, 2], dtype=np.int32), np.asarray([True, True])
        package = types.ModuleType("openpi");package.__path__ = [];package.transforms = transforms
        models = types.ModuleType("openpi.models");models.__path__ = [];package.models = models
        training = types.ModuleType("openpi.training");training.__path__ = [];package.training = training
        modules = {"openpi": package, "openpi.transforms": transforms, "openpi.models": models,
                   "openpi.training": training, "openpi.training.composed_processing": COMPOSED}
        for name, value in (("pi0_config", Pi0Config), ("pi0_gripper", Pi0GripperConfig), ("pi0_value", Pi0ValueConfig),
                            ("pi0_stage_progress", Pi0StageProgressConfig), ("tokenizer", PaligemmaTokenizer)):
            module = types.ModuleType("openpi.models." + name)
            setattr(module, "PaligemmaTokenizer" if name == "tokenizer" else value.__name__, value)
            setattr(models, name, module);modules[module.__name__] = module
        models.pi0_config.Pi0RTCConfig = Pi0RTCConfig
        self.patch = patch.dict(sys.modules, modules);self.patch.start();self.addCleanup(self.patch.stop)
        self.transforms = transforms
        shared = {"dataclasses": dataclasses, "_transforms": transforms}
        actual_definitions(ROOT / "src/openpi/training/config.py", {"_set_robot_type"}, shared)
        self.set_robot_type = shared["_set_robot_type"]
        config_tree = ast.parse((ROOT / "src/openpi/training/config.py").read_text())
        factory = next(node for node in config_tree.body if isinstance(node, ast.ClassDef) and node.name == "ComposableDataConfig")
        hook = next(node for node in factory.body if isinstance(node, ast.FunctionDef) and node.name == "processing_sample_config")
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), hook], type_ignores=[])
        namespace = {"pathlib": types.SimpleNamespace(Path=Path)}
        exec(compile(ast.fix_missing_locations(module), str(ROOT / "src/openpi/training/config.py"), "exec"), namespace)
        self.sample_hook = namespace["processing_sample_config"]

    def build(self, spec=None, *, model=None, stage="sft", dropout=0.0, action_shape=None, features=None, sample_only=False):
        spec = deepcopy(spec if spec is not None else composition())
        model = model if model is not None else self.models.Pi0Config()
        shape = action_shape if action_shape is not None else [model.action_horizon, sum(x["width"] for x in spec["action_layout"])]
        (self.repo / "meta/info.json").write_text(json.dumps({"features": {
            **(features or {}), spec["action_key"]: {"shape": shape}}}))
        factory = types.SimpleNamespace(repo_id=str(self.repo), composition=spec, training_stage=stage, acp_dropout=dropout,
                                        assets=types.SimpleNamespace(assets_dir=str(self.repo / "norm"), asset_id="."),
                                        create_base_config=lambda *args: self.base)
        if sample_only:return self.sample_hook(factory, self.repo, model)
        return COMPOSED.compose_data_config(factory, self.repo, model)

    def sample(self, spec):return NumericTests.sample(self, spec)

    def test_builder_keeps_paths_masks_norm_mode_and_loader_chunk_shape_explicit(self):
        spec = composition();actual = self.build(spec)
        self.assertEqual(actual.repo_id, str(self.repo));self.assertEqual(actual.normalize_masks, COMPOSED.normalization_masks(spec))
        self.assertTrue(actual.use_quantile_norm);self.assertEqual(actual.action_sequence_keys, ())
        spec["normalization"] = "zscore"
        self.assertFalse(self.build(spec, action_shape=[10]).use_quantile_norm)
        self.assertEqual(self.build(spec, action_shape=[10]).action_sequence_keys, ("actions",))
        with self.assertRaises(ValueError):self.build(spec, action_shape=[15, 10])
        with self.assertRaises(ValueError):self.build(spec, action_shape=[16, 9])

    def test_global_stage_annotation_pipeline_accepts_unlabeled_observations(self):
        spec = composition()
        model = self.models.Pi0StageProgressConfig(stage_count=1)
        data = self.build(spec, model=model, stage="stage_annotation")
        sample = self.sample(spec)
        for transform in (*data.repack_transforms.inputs, *data.data_transforms.inputs, *data.model_transforms.inputs):
            sample = transform(sample)
        self.assertIn("tokenized_prompt", sample)
        self.assertNotIn("stage_progress_gt", sample)
        with self.assertRaisesRegex(ValueError, "阶段进度训练需要显式"):
            self.build(spec, model=model, stage="stage_progress")
        with self.assertRaisesRegex(ValueError, "stage_count=1"):
            self.build(spec, model=self.models.Pi0StageProgressConfig(stage_count=2), stage="stage_annotation")

    def test_builder_carries_augmentation_without_applying_it_to_composed_pixels(self):
        spec = composition()
        camera = spec["cameras"][0]
        camera["augmentation"] = "crop_rotate_color"
        data = self.build(spec)
        repack, = data.repack_transforms.inputs
        inputs, = data.data_transforms.inputs
        self.assertEqual(inputs.composition["cameras"][0]["augmentation"], "crop_rotate_color")
        sample = self.sample(spec)
        composed = inputs(repack(sample))
        self.assertNotIn("image_augmentation", composed)
        np.testing.assert_array_equal(composed["image"][camera["slot"]], sample[camera["key"]].transpose(1, 2, 0))

    def test_composite_sft_pipeline_preserves_raw_vectors_and_only_applies_declared_normalization_and_padding(self):
        namespace = {"np": np, "dataclasses": dataclasses, "partial": partial, "DataTransformFn": object}
        actual_definitions(ROOT / "src/openpi/transforms.py", {"Normalize"}, namespace)
        normalizer = namespace["Normalize"](None)
        stats = types.SimpleNamespace(mean=np.arange(14, dtype=np.float64) - 3,
                                      std=np.arange(14, dtype=np.float64) + 1)
        for pi05 in (False, True):
            for mode in ("absolute", "delta"):
                for normalize in (False, True):
                    with self.subTest(pi05=pi05, mode=mode, normalize=normalize):
                        spec = composite_composition(); spec["action_mode"] = mode
                        spec["state_fields"][0]["normalize"] = normalize
                        spec["action_layout"][0]["normalize"] = normalize
                        sample = self.sample(spec)
                        sample["observation.state"] = np.arange(14, dtype=np.float64) - 10
                        sample["actions"] = np.arange(16 * 14, dtype=np.float64).reshape(16, 14) - 100
                        original_state = sample["observation.state"].copy()
                        original_actions = sample["actions"].copy()
                        data = self.build(spec, model=self.models.Pi0Config(pi05=pi05))
                        value = sample
                        for transform in (*data.repack_transforms.inputs, *data.data_transforms.inputs):
                            value = transform(value)
                        np.testing.assert_array_equal(value["state"], original_state[None, :])
                        np.testing.assert_array_equal(value["actions"], original_actions)
                        self.assertEqual(data.normalize_masks, {"state": (normalize,) * 14, "actions": (normalize,) * 14})
                        normalized = {}
                        for key in ("state", "actions"):
                            normalized[key] = normalizer._normalize(value[key], stats, norm_mask=data.normalize_masks[key])
                            expected = (value[key] - stats.mean) / (stats.std + 1e-6) if normalize else value[key]
                            np.testing.assert_allclose(normalized[key], expected)
                        value = {**value, **normalized}
                        for transform in data.model_transforms.inputs:
                            value = transform(value)
                        self.assertEqual(value["actions"].shape, (16, 32))
                        np.testing.assert_array_equal(value["actions"][:, :14], normalized["actions"])
                        np.testing.assert_array_equal(value["actions"][:, 14:], 0)
                        np.testing.assert_array_equal(value["state"][:14], normalized["state"].reshape(-1))
                        self.assertEqual(value["state"].shape, (14 if pi05 else 32,))
                        if not pi05: np.testing.assert_array_equal(value["state"][14:], 0)
                        self.assertEqual(data.action_loss_mask, (1.0,) * 14 + (0.0,) * 18)
                        np.testing.assert_array_equal(sample["observation.state"], original_state)
                        np.testing.assert_array_equal(sample["actions"], original_actions)

    def test_shared_action_dimension_mask_round_trips_after_model_padding(self):
        namespace = {"np": np, "dataclasses": dataclasses, "partial": partial, "DataTransformFn": object}
        actual_definitions(ROOT / "src/openpi/transforms.py",
                           {"Normalize", "Unnormalize", "_assert_normalization_stats"}, namespace)
        spec = composite_composition()
        mask = [True, False] * 7
        spec["action_layout"][0]["normalize_mask"] = mask
        data = self.build(spec)
        self.assertEqual(data.normalize_masks, {"state": (True,) * 14, "actions": tuple(mask)})
        self.assertEqual(data.action_loss_mask, (1.0,) * 14 + (0.0,) * 18)
        physical = np.arange(16 * 14, dtype=np.float64).reshape(16, 14) - 100
        stats = types.SimpleNamespace(mean=np.arange(14) - 3, std=np.arange(14) + 1,
                                      q01=np.arange(14) - 10, q99=np.arange(14) + 40,
                                      min=np.arange(14) - 20, max=np.arange(14) + 80)
        suffix = np.broadcast_to(np.arange(18), (16, 18))
        for method in ("zscore", "quantile", "minmax"):
            with self.subTest(method=method):
                normalize = namespace["Normalize"](None, method=method)
                unnormalize = namespace["Unnormalize"](None, method=method)
                if method == "zscore":
                    forward, inverse = normalize._normalize, unnormalize._unnormalize
                    scaled = (physical - stats.mean) / (stats.std + 1e-6)
                else:
                    forward, inverse = normalize._normalize_quantile, unnormalize._unnormalize_quantile
                    low, high = (stats.q01, stats.q99) if method == "quantile" else (stats.min, stats.max)
                    scaled = (physical - low) / (high - low + 1e-6) * 2 - 1
                normalized = forward(physical, stats, norm_mask=data.normalize_masks["actions"])
                np.testing.assert_allclose(normalized, np.where(mask, scaled, physical))
                padded = np.concatenate([normalized, suffix], axis=-1)
                restored = inverse(padded, stats, norm_mask=data.normalize_masks["actions"])
                np.testing.assert_allclose(restored[:, :14], physical, atol=1e-12)
                np.testing.assert_array_equal(restored[:, 14:], suffix)

    def test_sample_hook_uses_training_data_pipeline_and_norm_without_importing_tokenizer(self):
        spec = composition();key = spec["cameras"][0]["key"]
        spec["cameras"][0]["layout"] = "hwc"
        features = {key: {"dtype": "video", "shape": [224, 224, 3]}}
        normal = self.build(spec, features=features)
        models_package = sys.modules["openpi.models"]
        tokenizer_module = models_package.tokenizer
        del models_package.tokenizer
        try:
            with patch.dict(sys.modules, {"openpi.models.tokenizer": None}):
                checked = self.build(spec, features=features, sample_only=True)
        finally:
            models_package.tokenizer = tokenizer_module
        self.assertEqual(list(checked.model_transforms.inputs), [])
        self.assertEqual(checked.model_transforms.outputs, ())
        self.assertIs(checked.norm_stats, normal.norm_stats)
        for field in ("repo_id", "asset_id", "normalize_masks", "use_quantile_norm", "action_sequence_keys", "action_loss_mask", "prompt_from_task"):
            self.assertEqual(getattr(checked, field), getattr(normal, field))
        sample = self.sample(spec)
        def apply(config, data):
            for transform in (*config.repack_transforms.inputs, *config.data_transforms.inputs):data = transform(data)
            return data
        expected, actual = apply(normal, sample), apply(checked, sample)
        np.testing.assert_array_equal(actual["state"], expected["state"])
        np.testing.assert_array_equal(actual["actions"], expected["actions"])
        for slot in actual["image"]:np.testing.assert_array_equal(actual["image"][slot], expected["image"][slot])
        self.assertEqual(actual["image"][spec["cameras"][0]["slot"]].shape, (224, 224, 3))
        self.assertEqual(sample[key].shape, (3, 224, 224))
        self.assertEqual(self.tokenizer_calls, [])

    def test_sample_hook_rejects_remote_norm_paths_before_loading_them(self):
        factory = types.SimpleNamespace(repo_id=str(self.repo),
            assets=types.SimpleNamespace(assets_dir="gs://bucket/norm", asset_id="."),
            create_base_config=lambda *args: self.fail("sample checks must not download normalization assets"))
        with self.assertRaisesRegex(ValueError, "本机绝对归一化参数路径"):
            self.sample_hook(factory, self.repo, self.models.Pi0Config())
        factory.assets.assets_dir = str(self.repo)
        factory.assets.asset_id = "https://example.invalid/norm"
        with self.assertRaisesRegex(ValueError, "本机绝对归一化参数路径"):
            self.sample_hook(factory, self.repo, self.models.Pi0Config())

    def test_sample_hook_can_skip_reference_norm_without_skipping_data_transforms(self):
        spec = composition()
        model = self.models.Pi0Config()
        (self.repo / "meta/info.json").write_text(json.dumps({"features": {
            spec["action_key"]: {"shape": [model.action_horizon, sum(row["width"] for row in spec["action_layout"])]}}}))
        calls = []
        def base(*args, **kwargs):
            self.assertEqual(kwargs, {"load_norm_stats": False})
            calls.append(kwargs)
            return dataclasses.replace(self.base, norm_stats=None)
        factory = types.SimpleNamespace(repo_id=str(self.repo), composition=spec, training_stage="sft", acp_dropout=0.,
            assets=types.SimpleNamespace(assets_dir=str(self.repo / "historical-norm"), asset_id="."), create_base_config=base)
        checked = self.sample_hook(factory, self.repo, model, load_norm_stats=False)
        self.assertEqual(calls, [{"load_norm_stats": False}])
        self.assertIsNone(checked.norm_stats)
        self.assertTrue(checked.repack_transforms.inputs)
        self.assertTrue(checked.data_transforms.inputs)

    def test_decoded_image_and_video_layouts_use_the_same_checked_repack(self):
        for dtype in ("image", "video"):
            for layout in ("chw", "hwc"):
                for history in (False, True):
                    spec = composition();camera = spec["cameras"][0];key = camera["key"]
                    camera.update(layout=layout, time_index=-1 if history else None)
                    frame_shape = [3, 4, 5] if layout == "chw" else [4, 5, 3]
                    source_shape = [2, *frame_shape] if history else frame_shape
                    config = self.build(spec, features={key: {"dtype": dtype, "shape": source_shape}}, sample_only=True)
                    sample = self.sample(spec)
                    decoded_shape = (2, 3, 4, 5) if history else (3, 4, 5)
                    sample[key] = np.full(decoded_shape, 0.5, dtype=np.float32)
                    with self.subTest(dtype=dtype, layout=layout, history=history):
                        output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
                        image = output["image"][camera["slot"]]
                        self.assertEqual(image.shape, (4, 5, 3));self.assertEqual(image.dtype, np.uint8)
                        np.testing.assert_array_equal(image, 127)
                        for bad_shape in ((1, 4, 5), (3, 5, 4), (2, 3, 4, 5) if not history else (3, 4, 5)):
                            bad = {**sample, key: np.zeros(bad_shape, dtype=np.float32)}
                            with self.assertRaisesRegex(ValueError, "CHW/TCHW"):
                                config.repack_transforms.inputs[0](bad)

    def test_dynamic_views_include_actual_and_selected_slots_in_stable_order(self):
        spec = composition(bimanual=True)
        spec["cameras"].append({**spec["cameras"][0], "key": "head", "slot": "base_0_rgb"})
        default = self.build(spec, sample_only=True)
        sample = self.sample(spec)
        result = default.data_transforms.inputs[0](default.repack_transforms.inputs[0](sample))
        self.assertEqual(tuple(result["image"]), COMPOSED.DEFAULT_SLOTS)

        # Non-legacy slots are sorted even if source row or model order differs.
        extra_slots = tuple(f"Cam-{index:02d}" for index in reversed(range(18)))
        for slot in extra_slots:
            spec["cameras"].append({**spec["cameras"][0], "key": f"observation.images.{slot}", "slot": slot})
        expected_order = (*COMPOSED.DEFAULT_SLOTS, *sorted(extra_slots))
        extended = self.build(spec, sample_only=True)
        sample = self.sample(spec)
        result = extended.data_transforms.inputs[0](extended.repack_transforms.inputs[0](sample))
        self.assertEqual(extended.data_transforms.inputs[0].model_slots, tuple(sorted(expected_order)))
        self.assertEqual(tuple(result["image"]), expected_order)
        self.assertTrue(all(result["image_mask"].values()))
        for slot in extra_slots:
            np.testing.assert_array_equal(result["image"][slot], sample[f"observation.images.{slot}"].transpose(1, 2, 0))

        # A mixed-source model can explicitly select a view absent in this source.
        model = self.models.Pi0Config(image_keys=("second_source", *reversed(expected_order)))
        explicit = self.build(spec, model=model, sample_only=True)
        result = explicit.data_transforms.inputs[0](explicit.repack_transforms.inputs[0](sample))
        self.assertEqual(explicit.data_transforms.inputs[0].model_slots, model.image_keys)
        self.assertEqual(tuple(result["image"]), (*expected_order, "second_source"))
        self.assertFalse(result["image_mask"]["second_source"])
        np.testing.assert_array_equal(result["image"]["second_source"], 0)

    def test_rendered_depth_uses_codec_layout_and_preserves_channel_values(self):
        for dtype, layout, history in (("video", "chw", False), ("image", "hwc", True)):
            with self.subTest(dtype=dtype, layout=layout, history=history):
                spec = composition()
                camera = {**spec["cameras"][0], "key": "head_depth", "slot": "head-Range", "kind": "depth",
                          "layout": layout, "time_index": -1 if history else None,
                          "depth_min": 100, "depth_max": 300}
                spec["cameras"].append(camera)
                frame_shape = [3, 4, 5] if layout == "chw" else [4, 5, 3]
                shape = [2, *frame_shape] if history else frame_shape
                features = {"head_depth": {"dtype": dtype, "shape": shape}}
                selected = self.models.Pi0Config(depth_keys=(camera["slot"],))
                config = self.build(spec, model=selected, features=features, sample_only=True)
                processor = config.data_transforms.inputs[0]
                self.assertEqual(processor.rendered_depth_keys, ("head_depth",))
                self.assertEqual(processor.model_slots, (*COMPOSED.DEFAULT_SLOTS, camera["slot"]))
                sample = self.sample(spec)
                pixels = np.broadcast_to(np.array([0.0, 0.5, 1.0], dtype=np.float32)[:, None, None], (3, 4, 5))
                sample["head_depth"] = np.stack([np.zeros_like(pixels), pixels]) if history else pixels
                result = processor(config.repack_transforms.inputs[0](sample))
                depth = result["image"][camera["slot"]]
                self.assertEqual(depth.dtype, np.uint8)
                np.testing.assert_array_equal(depth, np.broadcast_to([0, 127, 255], (4, 5, 3)))
                self.assertTrue(result["image_mask"][camera["slot"]])
                invalid = {**sample, "head_depth": sample["head_depth"].astype(np.uint16)}
                with self.assertRaisesRegex(ValueError, "三通道深度图仅支持"):
                    processor(config.repack_transforms.inputs[0](invalid))
                with self.assertRaisesRegex(ValueError, "depth_keys"):
                    self.build(spec, features=features, sample_only=True)

                numeric = self.build(spec, model=selected, features={"head_depth": {"dtype": "float32", "shape": shape}},
                                     sample_only=True)
                if layout == "hwc":
                    sample["head_depth"] = np.moveaxis(sample["head_depth"], -3, -1)
                with self.assertRaisesRegex(ValueError, "只能有一个显式通道"):
                    numeric.data_transforms.inputs[0](numeric.repack_transforms.inputs[0](sample))

    def test_sample_config_keeps_raw_numeric_and_depth_arrays_on_their_original_contract(self):
        for kind, dtype, layout, shape in (("rgb", "float32", "hwc", [4, 5, 3]),
                                          ("depth", "image", "hwc", [4, 5, 1])):
            spec = composition();camera = spec["cameras"][0];key = camera["key"]
            camera.update(kind=kind, layout=layout)
            model = self.models.Pi0Config(depth_keys=(camera["slot"],)) if kind == "depth" else None
            config = self.build(spec, model=model, features={key: {"dtype": dtype, "shape": shape}}, sample_only=True)
            sample = self.sample(spec);sample[key] = np.full(shape, 0.5, dtype=np.float32)
            repacked = config.repack_transforms.inputs[0](sample)
            self.assertIs(repacked["_composition_camera_0"], sample[key])
            self.assertEqual(config.data_transforms.inputs[0](repacked)["image"][camera["slot"]].shape, (4, 5, 3))

    def test_sample_config_rejects_invalid_codec_channels_and_implicit_history_before_decoding(self):
        for shape, time_index in (([4, 5, 1], None), ([4, 5], None),
                                  ([2, 4, 5, 3], None), ([4, 5, 3], 0), ([2, 4, 5, 3], 2)):
            spec = composition();camera = spec["cameras"][0]
            camera.update(layout="hwc", time_index=time_index)
            with self.subTest(shape=shape, time_index=time_index), self.assertRaisesRegex(ValueError, "COMPOSITION_DATA_INVALID"):
                self.build(spec, features={camera["key"]: {"dtype": "video", "shape": shape}}, sample_only=True)

    def test_builder_accepts_optional_declarations_without_changing_training_contract(self):
        for factory in (composition, joint_composition):
            explicit = factory();expected = self.build(explicit)
            spec = {key: value for key, value in explicit.items()
                    if key not in {"position_unit", "joint_unit", "coordinate_frame", "gripper_range",
                                   "action_mode", "rotation_representation", "prompt_key"}}
            actual = self.build(spec)
            self.assertEqual(actual.normalize_masks, expected.normalize_masks)
            self.assertEqual(actual.action_loss_mask, expected.action_loss_mask)
            self.assertEqual(actual.action_sequence_keys, expected.action_sequence_keys)
            self.assertEqual(actual.use_quantile_norm, expected.use_quantile_norm)
            output = actual.data_transforms.inputs[0](actual.repack_transforms.inputs[0](self.sample(explicit)))
            self.assertEqual(output["state"].shape, (spec["state_history"], sum(field["width"] for field in spec["state_fields"])))
            self.assertEqual(output["actions"].shape, (16, sum(field["width"] for field in spec["action_layout"])))

    def test_automatic_prompt_reaches_tokenizer_without_forcing_lerobot_task_lookup(self):
        spec = composition();sample = self.sample(spec)
        self.assertTrue(self.build(spec).prompt_from_task)
        for explicit_key in ("", None):
            spec["prompt_key"] = explicit_key;config = self.build(spec)
            self.assertFalse(config.prompt_from_task)
            for keep_task in (True, False):
                data = deepcopy(sample)
                if not keep_task:data.pop("task")
                output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](data))
                for transform in config.model_transforms.inputs:output = transform(output)
                self.assertEqual(self.tokenizer_calls[-1]["prompt"], "move the cloth" if keep_task else "")
                self.assertIn("tokenized_prompt", output)

    def test_runtime_contract_is_json_and_does_not_load_norm_or_tokenizer(self):
        import hashlib
        spec = composition();model = self.models.Pi0Config()
        source = self.repo / "meta/info.json"
        source.write_text(json.dumps({"features": {"actions": {"shape": [10]}}}))
        factory = types.SimpleNamespace(repo_id=str(self.repo), composition=spec, training_stage="sft", acp_dropout=0.1,
            create_base_config=lambda *args: self.fail("lightweight contract must not load norm assets"))
        models_package = sys.modules["openpi.models"]
        tokenizer_module = models_package.tokenizer
        del models_package.tokenizer
        try:
            with patch.dict(sys.modules, {"openpi.models.tokenizer": None}):
                result = COMPOSED.composition_runtime_contract(factory, model)
        finally:
            models_package.tokenizer = tokenizer_module
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual(result, {"training_stage": "sft", "model_type": "Pi0Config", "pi05": True,
            "action_dim": 32, "action_horizon": 16, "raw_state_dim": 16, "raw_action_dim": 10,
            "state_history": 2, "normalization": "quantile", "acp_dropout": 0.1,
            "action_loss_mask": [1.0] * 10 + [0.0] * 22,
            "image_keys": list(COMPOSED.DEFAULT_SLOTS), "depth_keys": [],
            "action_sequence_keys": ["actions"], "action_metadata_sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        source.write_text(json.dumps({"features": {"actions": {"shape": [16, 10]}}}))
        self.assertEqual(COMPOSED.composition_runtime_contract(factory, model)["action_sequence_keys"], [])
        for unsupported in (type("Pi0Config", (), {"action_dim": 32, "action_horizon": 16})(),
                            self.models.Pi0MemConfig()):
            with self.subTest(model=type(unsupported).__name__), self.assertRaises(ValueError):
                COMPOSED.composition_runtime_contract(factory, unsupported)

    def test_real_model_transforms_pad_only_after_normalization_and_retain_tokenizer_tag(self):
        spec = composition();config = self.build(spec);sample = self.sample(spec)
        output = config.repack_transforms.inputs[0](sample)
        output = config.data_transforms.inputs[0](output)
        self.assertEqual(output["state"].shape, (2, 16));self.assertEqual(output["actions"].shape, (16, 10))
        config = self.set_robot_type(config, config.robot_type)
        for transform in config.model_transforms.inputs:output = transform(output)
        self.assertEqual(output["state"].shape, (32,));self.assertEqual(output["actions"].shape, (16, 32))
        np.testing.assert_array_equal(output["actions"][:, :10], sample["actions"])
        np.testing.assert_array_equal(output["actions"][:, 10:], 0)
        self.assertEqual(self.tokenizer_calls[0]["robot_type"], "ARM=1,G=0,H=0")
        self.assertNotIn("prompt", output)

    def test_state_tokenization_flattens_in_frame_order_when_configured(self):
        model = self.models.Pi0Config(discrete_state_input=True)
        for history in (1, 2):
            state = np.linspace(-1, 1, history * 14, dtype=np.float32).reshape(history, 14)
            for mode in ("standard", "flat_state"):
                with self.subTest(mode=mode, history=history):
                    spec = {**composite_composition(), "state_history": history, "model_transform": mode}
                    config = self.build(spec, model=model)
                    sample = self.sample(spec)
                    sample["observation.state"] = state
                    output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
                    for transform in config.model_transforms.inputs:
                        output = transform(output)
                    tokenized_state = self.tokenizer_calls[-1]["state"]
                    np.testing.assert_array_equal(tokenized_state, state.ravel() if mode == "flat_state" else state)
                    np.testing.assert_array_equal(output["actions"][:, :14], sample["actions"])
                    np.testing.assert_array_equal(output["actions"][:, 14:], 0)
                    self.assertEqual(config.action_loss_mask, (1.0,) * 14 + (0.0,) * 18)

    def test_kai0_state_token_padding_matches_the_normalized_kai0_tail(self):
        spec = {**composite_composition(), "model_transform": "kai0_pad32"}
        normalized = np.linspace(-0.9, 0.9, 14, dtype=np.float32)
        kai0_raw_padding = np.zeros(18)
        kai0_normalized_padding = (kai0_raw_padding - 0) / (0 - 0 + 1e-6) * 2 - 1
        expected = np.concatenate((normalized, kai0_normalized_padding))
        for model_type in (self.models.Pi0Config, self.models.Pi0RTCConfig):
            with self.subTest(model=model_type):
                config = self.build(spec, model=model_type(discrete_state_input=True))
                sample = self.sample(spec)
                output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
                self.assertEqual(output["state"].shape, (1, 14))
                self.assertEqual(config.normalize_masks["state"], (True,) * 14)
                output["state"] = normalized[None]
                for transform in config.model_transforms.inputs:
                    output = transform(output)
                np.testing.assert_array_equal(self.tokenizer_calls[-1]["state"], expected)
                np.testing.assert_array_equal(output["state"], expected)
                np.testing.assert_array_equal(output["actions"][:, :14], sample["actions"])
                np.testing.assert_array_equal(output["actions"][:, 14:], -1)
                self.assertEqual(config.action_loss_mask, (1.0,) * 32)
                output = self.transforms.InjectActionLossMask(config.action_loss_mask)(output)
                np.testing.assert_array_equal(output["action_loss_mask"], np.ones(32))

        model = self.models.Pi0Config(discrete_state_input=True)
        for bad_spec, bad_model in (
            ({**spec, "state_history": 2}, model),
            ({**joint_composition(), "model_transform": "kai0_pad32"}, model),
            (spec, dataclasses.replace(model, action_dim=24)),
            (spec, dataclasses.replace(model, discrete_state_input=False)),
        ):
            with self.subTest(spec=bad_spec, model=bad_model), self.assertRaisesRegex(
                    ValueError, "COMPOSITION_MODEL_UNSUPPORTED"):
                self.build(bad_spec, model=bad_model)

    def test_acp_conditions_the_prompt_and_preserves_kai0_padding_and_supervision(self):
        model = self.models.Pi0Config(discrete_state_input=True)
        spec = {**composite_composition(), "model_transform": "kai0_pad32", "aux_keys": ["is_positive"]}
        state = np.linspace(-0.9, 0.9, 14, dtype=np.float32)
        expected_state = np.pad(state, (0, 18), constant_values=-1)
        for method, padding in (("quantile", -1.0), ("zscore", 0.0)):
            config = self.build({**spec, "normalization": method}, model=model, stage="offline_rl")
            for label, advantage in ((1, "positive"), (0, "negative")):
                with self.subTest(method=method, label=label):
                    sample = self.sample(spec)
                    sample.update({"observation.state": state[None], "task": "Fold the cloth",
                                   "is_positive": np.asarray([label])})
                    output = config.repack_transforms.inputs[0](sample)
                    output = config.data_transforms.inputs[0](output)
                    for transform in config.model_transforms.inputs:
                        output = transform(output)
                    call = self.tokenizer_calls[-1]
                    self.assertEqual(call["prompt"], f"Fold the cloth\nAdvantage: {advantage}")
                    np.testing.assert_array_equal(call["state"], expected_state)
                    np.testing.assert_array_equal(output["actions"][:, :14], sample["actions"])
                    np.testing.assert_array_equal(output["actions"][:, 14:], padding)
                    self.assertEqual(config.action_loss_mask, (1.0,) * 32)
                    self.assertNotIn("is_positive", output)

        with self.assertRaisesRegex(ValueError, "ACP.*is_positive"):
            self.build({**spec, "aux_keys": []}, model=model, stage="offline_rl")
        with self.assertRaisesRegex(ValueError, "COMPOSITION_MODEL_UNSUPPORTED"):
            self.build({**spec, "model_transform": "flat_state"}, model=model, stage="offline_rl")

    def test_pi0_flattens_and_pads_state_without_silently_truncating(self):
        spec = joint_composition();model = self.models.Pi0Config(pi05=False)
        config = self.build(spec, model=model);sample = self.sample(spec)
        output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
        for transform in config.model_transforms.inputs:output = transform(output)
        self.assertEqual(output["state"].shape, (32,));self.assertEqual(output["actions"].shape, (16, 32))
        spec["state_history"] = 6
        with self.assertRaisesRegex(ValueError, "截断"):self.build(spec, model=model)

    def test_stage_auxiliary_contract_and_existing_acp_conditioning_are_preserved(self):
        spec = composition();spec["aux_keys"] = ["is_positive"]
        config = self.build(spec, stage="offline_rl");sample = self.sample(spec);sample["is_positive"] = np.asarray([1])
        output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
        for transform in config.model_transforms.inputs:output = transform(output)
        self.assertIn("Advantage: positive", self.tokenizer_calls[-1]["prompt"])
        self.assertNotIn("is_positive", output)  # The existing ACP transform consumes its indicator.
        spec["aux_keys"] = ["value_target"];model = self.models.Pi0ValueConfig()
        config = self.build(spec, model=model, stage="value");sample = self.sample(spec);sample["value_target"] = np.asarray([-0.5])
        output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
        for transform in config.model_transforms.inputs:output = transform(output)
        np.testing.assert_array_equal(output["value_target"], [-0.5])
        for stage in ("value", "offline_rl", "mem", ["sft"]):
            with self.subTest(stage=stage), self.assertRaises(ValueError):self.build(composition(), stage=stage)
        with self.assertRaises(ValueError):self.build(spec, model=self.models.Pi0Config(), stage="value")
        with self.assertRaises(ValueError):self.build(spec, model=model, stage="sft")
        for value in (True, -0.1, 1.1, float("nan")):
            with self.subTest(dropout=value), self.assertRaises(ValueError):self.build(composition(), dropout=value)

    def test_memory_hybrid_and_small_action_models_are_rejected(self):
        for model in (self.models.Pi0MemConfig(), types.SimpleNamespace(action_dim=32, action_horizon=16), self.models.Pi0Config(action_dim=9)):
            with self.subTest(model=type(model).__name__), self.assertRaises(ValueError):self.build(model=model)

    def test_dataset_loss_mask_covers_all_real_dimensions_and_overrides_stale_masks(self):
        spec = composition(bimanual=True)
        self.base = dataclasses.replace(self.base, action_loss_mask=(1.0,) * 10 + (0.0,) * 22)
        config = self.build(spec)
        self.assertEqual(config.action_loss_mask, (1.0,) * 20 + (0.0,) * 12)
        sample = self.sample(spec)
        output = config.data_transforms.inputs[0](config.repack_transforms.inputs[0](sample))
        for transform in config.model_transforms.inputs:output = transform(output)
        output = self.transforms.InjectActionLossMask(config.action_loss_mask)(output)
        np.testing.assert_array_equal(output["action_loss_mask"], [1.0] * 20 + [0.0] * 12)
        joint = joint_composition();joint["action_layout"][0]["width"] = 24
        self.assertEqual(self.build(joint).action_loss_mask, (1.0,) * 24 + (0.0,) * 8)

    def test_gripper_head_requires_explicit_real_layout_indices_and_raw_gripper_units(self):
        spec = composition(bimanual=True)
        model = self.models.Pi0GripperConfig(gripper_binary_indices=(9, 19))
        self.assertEqual(self.build(spec, model=model).action_loss_mask, (1.0,) * 20 + (0.0,) * 12)
        for indices in (None, (9,), (19, 9), (9, 9), (9, 20), (-1, 19), (True, 19), "9,19"):
            with self.subTest(indices=indices), self.assertRaisesRegex(ValueError, "gripper_binary_indices"):
                self.build(spec, model=self.models.Pi0GripperConfig(gripper_binary_indices=indices))
        spec["action_layout"][2]["normalize"] = True
        with self.assertRaisesRegex(ValueError, "禁止归一化"):self.build(spec, model=model)
        spec = joint_composition();spec["action_layout"].append({"arm": "left", "kind": "gripper", "width": 2, "normalize": False})
        model = self.models.Pi0GripperConfig(gripper_binary_indices=(6, 7))
        self.assertEqual(self.build(spec, model=model).action_loss_mask, (1.0,) * 8 + (0.0,) * 24)

    def test_model_views_must_use_all_declared_cameras_and_match_depth_semantics(self):
        spec = composition()
        for image_keys, depth_keys in ((("base_0_rgb",), None), (("left_wrist_0_rgb", "camera.invalid"), None),
                                     (("left_wrist_0_rgb", "left_wrist_0_rgb"), None),
                                     (("left_wrist_0_rgb",), ("left_wrist_0_rgb",)),
                                     (("left_wrist_0_rgb", "camera_depth"), None),
                                     (None, ("left_wrist_0_rgb",)), ((), ())):
            with self.subTest(images=image_keys, depth=depth_keys), self.assertRaises(ValueError):
                self.build(spec, model=self.models.Pi0Config(image_keys=image_keys, depth_keys=depth_keys))
        # A subset is valid when it includes every actual asset camera.
        self.build(spec, model=self.models.Pi0Config(image_keys=("left_wrist_0_rgb",)))
        spec = composition(bimanual=True)
        with self.assertRaisesRegex(ValueError, "所有实际视图"):
            self.build(spec, model=self.models.Pi0Config(image_keys=("left_wrist_0_rgb",)))
        spec = composition();spec["cameras"][0]["kind"] = "depth"
        with self.assertRaisesRegex(ValueError, "depth_keys"):self.build(spec)
        model = self.models.Pi0Config(depth_keys=("left_wrist_0_rgb",))
        self.build(spec, model=model)
        factory = types.SimpleNamespace(repo_id=str(self.repo), composition=spec, training_stage="sft", acp_dropout=0.1)
        contract = COMPOSED.composition_runtime_contract(factory, model)
        self.assertEqual(contract["image_keys"], ["base_0_rgb", "right_wrist_0_rgb"])
        self.assertEqual(contract["depth_keys"], ["left_wrist_0_rgb"])

    def test_implicit_views_match_the_legacy_model_classifier(self):
        spec = composition()
        spec["cameras"][0].update(slot="camera_depth")
        with self.assertRaisesRegex(ValueError, "显式配置模型 depth_keys"):
            self.build(spec)
        explicit_rgb = self.build(spec, model=self.models.Pi0Config(depth_keys=()), sample_only=True)
        explicit_views = explicit_rgb.data_transforms.inputs[0].model_slots
        self.assertEqual(explicit_views, ("base_0_rgb", "camera_depth", "left_wrist_0_rgb", "right_wrist_0_rgb"))

        spec["cameras"][0].update(kind="depth")
        implicit_depth = self.build(spec, sample_only=True)
        self.assertEqual(implicit_depth.data_transforms.inputs[0].model_slots,
                         (*COMPOSED.DEFAULT_SLOTS, "camera_depth"))

    def test_action_metadata_reader_rejects_symlink_fifo_and_oversized_json(self):
        source = self.repo / "meta/info.json";other = self.repo / "original.json"
        other.write_text(json.dumps({"features": {"actions": {"shape": [16, 10]}}}))
        source.symlink_to(other)
        with self.assertRaises(ValueError):COMPOSED._action_sequence_keys(str(self.repo), "actions", 16, 10)
        source.unlink();source.write_text(" " * (1024 * 1024 + 1))
        with self.assertRaises(ValueError):COMPOSED._action_sequence_keys(str(self.repo), "actions", 16, 10)
        source.unlink()
        import os
        os.mkfifo(source)
        with self.assertRaises(ValueError):COMPOSED._action_sequence_keys(str(self.repo), "actions", 16, 10)


if __name__ == "__main__":unittest.main()
