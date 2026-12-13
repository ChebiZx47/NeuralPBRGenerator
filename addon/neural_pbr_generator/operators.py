
import bpy
import os
import sys
import subprocess

from pathlib import Path
from bpy.props import StringProperty

from .config import (
    ENGINE_DIR,
    INFERENCE_SCRIPT,
    BOOTSTRAP_SCRIPT,
    CHECKPOINT,
    PACKAGES_DIR,
    OUTPUT_DIR,
    EXPECTED_SIZE,
    MAP_FILENAMES,
)


def _resolved_path(value):
    return Path(bpy.path.abspath(value)).expanduser()


def _get_blender_python():
    """Get the Python executable bundled with Blender."""

    python_path = getattr(
        bpy.app,
        "binary_path_python",
        "",
    )

    if not python_path:
        python_path = sys.executable

    return Path(python_path)


def _validate_installation():
    python_exe = _get_blender_python()

    required = {
        "Blender Python": python_exe,
        "Bootstrap script": BOOTSTRAP_SCRIPT,
        "Inference script": INFERENCE_SCRIPT,
        "Model checkpoint": CHECKPOINT,
    }

    return [
        f"{label}: {path}"
        for label, path in required.items()
        if not path.is_file()
    ]


def _read_log_tail(log_path, max_chars=2500):
    try:
        return Path(log_path).read_text(
            encoding="utf-8",
            errors="replace",
        )[-max_chars:].strip()
    except Exception:
        return "Could not read the generation log."


def _create_material(obj, output_dir):
    """Create and assign a Blender material from generated PBR maps."""

    paths = {
        key: output_dir / filename
        for key, filename in MAP_FILENAMES.items()
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Generated maps are missing: " + ", ".join(missing)
        )

    images = {}

    for key, path in paths.items():
        image = bpy.data.images.load(
            str(path),
            check_existing=True,
        )

        if image.has_data:
            image.reload()

        if key == "albedo":
            image.colorspace_settings.name = "sRGB"
        else:
            image.colorspace_settings.name = "Non-Color"

        images[key] = image

    material = bpy.data.materials.new(
        name="Neural PBR Material"
    )
    material.use_nodes = True

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    nodes.clear()

    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (900, 100)

    principled = nodes.new("ShaderNodeBsdfPrincipled")
    principled.location = (600, 100)

    links.new(
        principled.outputs["BSDF"],
        output.inputs["Surface"],
    )

    tex_coord = nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-1000, 100)

    if (
        getattr(obj.data, "uv_layers", None)
        and len(obj.data.uv_layers) > 0
    ):
        vector_output = tex_coord.outputs["UV"]
    else:
        vector_output = tex_coord.outputs["Generated"]

    def add_texture(key, label, location):
        node = nodes.new("ShaderNodeTexImage")
        node.label = label
        node.image = images[key]
        node.location = location
        node.interpolation = "Linear"

        links.new(
            vector_output,
            node.inputs["Vector"],
        )

        return node

    albedo_node = add_texture(
        "albedo",
        "Generated Albedo",
        (-700, 500),
    )

    roughness_node = add_texture(
        "roughness",
        "Generated Roughness",
        (-700, 200),
    )

    normal_node = add_texture(
        "normal",
        "Generated Normal",
        (-700, -100),
    )

    height_node = add_texture(
        "height",
        "Generated Height",
        (-700, -400),
    )

    links.new(
        albedo_node.outputs["Color"],
        principled.inputs["Base Color"],
    )

    links.new(
        roughness_node.outputs["Color"],
        principled.inputs["Roughness"],
    )

    normal_map = nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-350, -100)
    normal_map.space = "TANGENT"

    links.new(
        normal_node.outputs["Color"],
        normal_map.inputs["Color"],
    )

    bump = nodes.new("ShaderNodeBump")
    bump.location = (300, -150)
    bump.inputs["Strength"].default_value = 0.3
    bump.inputs["Distance"].default_value = 0.05

    links.new(
        height_node.outputs["Color"],
        bump.inputs["Height"],
    )

    links.new(
        normal_map.outputs["Normal"],
        bump.inputs["Normal"],
    )

    links.new(
        bump.outputs["Normal"],
        principled.inputs["Normal"],
    )

    # Assign the created material to the object.
    if obj.data.materials:
        slot_index = obj.active_material_index

        if slot_index >= len(obj.data.materials):
            slot_index = 0

        obj.data.materials[slot_index] = material
    else:
        obj.data.materials.append(material)
        slot_index = 0

    # Assign the new material to every polygon.
    for polygon in obj.data.polygons:
        polygon.material_index = slot_index

    obj.active_material_index = slot_index

    return material


class NEURALPBR_OT_SelectOutput(bpy.types.Operator):
    bl_idname = "neural_pbr.select_output"
    bl_label = "Select Output Folder"
    bl_description = "Choose the folder for generated PBR maps"

    directory: StringProperty(
        name="Output Folder",
        subtype="DIR_PATH",
    )

    def invoke(self, context, event):
        settings = context.scene.neural_pbr_settings

        self.directory = (
            settings.output_dir
            if settings.output_dir
            else str(OUTPUT_DIR)
        )

        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        settings = context.scene.neural_pbr_settings

        if not self.directory:
            self.report({"ERROR"}, "Select an output folder.")
            return {"CANCELLED"}

        output_dir = _resolved_path(self.directory)

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self.report(
                {"ERROR"},
                f"Cannot access output folder: {exc}",
            )
            return {"CANCELLED"}

        settings.output_dir = str(output_dir)
        settings.generated = False
        settings.status = f"Output folder: {output_dir}"

        return {"FINISHED"}


class NEURALPBR_OT_Generate(bpy.types.Operator):
    bl_idname = "neural_pbr.generate"
    bl_label = "Generate PBR"
    bl_description = (
        "Generate PBR maps and automatically create a Blender material"
    )
    bl_options = {"REGISTER"}

    _timer = None
    _process = None
    _log_handle = None
    _log_path = None
    _output_dir = None
    _target_object_name = None

    def invoke(self, context, event):
        settings = context.scene.neural_pbr_settings
        obj = context.active_object

        if obj is None or obj.type != "MESH":
            self.report(
                {"ERROR"},
                "Select a mesh object before generating PBR.",
            )
            settings.status = "Error: select a Mesh object first."
            return {"CANCELLED"}

        input_path = _resolved_path(settings.input_albedo)

        if not settings.input_albedo or not input_path.is_file():
            self.report(
                {"ERROR"},
                "Select a valid Albedo image first.",
            )
            settings.status = "Error: input Albedo image was not found."
            return {"CANCELLED"}

        missing = _validate_installation()

        if missing:
            message = (
                "Required project files were not found. "
                "Check the add-on installation."
            )

            self.report({"ERROR"}, message)
            settings.status = message

            for item in missing:
                print("[Neural PBR] Missing:", item)

            return {"CANCELLED"}

        output_dir = (
            _resolved_path(settings.output_dir)
            if settings.output_dir
            else Path(OUTPUT_DIR)
        )

        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            PACKAGES_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self.report(
                {"ERROR"},
                f"Cannot create required directories: {exc}",
            )
            settings.status = (
                f"Error: cannot create required directories ({exc})."
            )
            return {"CANCELLED"}

        self._output_dir = output_dir
        self._target_object_name = obj.name
        self._log_path = output_dir / "generation.log"

        python_exe = _get_blender_python()

        command = [
            str(python_exe),
            str(BOOTSTRAP_SCRIPT),
            "--input",
            str(input_path),
            "--checkpoint",
            str(CHECKPOINT),
            "--output-dir",
            str(output_dir),
            "--inference",
            str(INFERENCE_SCRIPT),
            "--engine",
            str(ENGINE_DIR),
            "--packages",
            str(PACKAGES_DIR),
            "--size",
            str(EXPECTED_SIZE),
        ]

        try:
            self._log_handle = open(
                self._log_path,
                "w",
                encoding="utf-8",
            )

            creationflags = (
                getattr(subprocess, "CREATE_NO_WINDOW", 0)
                if os.name == "nt"
                else 0
            )

            self._process = subprocess.Popen(
                command,
                cwd=str(ENGINE_DIR),
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )

        except Exception as exc:
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None

            self.report(
                {"ERROR"},
                f"Could not start generation: {exc}",
            )

            settings.status = (
                f"Error: could not start generation ({exc})."
            )
            return {"CANCELLED"}

        settings.generated = False
        settings.status = (
            "Preparing Python environment and generating PBR maps..."
        )

        self._timer = context.window_manager.event_timer_add(
            0.5,
            window=context.window,
        )

        context.window_manager.modal_handler_add(self)

        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self._stop_process(context)

            settings = context.scene.neural_pbr_settings
            settings.status = "Generation cancelled."

            return {"CANCELLED"}

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        if self._process is None:
            return {"CANCELLED"}

        return_code = self._process.poll()

        if return_code is None:
            if context.area:
                context.area.tag_redraw()

            return {"PASS_THROUGH"}

        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None

        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

        settings = context.scene.neural_pbr_settings

        missing_maps = [
            name
            for name in MAP_FILENAMES.values()
            if not (self._output_dir / name).is_file()
        ]

        if return_code != 0 or missing_maps:
            settings.generated = False

            log_tail = _read_log_tail(self._log_path)

            if return_code == 0:
                error_text = (
                    "Generation finished, but output maps are missing: "
                    + ", ".join(missing_maps)
                )
            else:
                error_text = (
                    f"Generation process exited with code {return_code}."
                )

            settings.status = error_text

            print("[Neural PBR]", error_text)
            print("[Neural PBR] Generation log:\n", log_tail)

            self.report({"ERROR"}, error_text)

            return {"CANCELLED"}

        obj = bpy.data.objects.get(self._target_object_name)

        if obj is None or obj.type != "MESH":
            settings.generated = False
            settings.status = (
                "Maps generated, but the original Mesh object "
                "no longer exists."
            )

            self.report({"ERROR"}, settings.status)
            return {"CANCELLED"}

        try:
            material = _create_material(
                obj,
                self._output_dir,
            )

        except Exception as exc:
            settings.generated = True
            settings.status = (
                f"Maps generated, but material creation failed: {exc}"
            )

            self.report(
                {"ERROR"},
                "Maps generated, but material creation failed.",
            )

            print("[Neural PBR] Material error:", exc)

            return {"CANCELLED"}

        settings.generated = True
        settings.status = (
            f"Complete! Material '{material.name}' assigned to '{obj.name}'."
        )

        self.report(
            {"INFO"},
            "PBR maps generated and material assigned successfully.",
        )

        print("[Neural PBR] Generated maps:", self._output_dir)
        print("[Neural PBR] Material assigned:", material.name)

        return {"FINISHED"}

    def _stop_process(self, context):
        if self._process and self._process.poll() is None:
            self._process.terminate()

            try:
                self._process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._process.kill()

        if self._log_handle:
            self._log_handle.close()
            self._log_handle = None

        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
            self._timer = None

    def cancel(self, context):
        self._stop_process(context)
