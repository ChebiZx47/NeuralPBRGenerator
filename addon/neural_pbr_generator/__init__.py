bl_info = {
    "name": "Neural PBR Texture Generator",
    "author": "Neural PBR Texture Generator",
    "version": (0, 1, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > Neural PBR",
    "description": "Generate PBR texture maps from an Albedo image using a trained Multi-Head U-Net",
    "category": "Material",
}

import bpy

from .properties import NEURALPBR_PG_Settings
from .operators import (
    NEURALPBR_OT_SelectOutput,
    NEURALPBR_OT_Generate,
)
from .panels import NEURALPBR_PT_Main


CLASSES = (
    NEURALPBR_OT_SelectOutput,
    NEURALPBR_PG_Settings,
    NEURALPBR_OT_Generate,
    NEURALPBR_PT_Main,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)

    bpy.types.Scene.neural_pbr_settings = bpy.props.PointerProperty(
        type=NEURALPBR_PG_Settings
    )


def unregister():
    if hasattr(bpy.types.Scene, "neural_pbr_settings"):
        del bpy.types.Scene.neural_pbr_settings

    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
