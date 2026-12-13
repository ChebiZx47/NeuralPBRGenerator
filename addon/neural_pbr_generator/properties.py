import bpy
from bpy.props import StringProperty, BoolProperty

from .config import OUTPUT_DIR


class NEURALPBR_PG_Settings(bpy.types.PropertyGroup):
    input_albedo: StringProperty(
        name="Input Albedo",
        description="Select an Albedo image with a resolution of 1024x1024",
        subtype="FILE_PATH",
        default="",
    )

    output_dir: StringProperty(
        name="Save To",
        description="Folder where generated PBR maps will be saved",
        subtype="DIR_PATH",
        default=str(OUTPUT_DIR),
    )

    status: StringProperty(
        name="Status",
        default="Select an Albedo image to begin.",
    )

    generated: BoolProperty(
        name="Maps Generated",
        default=False,
    )