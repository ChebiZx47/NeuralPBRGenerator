import bpy

from .config import MAP_FILENAMES


class NEURALPBR_PT_Main(bpy.types.Panel):
    bl_label = "Neural PBR Generator"
    bl_idname = "NEURALPBR_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Neural PBR"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.neural_pbr_settings

        layout.label(text="Input Albedo", icon="IMAGE_DATA")
        layout.prop(settings, "input_albedo", text="")

        layout.separator()

        layout.label(text="Output Folder", icon="FILE_FOLDER")

        row = layout.row(align=True)
        row.label(
            text=settings.output_dir or "Not selected",
            icon="FILE_FOLDER",
        )
        row.operator(
            "neural_pbr.select_output",
            text="",
            icon="FILEBROWSER",
        )

        layout.separator()

        layout.operator(
            "neural_pbr.generate",
            text="Generate PBR",
            icon="SHADING_RENDERED",
        )

        layout.separator()

        layout.label(text="Generated Maps", icon="TEXTURE")

        for key, filename in MAP_FILENAMES.items():
            row = layout.row()
            row.label(text=key.capitalize(), icon="IMAGE")
            row.label(text=filename)

        if settings.status:
            layout.separator()
            box = layout.box()
            box.label(text="Status", icon="INFO")

            for line in settings.status.splitlines():
                box.label(text=line[:100])