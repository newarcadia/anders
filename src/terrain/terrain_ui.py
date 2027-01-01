"""Operators and panels for Cutter's Blender terrain workflow."""

import re
import bpy
from bpy.props import BoolProperty, EnumProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper

from . import terrain
from .terrain_format import CHUNK_WIDTH, MAX_LAYERS


class ANDERS_OT_import_terrain(bpy.types.Operator, ImportHelper):
    bl_idname = "anders.import_terrain"
    bl_label = "Import Cutter Terrain"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".hwterrain"
    filter_glob: StringProperty(default="*.hwterrain", options={"HIDDEN"})

    def execute(self, context):
        try:
            terrain.import_exchange(context, self.filepath)
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class ANDERS_OT_export_terrain(bpy.types.Operator, ExportHelper):
    bl_idname = "anders.export_terrain"
    bl_label = "Export Terrain to Cutter"
    filename_ext = ".hwterrain"
    filter_glob: StringProperty(default="*.hwterrain", options={"HIDDEN"})

    def execute(self, context):
        try:
            terrain.export_exchange(context, terrain.resolve_root(context), self.filepath)
            self.report({"INFO"}, "Terrain exported. Import in Cutter, then Save and Build")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class ANDERS_OT_bake_terrain(bpy.types.Operator):
    bl_idname = "anders.bake_terrain"
    bl_label = "Bake Selected Meshes to Cutter Terrain"
    bl_options = {"REGISTER", "UNDO"}
    fit: BoolProperty(name="Fit to Terrain", default=True, description="Keep the source proportions and center it on the target grid")
    materials: BoolProperty(name="Bake Material Colors", default=True, description="Bake diffuse material colors into the native HW1 albedo atlas")
    preserve_meshes: BoolProperty(name="Preserve Source Surfaces", default=True, description="Keep source triangles as editable native meshes, including roofs, walls and caves. Replace previously retained surfaces")
    surface: EnumProperty(name="Multiple Floors", items=(("REJECT", "Reject", "Stop if rays intersect multiple surfaces"), ("HIGHEST", "Highest", "Keep the top surface"), ("LOWEST", "Lowest", "Keep the bottom surface")), default="REJECT")
    holes: EnumProperty(name="Missing Geometry", items=(("KEEP", "Keep Existing", "Keep target terrain where the source has no geometry"), ("REJECT", "Reject", "Require full source coverage")), default="KEEP")

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=420)

    def execute(self, context):
        try:
            missing, stacked = terrain.bake_selected_meshes(context, terrain.resolve_root(context), self.surface, self.holes, self.fit, self.materials, self.preserve_meshes)
            self.report({"INFO"}, f"Movement grid sampled. Kept {missing} uncovered samples; chose a floor at {stacked} stacked samples")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def find_layer_material(root):
    if root and root.type == "MESH" and root.data.materials:
        mat = root.data.materials[0]
        if mat and mat.use_nodes and mat.node_tree:
            return mat
    return None


def format_layer_name(material, index):
    name = str(material.get(f"cutter_layer_{index}_name", ""))
    name = name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    name = re.sub(r"_[0-9a-f]{20}_layer[0-9]+$", "", name, flags=re.IGNORECASE)
    name = " ".join(name.replace("_", " ").split())
    return name[:1].upper() + name[1:] if name else "Unnamed layer"


def active_layer_index(root, material):
    count = material.get("cutter_layer_count", 0)
    active = material.node_tree.nodes.active
    if active:
        prefix, _, index = active.name.rpartition(" ")
        if prefix in ("Cutter Mask", "Cutter Diffuse") and index.isdigit() and int(index) < count:
            return int(index)
    return max(0, min(count - 1, int(root.get("cutter_active_layer", 0))))


def can_edit_layers(context, root):
    return context.mode == "OBJECT" or (context.mode == "PAINT_TEXTURE" and context.object == root)


def find_panel_root(context):
    try:
        return terrain.resolve_root(context)
    except terrain.TerrainError:
        return None


class ANDERS_OT_paint_terrain_layer(bpy.types.Operator):
    bl_idname = "anders.paint_terrain_layer"
    bl_label = "Select Terrain Paint Layer"
    bl_description = "Choose a native terrain layer and target its mask or diffuse texture"
    bl_options = {"UNDO", "INTERNAL"}
    index: IntProperty(soft_min=0, soft_max=MAX_LAYERS - 1)
    target: EnumProperty(items=(("SELECT", "Select", "Select the layer in the sidebar"),
                                ("MASK", "Mask", "Paint this layer's coverage in white or black"),
                                ("DIFFUSE", "Diffuse", "Edit the layer's source color texture")),
                         default="MASK")

    @classmethod
    def description(cls, context, properties):
        mat = find_layer_material(find_panel_root(context))
        if mat is None:
            return cls.bl_description
        path = str(mat.get(f"cutter_layer_{properties.index}_name", ""))
        detail = {"SELECT": "Select terrain layer", "MASK": "Paint coverage (white adds, black removes)",
                  "DIFFUSE": "Paint the reusable source texture (changes every tile)"}[properties.target]
        return f"{detail}: {path}"

    def execute(self, context):
        try:
            root = terrain.resolve_root(context)
            material = find_layer_material(root)
            if not material or not 0 <= self.index < material.get("cutter_layer_count", 0):
                raise terrain.TerrainError("Select an existing terrain layer")
            if not can_edit_layers(context, root):
                raise terrain.TerrainError("Switch to Object Mode or Texture Paint on the Cutter terrain")
            target = self.target
            if target == "SELECT" and context.mode == "PAINT_TEXTURE":
                target = "MASK"
            name = "Cutter Diffuse" if target == "DIFFUSE" else "Cutter Mask"
            node = material.node_tree.nodes.get(f"{name} {self.index}")
            if not node or not node.image:
                raise terrain.TerrainError("This layer has no editable image")
            if target == "SELECT":
                root["cutter_active_layer"] = self.index
                material.node_tree.nodes.active = node
                return {"FINISHED"}
            if not root.visible_get():
                raise terrain.TerrainError("Show the native terrain before painting")
            uv_map = root.data.uv_layers.get("CutterTile" if target == "DIFFUSE" else "CutterMask")
            if uv_map is None:
                raise terrain.TerrainError("Terrain UV mapping is missing")
            if context.mode == "OBJECT":
                bpy.ops.object.select_all(action="DESELECT")
                root.select_set(True)
                context.view_layer.objects.active = root
            root.active_material_index = 0
            root.data.uv_layers.active = uv_map
            for item in material.node_tree.nodes:
                item.select = item == node
            material.node_tree.nodes.active = node
            root["cutter_active_layer"] = self.index
            # Single Image mode selects the exact image; the active UV prevents
            # painting a tiled texture when the intended target is its coverage.
            paint = context.scene.tool_settings.image_paint
            paint.mode = "IMAGE"
            paint.canvas = node.image
            if context.mode != "PAINT_TEXTURE":
                bpy.ops.object.mode_set(mode="TEXTURE_PAINT")
            paint.mode = "IMAGE"
            paint.canvas = node.image
            for area in context.screen.areas if context.screen else ():
                area.tag_redraw()
            self.report({"INFO"}, f"Painting layer {self.index + 1}: {format_layer_name(material, self.index)}")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class ANDERS_MT_terrain_layers(bpy.types.Menu):
    bl_idname = "ANDERS_MT_terrain_layers"
    bl_label = "Terrain Layers"

    def draw(self, context):
        root = find_panel_root(context)
        mat = find_layer_material(root)
        if not mat:
            return
        current = active_layer_index(root, mat)
        col = self.layout.column()
        col.enabled = can_edit_layers(context, root)
        for index in range(mat.get("cutter_layer_count", 0)):
            op = col.operator("anders.paint_terrain_layer", text=f"{index + 1:02d}   {format_layer_name(mat, index)}",
                              icon="CHECKMARK" if current == index else "TEXTURE")
            op.index, op.target = index, "SELECT"


class ANDERS_OT_terrain_preview_material(bpy.types.Operator):
    bl_idname = "anders.terrain_preview_material"
    bl_label = "Preview Materials"
    bl_description = "Toggle the blended material preview in this viewport. Turn it off to see the active paint image or solid geometry"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return context.space_data and context.space_data.type == "VIEW_3D"

    def execute(self, context):
        shading = context.space_data.shading
        shading.type = "SOLID" if shading.type == "MATERIAL" else "MATERIAL"
        return {"FINISHED"}


class ANDERS_PT_terrain(bpy.types.Panel):
    bl_label = "Terrain"
    bl_idname = "ANDERS_PT_terrain"
    bl_order = -1
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Anders"

    def draw(self, context):
        layout = self.layout
        root = find_panel_root(context)
        if root is None:
            layout.label(text="Open or select a Cutter terrain", icon="INFO")
            layout.operator("anders.import_terrain", text="Import terrain", icon="IMPORT")
            return
        width = root.get("cutter_grid_width", 0)
        chunks = width // CHUNK_WIDTH
        layout.label(text=f"Current: {chunks} x {chunks} chunks", icon="MESH_GRID")
        action = layout.column()
        action.scale_y = 1.4
        action.enabled = can_edit_layers(context, root)
        if root.get("cutter_terrain_return"):
            action.operator("anders.return_terrain", text="Send Terrain to Cutter", icon="EXPORT")
        else:
            action.operator("anders.export_terrain", text="Export Terrain to Cutter", icon="EXPORT")
        if context.mode == "EDIT_MESH":
            layout.label(text="Finish editing before sending", icon="INFO")
        elif root.get("cutter_terrain_return"):
            layout.label(text="Then import the edit in Cutter")


class TerrainSubpanel:
    bl_parent_id = "ANDERS_PT_terrain"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Anders"

    @classmethod
    def poll(cls, context):
        return find_panel_root(context) is not None


class ANDERS_PT_terrain_grid(TerrainSubpanel, bpy.types.Panel):
    bl_idname = "ANDERS_PT_terrain_grid"
    bl_label = "Grid & Limits"
    bl_order = 0

    def draw(self, context):
        from . import terrain_fbx
        terrain_fbx.draw_world_size(self.layout, context)


class ANDERS_PT_terrain_paint(TerrainSubpanel, bpy.types.Panel):
    bl_idname = "ANDERS_PT_terrain_paint"
    bl_label = "Terrain Layers"
    bl_order = 1

    def draw(self, context):
        root = find_panel_root(context)
        material = find_layer_material(root)
        layout = self.layout
        if not material:
            layout.label(text="No native material", icon="INFO")
            return
        count = material.get("cutter_layer_count", 0)
        enabled = can_edit_layers(context, root)
        layout.label(text=f"{count} / {MAX_LAYERS} layers")
        index = active_layer_index(root, material)
        if count:
            col = layout.column(align=True)
            col.enabled = enabled
            col.menu("ANDERS_MT_terrain_layers", text=f"{index + 1:02d}  {format_layer_name(material, index)}", icon="TEXTURE")
            row = col.row(align=True)
            mask = material.node_tree.nodes.get(f"Cutter Mask {index}")
            diffuse = material.node_tree.nodes.get(f"Cutter Diffuse {index}")
            for node, target, label, icon in ((mask, "MASK", "Paint Mask", "BRUSH_DATA"),
                                             (diffuse, "DIFFUSE", "Paint Color", "COLOR")):
                lane = row.row(align=True)
                lane.enabled = bool(node and node.image and not root.get("cutter_hide_heightfield"))
                canvas = context.scene.tool_settings.image_paint.canvas
                op = lane.operator("anders.paint_terrain_layer", text=label, icon=icon,
                                   depress=enabled and context.mode == "PAINT_TEXTURE" and bool(node and node.image == canvas))
                op.target, op.index = target, index
            node = material.node_tree.nodes.get(f"Cutter Tiling {index}")
            if node:
                row = layout.row(align=True)
                row.prop(node.inputs[1], "default_value", index=0, text="U")
                row.prop(node.inputs[1], "default_value", index=1, text="V")
            if context.mode == "PAINT_TEXTURE":
                canvas = context.scene.tool_settings.image_paint.canvas
                if mask and mask.image == canvas:
                    layout.label(text="Mask: white adds weight", icon="INFO")
                    layout.label(text="Black removes weight")
                elif diffuse and diffuse.image == canvas:
                    layout.label(text="Color: edits all repeated tiles", icon="INFO")
                else:
                    layout.label(text="Choose a layer image to paint", icon="INFO")
            if diffuse is not None and not diffuse.image:
                layout.label(text="Source texture not exported", icon="INFO")
        else:
            layout.label(text="No layers selected", icon="INFO")
        layout.operator("anders.terrain_preview_material", icon="MATERIAL",
                        depress=context.space_data.shading.type == "MATERIAL")
        row = layout.row()
        row.enabled = (enabled and count < MAX_LAYERS and not root.get("cutter_hide_heightfield")
                       and (not count or bool(material.node_tree.nodes.get("Cutter Mask 0"))))
        row.operator("anders.add_terrain_layer", text="Add Texture Layer", icon="ADD")
        if count and not material.node_tree.nodes.get("Cutter Mask 0"):
            layout.label(text="Baked material: layers locked", icon="INFO")


class ANDERS_PT_terrain_collision(TerrainSubpanel, bpy.types.Panel):
    bl_idname = "ANDERS_PT_terrain_collision"
    bl_label = "Collision & Surfaces"
    bl_order = 2
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        root = find_panel_root(context)
        layout = self.layout
        if root:
            col = layout.column(align=True)
            for obj in context.scene.objects:
                if obj.get("cutter_terrain_session") != root["cutter_terrain_session"] or "cutter_collision_lane" not in obj:
                    continue
                col.prop(obj, "hide_viewport", text=obj.name, invert_checkbox=True)
            layout.prop(root, "cutter_hide_heightfield", text="Hide native surface")


class ANDERS_PT_terrain_bake(TerrainSubpanel, bpy.types.Panel):
    bl_idname = "ANDERS_PT_terrain_bake"
    bl_label = "Source Meshes"
    bl_order = 3
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        from . import terrain_fbx
        objects = terrain_fbx.selected_source_meshes(context)
        layout = self.layout
        col = layout.column(align=True)
        col.enabled = context.mode == "OBJECT" and bool(objects)
        col.operator("anders.terrain_fbx_role", text="Assign Mesh Role", icon="OUTLINER_OB_MESH")
        col.operator("anders.bake_terrain", text="Bake Selected Meshes", icon="MOD_SHRINKWRAP")
        if not objects:
            layout.label(text="Select source meshes first", icon="INFO")
        else:
            terrain_fbx.draw_selected_meshes(layout, context)
        row = layout.row()
        row.enabled = context.mode == "OBJECT"
        row.operator("hwek.import_fbx", text="Import FBX for Halo Wars", icon="IMPORT")


class ANDERS_PT_terrain_files(TerrainSubpanel, bpy.types.Panel):
    bl_idname = "ANDERS_PT_terrain_files"
    bl_label = "File Exchange"
    bl_order = 4
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return True

    def draw(self, context):
        root = find_panel_root(context)
        layout = self.layout
        col = layout.column(align=True)
        col.enabled = context.mode == "OBJECT"
        col.operator("anders.import_terrain", text="Import .hwterrain", icon="IMPORT")
        col.operator("anders.import_terrain_fbx", text="Import Terrain FBX", icon="IMPORT")
        col = layout.column(align=True)
        col.enabled = bool(root and can_edit_layers(context, root))
        if root and root.get("cutter_terrain_return"):
            col.operator("anders.export_terrain", text="Export .hwterrain", icon="EXPORT")
        col.operator("anders.export_terrain_fbx", text="Export Terrain FBX", icon="EXPORT")


def menu_import(self, context):
    self.layout.operator(ANDERS_OT_import_terrain.bl_idname, text="Cutter Terrain (.hwterrain)")


def menu_export(self, context):
    self.layout.operator(ANDERS_OT_export_terrain.bl_idname, text="Cutter Terrain (.hwterrain)")


CLASSES = (ANDERS_OT_import_terrain, ANDERS_OT_export_terrain, ANDERS_OT_bake_terrain,
           ANDERS_OT_paint_terrain_layer, ANDERS_MT_terrain_layers, ANDERS_OT_terrain_preview_material, ANDERS_PT_terrain,
           ANDERS_PT_terrain_grid, ANDERS_PT_terrain_paint, ANDERS_PT_terrain_collision,
           ANDERS_PT_terrain_bake, ANDERS_PT_terrain_files)


class TerrainUIRegistration:
    """Track installed classes and menu hooks for a safe retry or reload."""

    def __init__(self):
        self.classes = []
        self.hooks = []
        self.hide_property = False

    def register(self):
        if self.classes:
            return
        try:
            bpy.types.Object.cutter_hide_heightfield = BoolProperty(
                get=terrain.get_hide_heightfield, set=terrain.set_hide_heightfield)
            self.hide_property = True
            for cls in CLASSES:
                bpy.utils.register_class(cls)
                self.classes.append(cls)
            for menu, draw in ((bpy.types.TOPBAR_MT_file_import, menu_import),
                               (bpy.types.TOPBAR_MT_file_export, menu_export)):
                menu.append(draw)
                self.hooks.append((menu, draw))
        except Exception:
            self.unregister()
            raise

    def unregister(self):
        errors = []
        while self.hooks:
            menu, draw = self.hooks.pop()
            try:
                menu.remove(draw)
            except Exception as error:
                errors.append(error)
        while self.classes:
            cls = self.classes.pop()
            try:
                bpy.utils.unregister_class(cls)
            except Exception as error:
                errors.append(error)
        if self.hide_property:
            try:
                del bpy.types.Object.cutter_hide_heightfield
            except Exception as error:
                errors.append(error)
            self.hide_property = False
        if errors:
            raise terrain.TerrainError("Could not fully unregister Cutter terrain controls") from errors[0]


_registration = TerrainUIRegistration()


def register():
    _registration.register()


def unregister():
    _registration.unregister()


# Preserve the original Python entry points for existing Blender scripts.
layer_material = find_layer_material
layer_label = format_layer_name
selected_layer = active_layer_index
editable_modes = can_edit_layers
panel_root = find_panel_root
