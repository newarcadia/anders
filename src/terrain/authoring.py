"""Edit square Cutter terrain in complete rows and columns of native chunks."""
import os
import uuid

import bpy
from bpy.props import IntProperty
from . import terrain, terrain_format


def resize_exchange(exchange, chunks):
    try:
        return terrain_format.TerrainGrid.from_exchange(exchange).resize(exchange, chunks)
    except ValueError as error:
        raise terrain.TerrainError(str(error)) from error


def frame_grid_in_viewport(area, root):
    """Fit the top overview in the part of the window not covered by the sidebar."""
    if not area or area.type != "VIEW_3D" or bpy.app.background:
        return
    from mathutils import Vector
    space = area.spaces.active
    view = space.region_3d
    window = next((r for r in area.regions if r.type == "WINDOW"), None)
    if not view or not window or view.view_perspective != "ORTHO" or space.region_quadviews:
        return
    if (view.view_rotation @ Vector((0, 0, 1))).z < .9999:
        return
    left, right = window.x, window.x + window.width
    for region in area.regions:
        if region.type == "UI" and space.show_region_ui and region.width > 1:
            right = min(right, region.x)
        if region.type == "TOOLS" and space.show_region_toolbar and region.width > 1:
            left = max(left, region.x + region.width)
    span = min(right - left, window.height)
    if span < 100:
        return
    corners = [root.matrix_world @ Vector(p) for p in root.bound_box]
    center = sum(corners, Vector()) / len(corners)
    extent = max(root.dimensions.x, root.dimensions.y)
    if extent <= 0:
        return
    per_pixel = extent * 1.25 / span
    shift = window.x + window.width * .5 - (left + right) * .5
    view.view_distance = per_pixel * max(window.width, window.height) * space.lens / 72
    view.view_location = center + view.view_rotation @ Vector((per_pixel * shift, 0, 0))
    area.tag_redraw()


class TerrainResizeSession:
    """Stage a replacement before retiring the previous Blender terrain session."""
    def __init__(self, context, root, chunks):
        self.context, self.root, self.chunks = context, root, chunks
        self.minimum = root.get("cutter_minimum_chunks", terrain_format.MIN_CHUNKS)
        self.source = bpy.path.abspath(root["cutter_terrain_source"])
        self.objects = [obj for obj in context.scene.objects
                        if obj.get("cutter_terrain_session") == root["cutter_terrain_session"]]

    def _check(self):
        root, chunks = self.root, self.chunks
        if self.context.mode != "OBJECT":
            raise terrain.TerrainError("Switch to Object Mode to resize the grid")
        if not terrain_format.MIN_CHUNKS <= chunks <= terrain_format.MAX_CHUNKS:
            raise terrain.TerrainError(f"Choose {terrain_format.MIN_CHUNKS} to {terrain_format.MAX_CHUNKS} chunks per side")
        if root.get("cutter_resize_blocker"):
            raise terrain.TerrainError(root["cutter_resize_blocker"])
        if chunks < self.minimum:
            raise terrain.TerrainError(f"Keep at least {self.minimum} chunks per side to include all scenario objects")
        if root.modifiers or root.data.shape_keys or root.parent or root.children:
            raise terrain.TerrainError("Apply modifiers and remove parenting and shape keys before resizing")
        if root.get("cutter_hide_heightfield"):
            raise terrain.TerrainError("Resize the native grid before adding preserved surfaces")
        if sum("cutter_terrain_source" in obj for obj in self.objects) != 1:
            raise terrain.TerrainError("The native grid has been duplicated. Keep one grid per session")
        if any(len(obj.users_scene) > 1 for obj in self.objects):
            raise terrain.TerrainError("Do not resize a terrain shared with another scene")

    def _stage(self, old_images):
        edited = terrain.capture_exchange(self.context, self.root)
        resized = resize_exchange(edited, self.chunks)
        if resized.get("meshes"):
            from .terrain_fbx import check_bounds
            check_bounds(self.context,
                         [obj for obj in self.objects if "cutter_terrain_mesh_instance" in obj], resized)
        original_width = self.root.get("cutter_original_width", edited["width"])
        if resized["width"] == original_width:
            resized["atlas_pages"] = terrain_format.read(self.source)["atlas_pages"]
        # The source Cutter handed over stays immutable. Keep a working baseline
        # for saved .blend files, repeated resizing and undo.
        path = self.source + "." + str(uuid.uuid4()) + ".grid.hwterrain"
        terrain_format.write(path, resized)
        paint = self.context.scene.tool_settings.image_paint
        canvas, mode = paint.canvas, paint.mode
        try:
            # Keep rollback active until the replacement's metadata and paint
            # selection are fully attached, not just until geometry creation.
            with terrain.TerrainImportTransaction(self.context):
                replacement = terrain.import_exchange(self.context, path)
                self._restore_state(replacement, original_width, path, old_images)
        except Exception:
            paint.mode, paint.canvas = mode, canvas
            os.unlink(path)
            raise
        return replacement

    def _restore_state(self, replacement, original_width, path, old_images):
        root = self.root
        hidden = {obj["cutter_collision_lane"]: obj.hide_viewport for obj in self.objects
                  if "cutter_collision_lane" in obj}
        for obj in replacement.users_collection[0].objects:
            if "cutter_collision_lane" in obj:
                obj.hide_viewport = hidden.get(obj["cutter_collision_lane"], False)
        replacement["cutter_original_width"] = original_width
        replacement["cutter_minimum_chunks"] = self.minimum
        replacement["cutter_terrain_source"] = self.source
        replacement["cutter_baked_exchange"] = path
        if root.get("cutter_terrain_return"):
            replacement["cutter_terrain_return"] = root["cutter_terrain_return"]
        self._restore_paint(replacement, old_images)

    def _restore_paint(self, replacement, old_images):
        # Stay on the same paint layer after growing or removing rows, including
        # a newly added layer. Never leave Texture Paint on a discarded mask.
        root = self.root
        material = replacement.data.materials[0] if replacement.data.materials else None
        prior_material = root.data.materials[0] if root.data.materials else None
        prior_node = prior_material.node_tree.nodes.active if prior_material and prior_material.use_nodes else None
        active_layer = int(root.get("cutter_active_layer", 0))
        if not material or not 0 <= active_layer < int(material.get("cutter_layer_count", 0)):
            return
        replacement["cutter_active_layer"] = active_layer
        diffuse = prior_node is not None and prior_node.name == f"Cutter Diffuse {active_layer}"
        node = material.node_tree.nodes.get(f"Cutter Diffuse {active_layer}" if diffuse else f"Cutter Mask {active_layer}")
        if node and node.image:
            for other in material.node_tree.nodes:
                other.select = other == node
            material.node_tree.nodes.active = node
            replacement.data.uv_layers.active = replacement.data.uv_layers.get("CutterTile" if diffuse else "CutterMask")
            paint = self.context.scene.tool_settings.image_paint
            if paint.canvas in old_images:
                paint.mode = "IMAGE"
                paint.canvas = node.image

    def _retire(self, old_images):
        # Remove only this session's discarded data, never unrelated assets.
        old_collection = self.root.users_collection[0]
        old_meshes, old_materials = set(), set()
        discarded = [obj for obj in self.objects if obj == self.root or
                     "cutter_collision_lane" in obj or "cutter_terrain_mesh_instance" in obj]
        for obj in discarded:
            if obj.type == "MESH":
                old_meshes.add(obj.data)
                old_materials.update(material for material in obj.data.materials if material)
            bpy.data.objects.remove(obj, do_unlink=True)
        if not old_collection.objects and not old_collection.children and old_collection.name.startswith("Cutter Terrain"):
            bpy.data.collections.remove(old_collection)
        for mesh in old_meshes:
            if not mesh.users:
                bpy.data.meshes.remove(mesh)
        for material in old_materials:
            if not material.users:
                bpy.data.materials.remove(material)
        for image in old_images:
            image.use_fake_user = False
            if not image.users:
                bpy.data.images.remove(image)

    def execute(self):
        self._check()
        old_images = terrain.session_images(self.root)
        replacement = self._stage(old_images)
        self._retire(old_images)
        return replacement


def resize_grid(context, root, chunks):
    return TerrainResizeSession(context, root, chunks).execute()


class ANDERS_OT_resize_terrain(bpy.types.Operator):
    bl_idname = "anders.resize_terrain"
    bl_label = "Resize Cutter Terrain"
    bl_description = "Add or remove full rows and columns on +X and -Y, keeping the origin and retained samples fixed"
    bl_options = {"UNDO"}
    # Hard bounds silently clamp script calls, potentially cropping the wrong grid.
    chunks: IntProperty(name="Chunks per side", default=terrain_format.MIN_CHUNKS,
                        soft_min=terrain_format.MIN_CHUNKS, soft_max=terrain_format.MAX_CHUNKS)

    def invoke(self, context, event):
        root = terrain.resolve_root(context)
        if self.chunks * terrain_format.CHUNK_WIDTH < root["cutter_grid_width"] or self.chunks >= 24:
            return context.window_manager.invoke_props_dialog(self, width=400)
        return self.execute(context)

    def draw(self, context):
        width = self.chunks * terrain_format.CHUNK_WIDTH
        self.layout.label(text=f"New size: {width} x {width} samples")
        if width < terrain.resolve_root(context)["cutter_grid_width"]:
            self.layout.label(text="Discard the outer +X and -Y strips?", icon="ERROR")
        else:
            self.layout.label(text="Large grids can require several GiB of memory.", icon="INFO")

    def execute(self, context):
        try:
            resized = resize_grid(context, terrain.resolve_root(context), self.chunks)
            if context.area:
                frame_grid_in_viewport(context.area, resized)
            self.report({"INFO"}, f"Resized grid to {self.chunks} x {self.chunks} chunks")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


class ANDERS_OT_return_terrain(bpy.types.Operator):
    bl_idname = "anders.return_terrain"
    bl_label = "Send Terrain to Cutter"
    bl_description = "Write the edited exchange file, then use the import button in Cutter"

    def execute(self, context):
        try:
            root = terrain.resolve_root(context)
            path = root.get("cutter_terrain_return")
            if not path or not os.path.isabs(path) or not path.lower().endswith(".hwterrain"):
                raise terrain.TerrainError("Open a terrain from Cutter or use Export Terrain to Cutter")
            if os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(root["cutter_terrain_source"])):
                raise terrain.TerrainError("Choose a return file separate from the source terrain")
            terrain.export_exchange(context, root, path)
            self.report({"INFO"}, "Terrain ready. In Cutter, choose Import latest edit")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


_CLASSES = (ANDERS_OT_resize_terrain, ANDERS_OT_return_terrain)
_registered = []
_layers_registered = False


def register():
    global _layers_registered
    if _registered == list(_CLASSES) and _layers_registered:
        return
    from . import terrain_layers
    try:
        for cls in _CLASSES:
            if cls not in _registered:
                bpy.utils.register_class(cls)
                _registered.append(cls)
        if not _layers_registered:
            terrain_layers.register()
            _layers_registered = True
    except Exception:
        unregister()
        raise


def unregister():
    global _layers_registered
    from . import terrain_layers
    first_error = None
    if _layers_registered:
        try:
            terrain_layers.unregister()
            _layers_registered = False
        except Exception as error:
            first_error = error
    for cls in reversed(_registered.copy()):
        try:
            bpy.utils.unregister_class(cls)
            _registered.remove(cls)
        except Exception as error:
            first_error = first_error or error
    if first_error is not None:
        raise first_error


# Preserve the original Python entry points for existing Blender scripts.
frame_grid = frame_grid_in_viewport
resize_terrain = resize_grid
