"""Append native terrain paint layers without resampling the mesh or old masks."""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import unicodedata
import uuid

import bpy
import numpy as np
from bpy_extras.io_utils import ImportHelper
from bpy.props import IntProperty, StringProperty
from . import terrain, terrain_format, terrain_mesh, terrain_textures


TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tga", ".bmp", ".dds", ".ddx"}


def texture_dimensions(width, height):
    if any(v < 4 or v > 4096 or v & (v - 1) for v in (width, height)):
        raise terrain.TerrainError("Choose a power-of-two terrain texture from 4 to 4096 pixels per side")


@dataclass(frozen=True)
class _DiffuseSource:
    path: Path

    @classmethod
    def open(cls, source):
        path = Path(bpy.path.abspath(source))
        if not path.is_file() or path.stat().st_size > terrain_format.MAX_TEXTURE_SIZE:
            raise terrain.TerrainError("Choose an existing terrain texture smaller than 256 MiB")
        if path.suffix.lower() not in TEXTURE_SUFFIXES:
            raise terrain.TerrainError("Choose a PNG, JPEG, TGA, BMP, DDS or DDX texture")
        return cls(path)

    def compressed(self):
        if self.path.suffix.lower() in (".dds", ".ddx"):
            try:
                payload = terrain_textures.native_to_dds(self.path.read_bytes())
            except terrain_textures.UnsupportedDdxFormat:
                # The native format may be supported only by the image decoder.
                payload = None
            if payload is not None:
                layout = terrain_textures.DdsLayout.read(payload)
                texture_dimensions(layout.width, layout.height)
                layout.validate_2d()
                if layout.format_code in (b"DXT1", b"DXT3", b"DXT5"):
                    layout.validate_blocks(len(payload), 8 if layout.format_code == b"DXT1" else 16)
                    return terrain_mesh.ensure_mip_chain(payload)
        return self._encode_image()

    def _encode_image(self):
        image = terrain.anders.image_from_ddx(str(self.path), False, pack_preview=False)
        try:
            width, height = map(int, image.size)
            texture_dimensions(width, height)
            rgba = terrain.anders.flip_rgba_rows_bytes(terrain.anders.image_rgba_bytes(image), width, height)
            opaque = bool(np.all(np.frombuffer(rgba, dtype=np.uint8)[3::4] == 255))
            format_code = terrain.anders.fourcc("DXT1" if opaque else "DXT5")
            levels = max(width, height).bit_length()
            blocks = []
            mw, mh = width, height
            for level in range(levels):
                blocks.append(terrain.anders.encode_compressed_from_rgba(rgba, mw, mh, format_code))
                if level + 1 < levels:
                    mw, mh, rgba = terrain.anders.downsample_rgba2x(rgba, mw, mh)
            header = terrain_textures.compressed_dds_header(width, height, levels, format_code, len(blocks[0]))
            return header + b"".join(blocks)
        finally:
            bpy.data.images.remove(image)


def compressed_diffuse(source):
    """Retain supported DDS payloads; otherwise encode the image and its mips."""
    return _DiffuseSource.open(source).compressed()


@dataclass(frozen=True)
class _LayerRequest:
    path: str
    label: str
    u_scale: int
    v_scale: int

    def validate(self):
        if not 1 <= self.u_scale <= 65536 or not 1 <= self.v_scale <= 65536:
            raise terrain.TerrainError("Layer tiling must be a positive value from 1 to 65536")

    def append_to(self, exchange, payload):
        """Extend the native layer table and retain all non-atlas assets."""
        index = len(exchange["layers"])
        label = self.label or Path(self.path).stem
        ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii").lower()
        slug = re.sub(r"[^a-z0-9_]+", "_", ascii_label).strip("_")[:48] or "paint"
        identity = hashlib.sha256(payload).hexdigest()[:20]
        name = f"cutter/blender/{slug}_{identity}_layer{index + 1}"
        asset = dict(path=f"art/terrain/{name}_df.dds", bytes=payload, layer=index, usage=0, checksum=0)
        exchange["layers"].append(dict(name=name, u_scale=self.u_scale, v_scale=self.v_scale, blend_op=0))
        exchange["assets"] = [old for old in exchange["assets"] if old["usage"] != 6] + [asset]
        if index == 0:
            exchange["weights"][:, :, index] = 255
        terrain_format.validate(exchange)
        return index


@dataclass
class _ImageRemap:
    masks: dict = field(default_factory=dict)
    assets: dict = field(default_factory=dict)
    offsets: list = field(default_factory=list)
    removed: list = field(default_factory=list)

    @staticmethod
    def asset_key(asset):
        return asset["path"], asset["layer"], asset["usage"]

    @classmethod
    def collect(cls, root, previous, exchange):
        """Plan dense index changes without modifying the existing Blender images."""
        plan = cls()
        inverse = {cls.asset_key(asset): i for i, asset in enumerate(exchange["assets"])}
        for image in terrain.session_images(root):
            old_slot = image["cutter_terrain_index"]
            if image["cutter_terrain_role"] == "mask":
                plan.masks[old_slot] = image
            elif image["cutter_terrain_role"] == "asset":
                new_slot = inverse.get(cls.asset_key(previous["assets"][old_slot]))
                if new_slot is None:
                    plan.removed.append(image)
                else:
                    plan.assets[new_slot] = image
                    plan.offsets.append((image, old_slot, new_slot))
        return plan

    def append_layer(self, root, exchange, index):
        width, session = exchange["width"], root["cutter_terrain_session"]
        values = np.ones((width, width, 4), dtype=np.float32)
        values[:, :, :3] = 1.0 if index == 0 else 0.0
        self.masks[index] = terrain.create_float_image(f"Cutter Layer {index + 1} Mask", values, session, "mask", index)
        del values
        slot = len(exchange["assets"]) - 1
        self.assets[slot] = terrain.load_texture_image(exchange["assets"][slot], session, slot)

    def apply_indices(self, session, restore=False):
        for image, old_slot, new_slot in self.offsets:
            image["cutter_terrain_index"] = old_slot if restore else new_slot
        for image in self.removed:
            image["cutter_terrain_session"] = session if restore else ""

    def release_removed(self):
        for image in self.removed:
            image.use_fake_user = False
            if not image.users:
                bpy.data.images.remove(image)


class _LayerEditor:
    """Stage a replacement material and exchange before applying an undoable edit."""
    def __init__(self, context, root, request):
        self.context, self.root, self.request = context, root, request

    def _validate_document(self):
        context, root = self.context, self.root
        if context.mode not in ("OBJECT", "PAINT_TEXTURE"):
            raise terrain.TerrainError("Switch to Object Mode or Texture Paint to add a terrain layer")
        session = root["cutter_terrain_session"]
        grids = sum(obj.get("cutter_terrain_session") == session and bool(obj.get("cutter_terrain_source"))
                    for obj in context.scene.objects)
        if root.data.users != 1 or grids != 1:
            raise terrain.TerrainError("Keep one editable native grid per terrain session")
        if context.mode == "PAINT_TEXTURE" and context.active_object != root:
            raise terrain.TerrainError("Select the native terrain itself before adding a paint layer")
        self.request.validate()
        previous = terrain_format.read(bpy.path.abspath(root.get("cutter_baked_exchange") or root["cutter_terrain_source"]))
        if previous["baked_materials"]:
            raise terrain.TerrainError("Baked terrain has a fixed color atlas; use layered terrain to add paint layers")
        if root.get("cutter_hide_heightfield"):
            raise terrain.TerrainError("Show the native ground before adding a texture layer")
        if len(previous["layers"]) >= terrain_format.MAX_LAYERS:
            raise terrain.TerrainError("Halo Wars supports at most 16 terrain layers")
        material = root.data.materials[0] if root.data.materials else None
        if not material or material.get("cutter_layer_count") != len(previous["layers"]):
            raise terrain.TerrainError("Restore the imported Cutter Terrain material before adding a layer")
        return previous, material

    def _select_layer(self, material, remap, index):
        root = self.root
        mask_node = material.node_tree.nodes.get(f"Cutter Mask {index}")
        for node in material.node_tree.nodes:
            node.select = node == mask_node
        material.node_tree.nodes.active = mask_node
        uv = root.data.uv_layers.get("CutterMask")
        if uv:
            root.data.uv_layers.active = uv
            uv.active_render = True
        root["cutter_active_layer"] = index
        if self.context.mode == "PAINT_TEXTURE":
            paint = self.context.scene.tool_settings.image_paint
            paint.mode = "IMAGE"
            paint.canvas = remap.masks[index]

    def _commit(self, previous, material, remap, stage_path, index):
        root = self.root
        session = root["cutter_terrain_session"]
        old_props = {key: root.get(key) for key in ("cutter_baked_exchange", "cutter_active_layer")}
        old_active_material = root.active_material_index
        uv_layers = root.data.uv_layers
        old_uv = uv_layers.active
        old_render_uv = next((uv for uv in uv_layers if uv.active_render), None)
        paint = self.context.scene.tool_settings.image_paint if self.context.mode == "PAINT_TEXTURE" else None
        old_paint = (paint.mode, paint.canvas) if paint else None
        try:
            root.data.materials[0] = material
            root["cutter_baked_exchange"] = str(stage_path)
            root.active_material_index = 0
            remap.apply_indices(session)
            self._select_layer(material, remap, index)
        except Exception:
            root.data.materials[0] = previous
            root.active_material_index = old_active_material
            for key, value in old_props.items():
                if value is not None:
                    root[key] = value
                elif key in root:
                    del root[key]
            if old_uv is not None:
                uv_layers.active = old_uv
            if old_render_uv is not None:
                old_render_uv.active_render = True
            if old_paint:
                paint.mode, paint.canvas = old_paint
            remap.apply_indices(session, restore=True)
            raise

    def append(self):
        previous, material = self._validate_document()
        before_images = set(bpy.data.images)
        before_materials = set(bpy.data.materials)
        stage_path = Path(bpy.path.abspath(self.root["cutter_terrain_source"]) + "." + str(uuid.uuid4()) + ".layers.hwterrain")
        try:
            # Encode the incoming texture first, while tracking created images.
            payload = compressed_diffuse(self.request.path)
            exchange = terrain.capture_exchange(self.context, self.root, rebuild_atlas=False)
            index = self.request.append_to(exchange, payload)
            remap = _ImageRemap.collect(self.root, previous, exchange)
            remap.append_layer(self.root, exchange, index)
            replacement = terrain.build_material(self.root, exchange, remap.masks, remap.assets, assign=False)
            terrain_format.write(str(stage_path), exchange)
            self._commit(material, replacement, remap, stage_path, index)
        except Exception:
            for new_material in set(bpy.data.materials) - before_materials:
                bpy.data.materials.remove(new_material)
            for image in set(bpy.data.images) - before_images:
                bpy.data.images.remove(image)
            stage_path.unlink(missing_ok=True)
            raise
        # The source file is never overwritten. Only obsolete, unretained data
        # is released, after the document and its new layer are fully linked.
        if not material.users:
            bpy.data.materials.remove(material)
        remap.release_removed()
        return index


def add_layer(context, root, path, layer_name="", u_scale=1, v_scale=1):
    return _LayerEditor(context, root, _LayerRequest(str(path), layer_name, u_scale, v_scale)).append()


class ANDERS_OT_add_terrain_layer(bpy.types.Operator, ImportHelper):
    bl_idname = "anders.add_terrain_layer"
    bl_label = "Add Terrain Texture Layer"
    bl_description = "Import a diffuse texture and add a paintable mask without changing the existing layers"
    bl_options = {"REGISTER", "UNDO"}
    filter_glob: StringProperty(default="*.png;*.jpg;*.jpeg;*.tga;*.bmp;*.dds;*.ddx", options={"HIDDEN"})
    layer_name: StringProperty(name="Layer Name", description="Leave blank to use the texture filename")
    u_scale: IntProperty(name="Tile X", default=1, min=1, max=65536)
    v_scale: IntProperty(name="Tile Y", default=1, min=1, max=65536)

    def draw(self, context):
        self.layout.prop(self, "layer_name")
        self.layout.prop(self, "u_scale")
        self.layout.prop(self, "v_scale")
        self.layout.label(text="Power-of-two texture, 4 to 4096 px")

    def execute(self, context):
        try:
            index = add_layer(context, terrain.resolve_root(context), self.filepath, self.layer_name, self.u_scale, self.v_scale)
            self.report({"INFO"}, f"Layer {index + 1} added. Paint its mask white to reveal the new texture.")
            return {"FINISHED"}
        except Exception as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def register():
    if not ANDERS_OT_add_terrain_layer.is_registered:
        bpy.utils.register_class(ANDERS_OT_add_terrain_layer)


def unregister():
    if ANDERS_OT_add_terrain_layer.is_registered:
        bpy.utils.unregister_class(ANDERS_OT_add_terrain_layer)
