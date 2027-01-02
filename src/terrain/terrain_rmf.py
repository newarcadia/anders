"""Connect texture mappings omitted by the RMF Blender material builder."""
import importlib
import json


def repair_material(builder, source, material):
    material["cutter_rmf_alpha_mode"] = source.alpha_mode or "opaque"
    details = [mapping for mapping in source.texture_mappings if mapping.texture_usage == "diffuse_detail"]
    if not details:
        return
    properties = source.custom_properties
    helper_type = importlib.import_module(builder.__class__.__module__).TextureHelper
    tree = material.node_tree
    shader = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")

    def texture(mapping):
        texture = builder._scene.texture_pool[mapping.texture_index]
        helper = helper_type(texture, {mapping.texture_usage: mapping}, material, builder._get_image(mapping.texture_index))
        return helper.get_output("Color"), helper.get_output("Alpha")

    def blend(operation, left, right, factor=1):
        node = tree.nodes.new("ShaderNodeMixRGB")
        node.blend_type = operation
        if isinstance(factor, (int, float)):
            node.inputs[0].default_value = factor
        else:
            tree.links.new(factor, node.inputs[0])
        tree.links.new(left, node.inputs[1])
        tree.links.new(right, node.inputs[2])
        return node.outputs[0]

    def scale(color, value):
        node = tree.nodes.new("ShaderNodeMixRGB")
        node.blend_type = "MULTIPLY"
        node.inputs[0].default_value = 1
        node.inputs[2].default_value = (value, value, value, 1)
        tree.links.new(color, node.inputs[1])
        return node.outputs[0]

    def detail_function(base, detail, function):
        if function == 0:
            result = scale(blend("MULTIPLY", base, detail), 2)
        elif function == 1:
            result = blend("MULTIPLY", base, detail)
        elif function == 2:
            bias = tree.nodes.new("ShaderNodeMixRGB")
            bias.blend_type = "SUBTRACT"
            bias.inputs[0].default_value = 1
            bias.inputs[2].default_value = (1, 1, 1, 1)
            tree.links.new(scale(detail, 2), bias.inputs[1])
            result = blend("ADD", base, bias.outputs[0])
        else:
            raise ValueError(f"Unsupported Halo detail function {function} in {source.name}")
        result.node.use_clamp = True
        return result

    if "halo_shader_options" in properties:
        options = json.loads(properties["halo_shader_options"])
        mode = options.get("albedo")
        if mode not in ("default", "two_detail"):
            raise ValueError(f"Halo albedo mode {mode or options.get('blending', 'unknown')} in {source.name} needs a source shader before material baking")
        diffuse = [mapping for mapping in source.texture_mappings if mapping.texture_usage == "diffuse"]
        if len(diffuse) != 1 or len(details) > (2 if mode == "two_detail" else 1):
            raise ValueError(f"Halo albedo texture mappings do not match {mode} in {source.name}")
        color = texture(diffuse[0])[0]
        for mapping in details:
            color = detail_function(color, texture(mapping)[0], 0)
        for tint in source.tints:
            if tint.tint_usage == "albedo":
                node = tree.nodes.new("ShaderNodeRGB")
                node.outputs[0].default_value = tuple(channel / 255 for channel in tint.tint_color)
                color = blend("MULTIPLY", color, node.outputs[0])
        tree.links.new(color, shader.inputs["Base Color"])
        return
    if properties.get("halo_shader_class") != "senv" or "halo_detail_roles" not in properties:
        raise ValueError(f"Material {source.name} contains diffuse detail maps without their Halo blend rules. Extract shader metadata with the terrain extractor, or import geometry without materials")

    diffuse = next((mapping for mapping in source.texture_mappings if mapping.texture_usage == "diffuse"), None)
    if not diffuse:
        raise ValueError(f"Halo detail material {source.name} has no base texture")
    color, alpha = texture(diffuse)
    roles = properties["halo_detail_roles"]
    if len(roles) != len(details):
        raise ValueError(f"Halo detail roles do not match the texture mappings in {source.name}")
    textures = {role: texture(mapping)[0] for role, mapping in zip(roles, details)}
    detail = textures.get("primary")
    secondary = textures.get("secondary")
    if detail and secondary:
        if properties.get("halo_shader_type", 0) in (1, 2):
            detail = blend("MIX", detail, secondary, alpha)
        else:
            raise ValueError(f"Normal Halo shader {source.name} has two detail maps without a blending mask")
    elif secondary:
        detail = secondary
    if detail:
        color = detail_function(color, detail, properties["halo_detail_function"])
    if "micro" in textures:
        color = detail_function(color, textures["micro"], properties["halo_micro_detail_function"])
    tree.links.new(color, shader.inputs["Base Color"])
