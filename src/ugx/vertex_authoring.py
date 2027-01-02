"""Encode authored vertex positions, tangent frames and skin weights."""

from __future__ import annotations
from mathutils import Vector
import struct
from typing import Optional, Tuple
from .vertices import (
    normalized_tuple,
    encode_hw2_packed_normal_value,
    encode_hw2_packed_tangent_value,
)

__all__ = ('orthonormal_tangent_tuple', 'normalized_game_vector', 'tangent_for_game_normal', 'v4_tangent_with_handedness', 'encoded_new_v4_vertex', 'encoded_new_v4_skinned_vertex', 'encoded_new_v6_vertex', 'encoded_new_v6_skinned_vertex')


class PositionBounds:
    """Keep only the extrema needed by both versions' cached bounds."""

    def __init__(self):
        self.low = self.high = None

    def include(self, position: Tuple[float, float, float]):
        if self.low is None:
            self.low = list(position)
            self.high = list(position)
            return
        for axis, value in enumerate(position):
            if value < self.low[axis]:
                self.low[axis] = value
            elif value > self.high[axis]:
                self.high[axis] = value

    def extrema(self):
        return [tuple(self.low), tuple(self.high)] if self.low is not None else []


def orthonormal_tangent_tuple(
    normal: Tuple[float, float, float],
    tangent: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    n = Vector(normalized_tuple(normal, (0.0, 1.0, 0.0)))
    t = Vector(tangent)
    t -= n * t.dot(n)
    if t.length_squared <= 0.0000001:
        axis = Vector((0.0, 1.0, 0.0)) if abs(n.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        t = axis.cross(n)
    if t.length_squared <= 0.0000001:
        return (1.0, 0.0, 0.0)
    t.normalize()
    return tuple(float(component) for component in t)


def normalized_game_vector(value: Tuple[float, float, float], fallback: Tuple[float, float, float]) -> Tuple[float, float, float]:
    vector = Vector(value)
    if vector.length_squared <= 0.0000001:
        return fallback
    vector.normalize()
    return tuple(float(component) for component in vector)


def tangent_for_game_normal(normal: Tuple[float, float, float]) -> Tuple[float, float, float]:
    n = Vector(normal)
    if n.length_squared <= 0.0000001:
        return (1.0, 0.0, 0.0)
    n.normalize()
    axis = Vector((0.0, 1.0, 0.0)) if abs(n.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    tangent = axis.cross(n)
    if tangent.length_squared <= 0.0000001:
        return (1.0, 0.0, 0.0)
    tangent.normalize()
    return tuple(float(component) for component in tangent)


def v4_tangent_with_handedness(
    normal: Tuple[float, float, float],
    tangent: Optional[Tuple[float, float, float]] = None,
    bitangent_sign: float = 1.0,
) -> Tuple[float, float, float]:
    tangent = orthonormal_tangent_tuple(normal, tangent or tangent_for_game_normal(normal))
    scale = 0.5 if float(bitangent_sign) < 0.0 else 1.0
    return tuple(component * scale for component in tangent)


def encoded_new_v4_vertex(
    position: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    uv: Tuple[float, float],
    tangent: Optional[Tuple[float, float, float]] = None,
    bitangent_sign: float = 1.0,
) -> bytes:
    normal = normalized_game_vector(normal, (0.0, 1.0, 0.0))
    tangent = v4_tangent_with_handedness(normal, tangent, bitangent_sign)
    return struct.pack("<4e6f2e", *position, 1.0, *normal, *tangent, *uv)


def encoded_new_v4_skinned_vertex(
    position: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    uv: Tuple[float, float],
    raw_indices: bytes,
    raw_weights: bytes,
    tangent: Optional[Tuple[float, float, float]] = None,
    bitangent_sign: float = 1.0,
) -> bytes:
    rigid = encoded_new_v4_vertex(position, normal, uv, tangent, bitangent_sign)
    return rigid[:32] + raw_indices[:4].ljust(4, b"\0") + raw_weights[:4].ljust(4, b"\0") + rigid[32:]


def encoded_new_v6_vertex(
    position: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    uv: Tuple[float, float],
    tangent: Optional[Tuple[float, float, float]] = None,
    bitangent_sign: float = 1.0,
) -> bytes:
    normal = normalized_game_vector(normal, (0.0, 1.0, 0.0))
    tangent = orthonormal_tangent_tuple(normal, tangent or tangent_for_game_normal(normal))
    return struct.pack("<6e2f", *position, 1.0, *uv,
                       encode_hw2_packed_tangent_value(tangent),
                       encode_hw2_packed_normal_value(normal, bitangent_sign))


def encoded_new_v6_skinned_vertex(
    position: Tuple[float, float, float],
    normal: Tuple[float, float, float],
    uv: Tuple[float, float],
    raw_indices: bytes,
    raw_weights: bytes,
    tangent: Optional[Tuple[float, float, float]] = None,
    bitangent_sign: float = 1.0,
) -> bytes:
    rigid = encoded_new_v6_vertex(position, normal, uv, tangent, bitangent_sign)
    return rigid + raw_indices[:4].ljust(4, b"\0") + raw_weights[:4].ljust(4, b"\0")
