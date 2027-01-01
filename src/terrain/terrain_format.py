"""Halo Wars 1 terrain exchange. All arrays use native X-major ordering."""
from dataclasses import dataclass
from numbers import Integral
import os
import struct
import tempfile
import zlib

import numpy as np

MAGIC = b"HWTRN001"
MESH_MAGIC = b"HWTRN002"
MAX_FILE_SIZE = 1024 * 1024 * 1024
MAX_TEXTURE_SIZE = 256 * 1024 * 1024
CHUNK_WIDTH = 64
MIN_CHUNKS = 2
MAX_CHUNKS = 62
GAMEPLAY_SCALE = 4
MAX_LAYERS = 16


@dataclass(frozen=True)
class TerrainGrid:
    """Grid geometry shared by format validation and terrain authoring."""
    width: int
    tile_scale: float
    data_width: int
    data_scale: float

    @classmethod
    def from_exchange(cls, exchange):
        return cls(exchange["width"], exchange["tile_scale"],
                   exchange["data_width"], exchange["data_scale"])

    @classmethod
    def from_chunks(cls, chunks):
        if not isinstance(chunks, Integral) or not MIN_CHUNKS <= chunks <= MAX_CHUNKS:
            raise ValueError(f"Choose {MIN_CHUNKS} to {MAX_CHUNKS} chunks per side")
        width = chunks * CHUNK_WIDTH
        return cls(width, 1, width // GAMEPLAY_SCALE, GAMEPLAY_SCALE)

    @property
    def chunks(self):
        return self.width // CHUNK_WIDTH

    @property
    def shapes(self):
        return ((self.width, self.width, 3), (self.width, self.width, MAX_LAYERS),
                (self.data_width, self.data_width, 4))

    def validate(self):
        if (not isinstance(self.width, Integral) or not isinstance(self.data_width, Integral)
                or self.width % CHUNK_WIDTH or not MIN_CHUNKS <= self.chunks <= MAX_CHUNKS
                or not 0 < self.data_width <= self.width):
            raise ValueError("Invalid Halo Wars 1 terrain dimensions")
        if any(not np.isfinite(value) or value <= 0 for value in (self.tile_scale, self.data_scale)):
            raise ValueError("Invalid terrain scale")

    def resize_blocker(self, exchange):
        if exchange["baked_materials"] or exchange.get("hide_heightfield"):
            return "Resize before baking or hiding the ground"
        if exchange["sources"][5][0]:
            return "Keep this size to preserve separate foliage"
        if (self.tile_scale, self.data_scale, self.data_width * GAMEPLAY_SCALE) != (1, GAMEPLAY_SCALE, self.width):
            return "Nonstandard grid spacing: keep this size"
        # Cutter reconstructs a regular X/Z grid. Avoid a giant temporary
        # array when checking the same tolerance at maximum map size.
        axis = np.arange(self.width, dtype=np.float32)
        for start in range(0, len(axis), CHUNK_WIDTH):
            stop = start + CHUNK_WIDTH
            rows = exchange["positions"][start:stop]
            if (np.any(np.abs(rows[:, :, 0] - axis[start:stop, None]) >= 0.001)
                    or np.any(np.abs(rows[:, :, 2] - axis) >= 0.001)):
                return "This terrain has displaced X/Z samples. Keep its size; heights remain editable."
        return ""

    @staticmethod
    def _fit(values, size):
        if size <= len(values):
            return values[:size, :size].copy()
        pad = size - len(values)
        return np.pad(values, ((0, pad), (0, pad), (0, 0)), mode="edge")

    def resize(self, exchange, chunks):
        """Keep the original corner anchored and never resample retained data."""
        target = self.from_chunks(chunks)
        blocker = self.resize_blocker(exchange)
        if blocker:
            raise ValueError(blocker)
        if target.width == self.width:
            raise ValueError("This terrain already has that size")
        positions = self._fit(exchange["positions"], target.width)
        if target.width > self.width:
            offset = np.arange(1, target.width - self.width + 1, dtype=np.float32)
            positions[self.width:, :, 0] += offset[:, None]
            positions[:, self.width:, 2] += offset[None, :]
        resized = dict(exchange, width=target.width, data_width=target.data_width,
                       positions=positions, weights=self._fit(exchange["weights"], target.width),
                       gameplay=self._fit(exchange["gameplay"], target.data_width),
                       atlas_pages=[(x, z) for z in range(target.chunks) for x in range(target.chunks)],
                       assets=[asset for asset in exchange["assets"] if asset["usage"] != 6])
        validate(resized)
        return resized


def resize_blocker(exchange):
    """Report restrictions visible in the exchange. Cutter also checks native-only layers."""
    return TerrainGrid.from_exchange(exchange).resize_blocker(exchange)


def resize_limits(path, exchange):
    """Cutter can see native-only chunks and placements absent from the mesh."""
    reason = resize_blocker(exchange)
    try:
        with open(os.fspath(path) + ".resize.txt", encoding="utf-8-sig") as file:
            value = file.read(4097)
        lines = value.splitlines()
        if len(value) > 4096 or len(lines) > 2:
            raise ValueError
        minimum = int(lines[1]) if len(lines) > 1 and lines[1].strip() else MIN_CHUNKS
        if not MIN_CHUNKS <= minimum <= MAX_CHUNKS:
            raise ValueError
        return (lines[0].strip() if lines else "") or reason, minimum
    except FileNotFoundError:
        return reason, MIN_CHUNKS
    except (OSError, ValueError):
        return "Cannot read resize limits. Reopen this terrain from Cutter.", MIN_CHUNKS


def _mesh_mode(exchange):
    return (exchange.get("mesh_mode") or exchange.get("hide_heightfield") or exchange.get("meshes")
            or any(asset["usage"] >= 13 for asset in exchange["assets"]))


def _validate_layers(exchange):
    layers = exchange["layers"]
    if len(layers) > MAX_LAYERS or np.any(exchange["weights"][:, :, len(layers):]):
        raise ValueError("Terrain paint references an absent layer")
    for layer in layers:
        name = layer["name"]
        if not name or len(name.encode("utf-8")) >= 256 or ".." in name or ":" in name or "\x00" in name:
            raise ValueError("Invalid terrain layer reference")
        if any(abs(layer[key]) > 65536 for key in ("u_scale", "v_scale")):
            raise ValueError("Invalid terrain layer tiling")


def _validate_assets(exchange):
    slots, paths, models = set(), set(), set()
    if len(exchange["assets"]) > (4096 if _mesh_mode(exchange) else 103):
        raise ValueError("Too many terrain assets")
    for asset in exchange["assets"]:
        path, layer, usage = asset["path"], asset["layer"], asset["usage"]
        mesh = usage == 13
        if (not path.startswith("art/terrain/") or "\\" in path or ":" in path or "\x00" in path
                or any(p in (".", "..", "") for p in path.split("/"))
                or not path.endswith(".ugx" if mesh else (".dds", ".ddx"))
                or (usage >= 13 and path in paths)):
            raise ValueError("Invalid or duplicate terrain asset path")
        slot = (layer, usage)
        if (usage < 13 and slot in slots) or not 0 <= usage <= 14 or not 0 <= layer < len(exchange["layers"]):
            raise ValueError("Invalid or duplicate terrain asset")
        if not asset["bytes"] or len(asset["bytes"]) > MAX_TEXTURE_SIZE:
            raise ValueError("Invalid terrain texture size")
        slots.add(slot)
        paths.add(path)
        if mesh:
            models.add(path)
    meshes = exchange.get("meshes", [])
    if len(meshes) > 1024:
        raise ValueError("Too many preserved terrain meshes")
    for mesh in meshes:
        matrix = np.asarray(mesh["transform"])
        if mesh["path"] not in models or not mesh["name"] or len(mesh["name"].encode("utf-8")) > 4096:
            raise ValueError("Preserved terrain mesh has no model asset")
        if (matrix.shape != (16,) or not np.isfinite(matrix).all() or np.abs(matrix).max() > 60000
                or not np.array_equal(matrix[[3, 7, 11, 15]], (0, 0, 0, 1))):
            raise ValueError("Invalid terrain mesh transform")


def validate(exchange):
    grid = TerrainGrid.from_exchange(exchange)
    grid.validate()
    positions, weights, gameplay = (exchange[key] for key in ("positions", "weights", "gameplay"))
    if positions.shape != grid.shapes[0] or not np.isfinite(positions).all() or np.abs(positions).max() > 60000:
        raise ValueError("Invalid terrain positions")
    if weights.shape != grid.shapes[1] or gameplay.shape != grid.shapes[2]:
        raise ValueError("Incomplete terrain grids")
    for values in (weights, gameplay):
        if values.dtype != np.uint8 and (not np.issubdtype(values.dtype, np.integer)
                                         or values.min() < 0 or values.max() > 255):
            raise ValueError("Terrain masks and gameplay values must be bytes")
    if np.any(gameplay[:, :, 3] > 1):
        raise ValueError("Invalid movement collision mask")
    if len(exchange["sources"]) != 6:
        raise ValueError("Terrain exchange requires six source signatures")
    if exchange["baked_materials"] not in (0, 1):
        raise ValueError("Invalid terrain material mode")
    pages = exchange["atlas_pages"]
    if (len(pages) > grid.chunks ** 2 or len(set(pages)) != len(pages)
            or any(not (0 <= x < grid.chunks and 0 <= z < grid.chunks) for x, z in pages)):
        raise ValueError("Invalid terrain atlas pages")
    _validate_layers(exchange)
    _validate_assets(exchange)


class ExchangeReader:
    """Bounds-checked little-endian decoder for HWTRN001 and HWTRN002."""
    def __init__(self, raw):
        if len(raw) > MAX_FILE_SIZE:
            raise ValueError("Terrain exchange exceeds 1 GiB")
        self.raw = memoryview(raw)
        self.end = len(raw) - 4
        self.cursor = 8
        self.mesh_mode = raw[:8] == MESH_MAGIC
        if (len(raw) < 100 or raw[:8] not in (MAGIC, MESH_MAGIC)
                or zlib.adler32(self.raw[:self.end]) & 0xffffffff != struct.unpack_from("<I", raw, self.end)[0]):
            raise ValueError("Invalid terrain exchange signature or checksum")

    @classmethod
    def open(cls, path):
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            if size > MAX_FILE_SIZE:
                raise ValueError("Terrain exchange exceeds 1 GiB")
            raw = handle.read(size + 1)
            if len(raw) != size:
                raise ValueError("Terrain exchange changed while reading")
            return cls(raw)

    def take(self, size):
        stop = self.cursor + size
        if size < 0 or stop > self.end:
            raise ValueError("Truncated terrain exchange")
        result = self.raw[self.cursor:stop]
        self.cursor = stop
        return result

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def count(self, limit, error):
        count, = self.unpack("<I")
        if count > limit:
            raise ValueError(error)
        return count

    def text(self):
        size = self.count(4096, "Terrain exchange string exceeds its limit")
        return bytes(self.take(size)).decode("utf-8")

    def array(self, dtype, shape):
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(self.take(size), dtype=dtype).reshape(shape).copy()

    def layer(self):
        name = self.text()
        u, v, blend = self.unpack("<iii")
        return dict(name=name, u_scale=u, v_scale=v, blend_op=blend)

    def asset(self):
        path = self.text()
        layer, usage, checksum, size = self.unpack("<IIII")
        if size > MAX_TEXTURE_SIZE:
            raise ValueError("Texture asset exceeds its limit")
        return dict(path=path, layer=layer, usage=usage, checksum=checksum, bytes=bytes(self.take(size)))

    def decode(self):
        identity = self.text()
        width, tile_scale, data_width, data_scale, baked = self.unpack("<IfIfI")
        grid = TerrainGrid(width, tile_scale, data_width, data_scale)
        grid.validate()
        if baked > 1:
            raise ValueError("Invalid terrain material mode")
        sources = [self.unpack("<II") for _ in range(6)]
        pages = [self.unpack("<II") for _ in range(self.count(grid.chunks ** 2, "Too many terrain atlas pages"))]
        layers = [self.layer() for _ in range(self.count(MAX_LAYERS, "Halo Wars 1 terrain supports at most 16 layers"))]
        positions, weights, gameplay = [self.array(dtype, shape) for dtype, shape in zip(("<f4", "u1", "u1"), grid.shapes)]
        assets = [self.asset() for _ in range(self.count(4096 if self.mesh_mode else 103, "Too many terrain assets"))]
        meshes, hidden = [], False
        if self.mesh_mode:
            hidden = self.count(1, "Invalid terrain surface visibility") != 0
            count = self.count(1024, "Too many preserved terrain meshes")
            meshes = [dict(path=self.text(), name=self.text(), transform=list(self.unpack("<16f"))) for _ in range(count)]
        if self.cursor != self.end:
            raise ValueError("Unexpected trailing terrain data")
        if not self.mesh_mode and any(asset["usage"] >= 13 for asset in assets):
            raise ValueError("Mesh assets require terrain exchange version 2")
        exchange = dict(identity=identity, width=width, tile_scale=tile_scale, data_width=data_width, data_scale=data_scale,
                        baked_materials=bool(baked), sources=sources, atlas_pages=pages, layers=layers, positions=positions,
                        weights=weights, gameplay=gameplay, assets=assets, meshes=meshes, mesh_mode=self.mesh_mode,
                        hide_heightfield=hidden)
        validate(exchange)
        return exchange


class ExchangeWriter:
    """Incremental encoder. No second full-size copy of a terrain is needed."""
    def __init__(self, handle):
        self.handle = handle
        self.size = 0
        self.checksum = 1

    def write(self, payload):
        if self.size + len(payload) + 4 > MAX_FILE_SIZE:
            raise ValueError("Terrain exchange exceeds 1 GiB")
        self.handle.write(payload)
        self.size += len(payload)
        self.checksum = zlib.adler32(payload, self.checksum) & 0xffffffff

    def pack(self, fmt, *values):
        self.write(struct.pack(fmt, *values))

    def text(self, value):
        encoded = value.encode("utf-8")
        if len(encoded) > 4096:
            raise ValueError("Terrain exchange string exceeds its limit")
        self.pack("<I", len(encoded))
        self.write(encoded)

    def array(self, values, dtype):
        self.write(memoryview(np.ascontiguousarray(values, dtype=dtype)).cast("B"))

    def encode(self, exchange):
        mesh_mode = _mesh_mode(exchange)
        self.write(MESH_MAGIC if mesh_mode else MAGIC)
        self.text(exchange["identity"])
        self.pack("<IfIfI", exchange["width"], exchange["tile_scale"], exchange["data_width"],
                  exchange["data_scale"], exchange["baked_materials"])
        for size, checksum in exchange["sources"]:
            self.pack("<II", size, checksum)
        self.pack("<I", len(exchange["atlas_pages"]))
        for page in exchange["atlas_pages"]:
            self.pack("<II", *page)
        self.pack("<I", len(exchange["layers"]))
        for layer in exchange["layers"]:
            self.text(layer["name"])
            self.pack("<iii", layer["u_scale"], layer["v_scale"], layer["blend_op"])
        for key, dtype in (("positions", "<f4"), ("weights", "u1"), ("gameplay", "u1")):
            self.array(exchange[key], dtype)
        self.pack("<I", len(exchange["assets"]))
        for asset in exchange["assets"]:
            self.text(asset["path"])
            self.pack("<IIII", asset["layer"], asset["usage"], asset["checksum"], len(asset["bytes"]))
            self.write(asset["bytes"])
        if mesh_mode:
            self.pack("<I", bool(exchange.get("hide_heightfield")))
            self.pack("<I", len(exchange.get("meshes", [])))
            for mesh in exchange.get("meshes", []):
                self.text(mesh["path"])
                self.text(mesh["name"])
                self.pack("<16f", *mesh["transform"])
        self.handle.write(struct.pack("<I", self.checksum))


def read(path):
    return ExchangeReader.open(path).decode()


def write(path, exchange):
    validate(exchange)
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=".terrain-", suffix=".tmp",
                                         dir=directory, delete=False) as handle:
            temporary = handle.name
            ExchangeWriter(handle).encode(exchange)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None and os.path.isfile(temporary):
            os.unlink(temporary)
