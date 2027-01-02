"""Lossless DDS companions for native terrain texture containers."""
from dataclasses import dataclass
import struct

from . import anders


@dataclass(frozen=True)
class DdsLayout:
    """Surface layout shared by DDS exchange and texture authoring."""
    width: int
    height: int
    mips: int
    pixel_format: bytes
    depth_bytes: bytes
    caps2_bytes: bytes
    extension: bytes

    @classmethod
    def read(cls, payload: bytes) -> "DdsLayout":
        if len(payload) < 128 or payload[:4] != b"DDS ":
            raise ValueError("Terrain texture must be a DDS container")
        height, width = struct.unpack_from("<II", payload, 12)
        if not width or not height:
            raise ValueError("Terrain DDS has an empty dimension")
        mips = max(1, struct.unpack_from("<I", payload, 28)[0])
        extension = b""
        if payload[84:88] == b"DX10":
            if len(payload) < 148:
                raise ValueError("Terrain DDS has a truncated DX10 header")
            extension = payload[128:148]
        return cls(width, height, mips, payload[76:108], payload[24:28], payload[112:116], extension)

    @property
    def format_code(self) -> bytes:
        return self.pixel_format[8:12]

    @property
    def surface_offset(self) -> int:
        return 128 + len(self.extension)

    def validate_2d(self):
        if self.extension:
            _, dimension, misc, array_size, _ = struct.unpack("<5I", self.extension)
            if dimension != 3 or misc & 4 or array_size != 1:
                raise ValueError("Choose a single 2D terrain texture, not an array or cube")
        depth, = struct.unpack("<I", self.depth_bytes)
        caps2, = struct.unpack("<I", self.caps2_bytes)
        if depth > 1 or caps2:
            raise ValueError("Choose a single 2D terrain texture, not a cube or volume")

    def validate_blocks(self, payload_size: int, block_bytes: int):
        if self.mips > max(self.width, self.height).bit_length():
            raise ValueError("Invalid terrain mip count")
        expected = self.surface_offset + sum(compressed_mip_sizes(self.width, self.height, self.mips, block_bytes))
        if expected != payload_size:
            raise ValueError("The terrain DDS mip payload is incomplete")


def dds_layout(payload):
    """Existing tuple API for callers comparing native/edited layouts."""
    layout = DdsLayout.read(payload)
    return (layout.width, layout.height, layout.mips, layout.pixel_format,
            layout.depth_bytes, layout.caps2_bytes, layout.extension)


def compressed_mip_sizes(width: int, height: int, mips: int, block_bytes: int):
    for _ in range(mips):
        yield ((width + 3) // 4) * ((height + 3) // 4) * block_bytes
        width, height = max(1, width // 2), max(1, height // 2)


def compressed_dds_header(width: int, height: int, mips: int, texture_format: int, top_size: int) -> bytes:
    dds = bytearray(128)
    dds[:4] = b"DDS "
    flags = 0x81007 | (0x20000 if mips > 1 else 0)
    fields = ((4, 124), (8, flags), (12, height), (16, width), (20, top_size), (28, mips),
              (76, 32), (80, 4), (84, texture_format), (108, 0x401008 if mips > 1 else 0x1000))
    for offset, value in fields:
        struct.pack_into("<I", dds, offset, value)
    return bytes(dds)


class UnsupportedDdxFormat(ValueError):
    """A valid native texture may require decoding rather than lossless exchange."""


class _NativeDdxSurface:
    """An ECF DDX with either a complete DDS or separated native mips."""
    def __init__(self, original: bytes):
        self.original = original
        ecf = anders.EcfFile.parse(original)
        self.header = ecf.chunks.get(anders.DDX_HEADER_CHUNK)
        self.top = ecf.chunks.get(anders.DDX_MIP0_CHUNK)
        self.chain = ecf.chunks.get(anders.DDX_MIPCHAIN_CHUNK)
        if not self.header or not self.top:
            raise ValueError("Terrain DDX needs a header and a separate top mip for DDS exchange")

    @property
    def embedded_dds(self) -> bool:
        return self.top.data[:4] == b"DDS "

    def as_dds(self) -> bytes:
        top_data, mip_data = self.top.data, self.chain.data if self.chain else b""
        if self.embedded_dds:
            if mip_data:
                raise UnsupportedDdxFormat("DDX contains DDS data plus a separate mip chain; its DDS layout is unsupported")
            DdsLayout.read(top_data)
            return top_data
        header = self.header.data
        if len(header) < 24:
            raise ValueError("Terrain DDX header is incomplete")
        width, height = 1 << header[16], 1 << header[17]
        mips = 1 + header[18]
        if mips > max(width, height).bit_length():
            raise ValueError("Invalid terrain DDX mip count")
        texture_format = anders.normalize_texture_format(struct.unpack_from(">I", header, 20)[0])
        block_bytes = {anders.fourcc("DXT1"): 8, anders.fourcc("DXT3"): 16, anders.fourcc("DXT5"): 16,
                       anders.fourcc("ATI2"): 16, anders.fourcc("BC5U"): 16, anders.fourcc("BC5S"): 16}.get(texture_format)
        if block_bytes is None:
            raise UnsupportedDdxFormat(f"Terrain DDX format {texture_format:#x} cannot be carried as DDS without conversion")
        top_size, *other_sizes = compressed_mip_sizes(width, height, mips, block_bytes)
        if len(top_data) != top_size:
            raise ValueError("Terrain DDX top mip is not a supported two-dimensional texture")
        if sum(other_sizes) != len(mip_data):
            raise ValueError("Terrain DDX mip chain does not match its native dimensions")
        return compressed_dds_header(width, height, mips, texture_format, top_size) + top_data + mip_data

    def replace_surface(self, canonical: bytes, offset: int) -> bytes:
        if self.embedded_dds:
            return bytes(anders.replace_ecf_chunk(bytearray(self.original), anders.DDX_MIP0_CHUNK, canonical))
        end = offset + len(self.top.data)
        encoded = anders.replace_ecf_chunk(bytearray(self.original), anders.DDX_MIP0_CHUNK, canonical[offset:end])
        if self.chain is not None:
            encoded = anders.replace_ecf_chunk(encoded, anders.DDX_MIPCHAIN_CHUNK, canonical[end:])
        return bytes(encoded)


def native_to_dds(original):
    if original[:4] == b"DDS ":
        DdsLayout.read(original)
        return original
    return _NativeDdxSurface(original).as_dds()


def dds_to_native(original, edited):
    is_dds = original[:4] == b"DDS "
    surface = None if is_dds else _NativeDdxSurface(original)
    expected = original if is_dds else surface.as_dds()
    layout = DdsLayout.read(expected)
    if DdsLayout.read(edited) != layout or len(edited) != len(expected):
        raise ValueError("Edited DDS must keep the native dimensions, compression, channel format and mip count")
    if expected == edited:
        return original
    # Retain the original header and replace only the compressed surface bytes.
    offset = layout.surface_offset
    canonical = expected[:offset] + edited[offset:]
    return canonical if is_dds else surface.replace_surface(canonical, offset)
