"""A minimal PNG writer and shape rasteriser for the bench corpus images (stdlib only).

Pillow is not an IgorLM dependency, so the labelled test images are drawn here: filled
rectangles, circles and triangles on an RGB canvas, written as an 8-bit RGB PNG with no
metadata chunks (the corpus lint refuses tEXt/zTXt/iTXt/eXIf). Output is byte-identical for
the same drawing calls.
"""
import struct
import zlib

COLOURS = {
    "white": (255, 255, 255), "black": (0, 0, 0), "red": (220, 30, 30),
    "green": (30, 160, 60), "blue": (30, 70, 220), "yellow": (245, 205, 20),
    "orange": (245, 130, 20), "purple": (130, 40, 170), "grey": (128, 128, 128),
}


class Canvas:
    """An RGB pixel grid filled with a background colour."""

    def __init__(self, width, height, background="white"):
        self.width, self.height = width, height
        self.px = bytearray(bytes(COLOURS[background]) * (width * height))

    def _set(self, x, y, rgb):
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 3
            self.px[i:i + 3] = bytes(rgb)

    def rect(self, x0, y0, x1, y1, colour):
        """Fill the rectangle [x0, x1) x [y0, y1)."""
        rgb = COLOURS[colour]
        for y in range(max(0, y0), min(self.height, y1)):
            for x in range(max(0, x0), min(self.width, x1)):
                self._set(x, y, rgb)

    def circle(self, cx, cy, r, colour):
        """Fill the disc of radius r around (cx, cy)."""
        rgb = COLOURS[colour]
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                    self._set(x, y, rgb)

    def triangle(self, a, b, c, colour):
        """Fill the triangle with corners a, b, c (each (x, y))."""
        rgb = COLOURS[colour]

        def edge(p, q, x, y):
            return (q[0] - p[0]) * (y - p[1]) - (q[1] - p[1]) * (x - p[0])

        xs, ys = (a[0], b[0], c[0]), (a[1], b[1], c[1])
        for y in range(min(ys), max(ys) + 1):
            for x in range(min(xs), max(xs) + 1):
                w = (edge(a, b, x, y), edge(b, c, x, y), edge(c, a, x, y))
                if all(v >= 0 for v in w) or all(v <= 0 for v in w):
                    self._set(x, y, rgb)

    def png(self):
        """The image as PNG bytes: IHDR, one IDAT, IEND; filter 0 on every row."""
        stride = self.width * 3
        raw = b"".join(b"\x00" + bytes(self.px[y * stride:(y + 1) * stride])
                       for y in range(self.height))
        ihdr = struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
                + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b""))


def _chunk(kind, data):
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
