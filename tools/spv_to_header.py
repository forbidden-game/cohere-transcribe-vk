#!/usr/bin/env python3
"""Convert compiled .spv binary into a C11 static const uint32_t array header."""

import struct
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 4:
        sys.exit("Usage: spv_to_header.py <input.spv> <output.h> <symbol_name>")
    spv_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    sym = sys.argv[3]

    raw = spv_path.read_bytes()
    if len(raw) % 4 != 0:
        sys.exit(f"Invalid SPIR-V length ({len(raw)}) in {spv_path}")
    words = struct.unpack(f"<{len(raw) // 4}I", raw)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"/* Auto-generated from {spv_path.name} ({len(raw)} bytes). Do not edit. */",
        "#include <stdint.h>",
        f"static const uint32_t {sym}_words[{len(words)}] = {{",
    ]
    for i in range(0, len(words), 8):
        chunk = ", ".join(f"0x{w:08x}u" for w in words[i : i + 8])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append(f"static const size_t {sym}_bytes = sizeof({sym}_words);")
    lines.append("")
    out_path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
