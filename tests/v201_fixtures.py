"""Handwritten V201 numeric fixtures shared by the adapter and data-pipeline tests."""
import struct
import zipfile
from jungle_nnue.data.katago_v201 import RawRow

def packed_planes(extra=None):
    planes = {0: [(x, y) for y in range(9) for x in range(7)],
              17: [(3, 8)], 18: [(3, 0)], 19: [(3, 7), (2, 8), (4, 8)],
              20: [(3, 1), (2, 0), (4, 0)],
              21: [(x, y) for y in (3, 4, 5) for x in (1, 2, 4, 5)],
              6: [(1, 7)], 13: [(5, 1)]}
    planes.update(extra or {})
    data = bytearray(528)
    for channel, squares in planes.items():
        for x, y in squares:
            index = y * 9 + x
            data[channel * 11 + index // 8] |= 1 << (7 - index % 8)
    return bytes(data)


def raw_row(extra=None):
    globals_ = [0.0] * 64
    targets = [0.0] * 64
    globals_[1] = 1.0
    targets[0:3] = (0.0, 1.0, 0.0)
    targets[16:19] = (0.6, 0.3, 0.1)
    targets[25] = 1.0
    targets[33] = 1.0
    targets[41:47] = (1, 2, 3, 4, 5, 6)
    targets[51] = 10
    targets[57] = 0.25
    targets[60] = 200
    targets[63] = 1
    return RawRow(packed_planes(extra), tuple(globals_), tuple(targets))


def npy(shape, dtype, payload, *, order=False):
    header = repr({"descr": dtype, "fortran_order": order, "shape": shape}).encode("latin1") + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload


def write_npz(path, rows, *, overrides=None):
    n = len(rows)
    arrays = {
        "binaryInputNCHWPacked": npy((n, 48, 11), "|u1", b"".join(r.packed for r in rows)),
        "globalInputNC": npy((n, 64), "<f4", b"".join(struct.pack("<64f", *r.globals) for r in rows)),
        "globalTargetsNC": npy((n, 64), "<f4", b"".join(struct.pack("<64f", *r.targets) for r in rows)),
    }
    arrays.update(overrides or {})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in arrays.items():
            archive.writestr(name, payload)


