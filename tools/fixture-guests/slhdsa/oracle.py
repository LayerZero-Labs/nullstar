"""Independent byte-oriented SHAKE-128s verifier and batch sizing oracle."""
import argparse
import hashlib
import struct
from pathlib import Path

RECORD = 32 + 512 + 7856


def power(n):
    return 1 << (n - 1).bit_length()


def verify(record):
    if len(record) != RECORD:
        raise ValueError("bad record length")
    seed, root, msg, sig = record[:16], record[16:32], record[32:544], record[544:]
    calls = 0

    def shake(data, n=16):
        nonlocal calls
        calls += len(data) // 136 + 1
        return hashlib.shake_256(data).digest(n)

    def h(kind, key, high, low, data):
        address = struct.pack(">IIQIIII", layer, 0, tree, kind, key, high, low)
        return shake(seed + address + data)

    nodes = iter(sig[i:i + 16] for i in range(0, len(sig), 16))

    def path(node, kind, key, idx, height):
        for level in range(1, height + 1):
            sibling = next(nodes)
            pair = sibling + node if idx & 1 else node + sibling
            idx >>= 1
            node = h(kind, key, level, idx, pair)
        return node

    digest = shake(next(nodes) + seed + root + b"\0\0" + msg, 30)
    tree = int.from_bytes(digest[21:28], "big") % (1 << 54)
    leaf = int.from_bytes(digest[28:], "big") % 512
    layer = 0
    roots = []
    md = digest[:21].hex()
    for i in range(14):
        idx = i * 4096 + int(md[3 * i:3 * i + 3], 16)
        node = h(3, leaf, 0, idx, next(nodes))
        roots.append(path(node, 3, leaf, idx, 12))
    node = h(4, leaf, 0, 0, b"".join(roots))

    for layer in range(7):
        digits = node.hex()
        digits += "%03x" % sum(15 - int(x, 16) for x in digits)
        pk = []
        for i, digit in enumerate(digits):
            x = next(nodes)
            for step in range(int(digit, 16), 15):
                x = h(0, leaf, i, step, x)
            pk.append(x)
        node = path(h(1, leaf, 0, 0, b"".join(pk)), 2, 0, leaf, 9)
        leaf, tree = tree % 512, tree >> 9
    if next(nodes, None) is not None:
        raise ValueError("unused signature bytes")
    # Each layer costs C + 45 - digit_sum_base16(C), C in 0..480.
    # The result is a multiple of 15 in 45..510, including the checksum.
    if not 288 + 7 * 45 <= calls <= 288 + 7 * 510 or (calls - 288) % 15:
        raise AssertionError("unexpected WOTS+ chain count")
    return node == root, calls


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    args = parser.parse_args()
    data = args.records.read_bytes()
    if not data or len(data) % RECORD:
        parser.error("expected nonempty, whole records")
    total = 0
    print("count,calls,padded_calls")
    for start in range(0, len(data), RECORD):
        ok, calls = verify(data[start:start + RECORD])
        count = start // RECORD + 1
        if not ok:
            raise ValueError(f"bad signature at record {count}")
        total += calls
        print(f"{count},{total},{power(total)}")
