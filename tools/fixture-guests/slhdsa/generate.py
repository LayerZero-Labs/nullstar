"""Generate distinct, deterministic SLH-DSA-SHAKE-128s test records with OpenSSL 3.5+."""
import argparse
import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# SubjectPublicKeyInfo for id-slh-dsa-shake-128s, followed by the 32-byte public key.
SPKI = bytes.fromhex("3030300b060960864801650304031a032100")


def record(openssl, index):
    # Public test seeds only. Never use the resulting keys outside this benchmark.
    prefix = b"nullstar/slh-dsa-shake-128s/v1/" + index.to_bytes(4, "little")
    seed = hashlib.shake_256(prefix + b"/seed").digest(48)
    msg = hashlib.shake_256(prefix + b"/msg").digest(512)

    def run(*args):
        return subprocess.check_output([openssl, *args], cwd=directory)

    with tempfile.TemporaryDirectory() as directory:
        Path(directory, "msg").write_bytes(msg)
        run("genpkey", "-algorithm", "SLH-DSA-SHAKE-128s",
            "-pkeyopt", "hexseed:" + seed.hex(), "-out", "sk.pem")
        public = run("pkey", "-in", "sk.pem", "-pubout", "-outform", "DER")
        run("pkeyutl", "-sign", "-inkey", "sk.pem", "-rawin", "-in", "msg",
            "-pkeyopt", "deterministic:1", "-out", "sig")
        run("pkeyutl", "-verify", "-inkey", "sk.pem", "-rawin", "-in", "msg", "-sigfile", "sig")
        sig = Path(directory, "sig").read_bytes()
    if (len(public) != len(SPKI) + 32 or not public.startswith(SPKI + seed[32:])
            or len(sig) != 7856):
        raise ValueError("unexpected OpenSSL key or signature encoding")
    return public[-32:] + msg + sig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--openssl", default="openssl")
    args = parser.parse_args()
    if args.count < 1 or args.jobs < 1:
        parser.error("count and jobs must be positive")
    with args.output.open("xb") as out, ThreadPoolExecutor(args.jobs) as pool:
        for data in pool.map(lambda i: record(args.openssl, i), range(args.count)):
            out.write(data)
            out.flush()
