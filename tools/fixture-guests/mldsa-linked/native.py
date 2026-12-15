"""Build the fresh-key prover for this CPU. Optional PGO trains on a verified proof."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from fresh import HERE

CRATE = HERE.parents[2] / "crates" / "magnetar"
DRIVER = "mldsa_fresh_bench"


def tool(*args):
    return subprocess.check_output(args, cwd=CRATE, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="separate directory for the native Cargo target")
    parser.add_argument("--pgo", action="store_true", help="train on keys 0..1024 with Flock Fast")
    parser.add_argument("--all-backends", action="store_true", help="keep Akita and WHIR in the driver")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    host = tool("rustc", "-vV").split("host: ")[1].splitlines()[0]
    target = root / "target"
    # Only PGO needs a separate target triple. This keeps build scripts
    # and procedural macros out of the instrumented program's profile.
    target_flags = ["--target", host] if args.pgo else []
    binary = (target / host if args.pgo else target) / "release" / DRIVER
    env = dict(os.environ, CARGO_TARGET_DIR=str(target),
               CARGO_PROFILE_RELEASE_CODEGEN_UNITS="1", CARGO_PROFILE_RELEASE_DEBUG="0",
               CARGO_PROFILE_RELEASE_LTO="thin")
    env.pop("CARGO_ENCODED_RUSTFLAGS", None)

    def build(flags):
        options = [] if args.all_backends else ["--no-default-features", "--features", "pcs-flock"]
        subprocess.run(["cargo", "build", "--release", "--locked", *target_flags,
                        "--bin", DRIVER, *options], check=True, cwd=CRATE,
                       env=dict(env, RUSTFLAGS=f"-C target-cpu=native {flags}".strip()))

    if args.pgo:
        tools = Path(tool("rustc", "--print", "sysroot")) / "lib/rustlib" / host / "bin"
        profdata = tools / "llvm-profdata"
        if not profdata.is_file():
            parser.error("missing llvm-profdata for this Rust compiler. Install rustup component llvm-tools-preview")
        profile = root / "train.profdata"
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            build(f"-C profile-generate={scratch}")
            training = dict(os.environ, MAGNETAR_PCS="flock-fast",
                            LLVM_PROFILE_FILE=str(Path(scratch) / "count-%m.profraw"))
            run = subprocess.check_output([sys.executable, HERE / "fresh.py", binary, "--shared-trace",
                                           "--counts", "1024"], env=training)
            row = json.loads(run.splitlines()[-1])
            if row["live"] != 1024 or row["first"] != 0 or row["backend"] != "flock-fast":
                raise RuntimeError("unexpected training proof")
            print(f"Training proof SHA-256 {row['proof_sha256']}", file=sys.stderr)
            subprocess.run([profdata, "merge", "-o", profile, scratch], check=True)
        build(f"-C profile-use={profile}")
    else:
        build("")
    print(binary)


if __name__ == "__main__":
    main()
