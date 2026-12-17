"""Instrument a disposable benchmark build tree. Apply the same hooks to both revisions."""
from pathlib import Path
import shutil


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"{path}: expected one benchmark hook at {old!r}")
    path.write_text(text.replace(old, new))


if __name__ == "__main__":
    # CI also instruments the base revision, which can predate the workspace.
    split = Path("../primitives/transcript").is_dir()
    src = Path("../primitives/transcript/src") if split else Path("src")
    bitz = Path("../protocols/bitz/src/bitz/mod.rs") if split else src / "subprotocols/bitz/mod.rs"
    module = "nullstar_transcript" if split else "crate"
    shutil.copyfile(Path(__file__).with_name("bench_bitz.rs"), src / "pow/bench_bitz.rs")
    replace(src / "pow.rs", "pub mod keccak;", "pub mod keccak;\npub mod bench_bitz;")
    replace(src / "pow.rs", "let nonce = least(&m, bits);", "let nonce = bench_bitz::search(&m, bits);")
    replace(src / "pow.rs", "let installed = jolt_transcript::set_pow_search(search_hook);",
            'eprintln!("bench_bitz ready");\n        let installed = jolt_transcript::set_pow_search(search_hook);')
    replace(bitz, "tr.grind_par(r1.grind_bits);",
            f"{module}::pow::bench_bitz::measure(|| tr.grind_par(r1.grind_bits));")
