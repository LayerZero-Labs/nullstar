"""Instrument a disposable benchmark build tree. Apply the same hooks to both revisions."""
from pathlib import Path
import shutil


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"{path}: expected one benchmark hook at {old!r}")
    path.write_text(text.replace(old, new))


if __name__ == "__main__":
    src = Path("src")
    shutil.copyfile(Path(__file__).with_name("bench_bitz.rs"), src / "pow/bench_bitz.rs")
    replace(src / "pow.rs", "pub mod keccak;", "pub mod keccak;\npub(crate) mod bench_bitz;")
    replace(src / "pow.rs", "let nonce = least(&m, bits);", "let nonce = bench_bitz::search(&m, bits);")
    replace(src / "pow.rs", "let installed = jolt_transcript::set_pow_search(search_hook);",
            'eprintln!("bench_bitz ready");\n        let installed = jolt_transcript::set_pow_search(search_hook);')
    replace(src / "subprotocols/bitz/mod.rs", "tr.grind_par(r1.grind_bits);",
            "crate::pow::bench_bitz::measure(|| tr.grind_par(r1.grind_bits));")
