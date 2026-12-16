"""Check direct workspace dependencies, including optional and build dependencies."""
import json
import subprocess
import sys

PRIMITIVES = {"runtime", "field", "transcript", "polynomial"}
VM = {"riscv", "executor", "circuit", "witness"}
PROTOCOLS = {"sumcheck", "fpcheck", "bitz", "spartan", "twist", "shout", "mosaic"}
ARGUMENTS = {"cpu", "multiplication", "keccak", "mldsa"}
BACKENDS = {"pcs-akita", "pcs-whir", "pcs-flock"}

# The circuit and witness supply the column and claim types used by the reductions.
ALLOWED = {
    **{name: PRIMITIVES for name in PRIMITIVES},
    "riscv": set(),
    "executor": {"riscv"},
    "circuit": PRIMITIVES | {"riscv"},
    "witness": {"circuit"},
    **{name: PRIMITIVES | PROTOCOLS | {"circuit", "witness"} for name in PROTOCOLS},
    "pcs": PRIMITIVES,
    **{name: PRIMITIVES | {"pcs"} for name in BACKENDS},
    **{name: PRIMITIVES | PROTOCOLS | ARGUMENTS | {"pcs", "riscv", "circuit", "witness"}
       for name in ARGUMENTS},
    "composition": PRIMITIVES | VM | PROTOCOLS | ARGUMENTS | {"pcs"},
    "pcs-registry": BACKENDS | {"pcs"},
    "sdk": {"composition", "pcs-registry", "transcript"},
    "cli": {"sdk"},
    "testkit": {"transcript"},
}


def check():
    packages = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]
    ))["packages"]
    names = {p["name"]: p["name"].removeprefix("nullstar-") for p in packages}
    if set(names.values()) != set(ALLOWED):
        yield f"Update workspace rules for {sorted(set(names.values()) ^ set(ALLOWED))}"
    for package in packages:
        source = names[package["name"]]
        for dep in package["dependencies"]:
            if dep["kind"] == "dev" or dep["name"] not in names:
                continue
            target = names[dep["name"]]
            if source == "composition" and target == "testkit" and dep["optional"]:
                continue
            if target not in ALLOWED.get(source, set()):
                yield f"Forbidden dependency: {source} -> {target}"


if __name__ == "__main__":
    errors = list(check())
    if errors:
        sys.exit("\n".join(errors))
