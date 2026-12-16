"""Derive experimental gate schedules from the original Jolt frontend census.

Keep the original inventory intact. Indices in remove and edit refer to the
original site list. Recompute squeeze runs after changing the absorb boundaries.
"""
import argparse
import hashlib
import json
from pathlib import Path

import ledger_bitz as bitz

HERE = Path(__file__).resolve().parent
BASE = HERE / "ledger-jolt-census.json"
OUT = HERE / "ledger-custom-gates.json"


def changes(case, mode):
    ram = mode in ("ram", "alu")
    alu = mode == "alu"
    removed, edits = [], {}
    ledger = bitz.Ledger()
    for i, site in enumerate(case["sites"]):
        stage, role = site["stage"], site["role"]
        if (stage == "DL-C broadcast" or (ram and stage == "DL-A broadcast")
                or (alu and stage == "DL-A bitwise")):
            removed.append(i)
            continue
        delta = {}
        if stage == "5.1 Spartan" and alu:
            if role == "shared cycle rounds":
                delta.update(loss=4, degree=4, round_message_words=3)
            elif role == "rho (6)":
                delta.update(elements=8, role="rho (8)", message_words=8)
        if ram and stage.startswith("DL-B") and role.startswith("gamma"):
            # Move one Z_b and L leaves to DL-B, retiring two operand openings. ALU removes two AND inputs.
            count = site["elements"] + case["L"] - 1 - 2 * alu
            # The last RAM tree opens L bits. With bitwise DL-A it is the two
            # bitwise terminal words instead. The M lane then sends four words.
            words = (case["L"] if alu else 2) + 4 * bool(case["l"])
            delta.update(elements=count, role=f"gamma ({count} claims)", fresh=True,
                         message_words=words)
        if stage == "5.8 Shout" and role.startswith("gamma"):
            # Register Twist now sends its terminal values before this draw.
            delta.update(elements=site["elements"] - 2 - ram, fresh=True)
        if stage == "7.2 Mosaic" and role == "alpha":
            delta.update(elements=site["elements"] - 3)
        if stage == "7.4 program slot Mosaic" and role.startswith("alpha"):
            count = site["elements"] - 2 - ram
            delta.update(elements=count, role=f"alpha ({count} claims)")
        if delta:
            edits[str(i)] = delta
        ledger.sites.append(dict(site, **delta))

    runs = bitz.runs(ledger)
    assert all(r["within_target"] for r in runs)
    sigma = sum(s["loss"] for s in ledger.expanded() if s["kind"] != "seed")
    n = case["n"]
    # DL-C: 1 + 3n + 7 + 4. DL-A broadcast: 1 + 3n + 7 + 6.
    # Bitwise DL-A has n+6 cubic rounds. The quartic cycles add n.
    assert sigma == case["sigma_L"] - (3*n + 12) - ram*(3*n + 14) - alu*(2*n + 18)
    return dict(remove=removed, edit=edits, sigma_L=sigma, runs=len(runs))


def generate():
    base = BASE.read_bytes()
    cases = json.loads(base)["cases"]
    out = [dict(base=i, **{mode: changes(case, mode) for mode in ("control", "ram", "alu")})
           for i, case in enumerate(cases)]
    lines = ['{"base_sha256":"' + hashlib.sha256(base).hexdigest() + '","cases":[']
    lines.extend(json.dumps(c, separators=(",", ":")) + ("," if i+1 < len(out) else "")
                 for i, c in enumerate(out))
    return "\n".join(lines + ["]}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = generate()
    if args.write:
        OUT.write_text(result)
    assert OUT.read_text() == result, "stale gate census"
    print(f'{3 * len(json.loads(result)["cases"])} experimental schedules checked')
