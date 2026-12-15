"""Conditional, single-copy interactive sums at measured guest layouts.

Run after the maintenance chain, with --sites-dir pointing at freshly exported
akita.json, whir.json and flock-{slim,fast,ud}.json files. No use of the older separated flock runs.
Print and check the checked-in result by default. --write replaces it.
These are model calculations, not an extraction result or a Fiat-Shamir theorem.
"""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import ledger_jolt as j
import ledger_keccak as keccak
import ledger_mldsa as ml

if not __debug__:
    raise SystemExit("run with assertions enabled")

HERE = Path(__file__).resolve().parent
RESULT = HERE / "ledger-workloads.json"

# OutputBlock.v and ProofParams from the guest_layout example. n_g, n_pre
# are the logical bit dimensions. u is the byte dimension of untrusted advice.
CASES = {
    "reth-26439257": dict(n=25, L=20, w=20, v=4, u=None, n_g=33, n_pre=28, l_g=7),
    "reth-26447715": dict(n=26, L=20, w=20, v=4, u=None, n_g=34, n_pre=28, l_g=10),
    "ml44m-32768-shared": dict(n=18, L=27, w=8, v=4, u=18, n_g=36, n_pre=31, b=15,
                               shared_v1=[21, 18, 6]),
    "ml44m-16384-shared": dict(n=17, L=26, w=8, v=4, u=17, n_g=35, n_pre=30, b=14,
                               shared_v1=[21, 18, 6]),
    "ml44m-8192-shared": dict(n=17, L=25, w=8, v=4, u=16, n_g=34, n_pre=29, b=13,
                              shared_v1=[21, 18, 6]),
    "ml44m-16384": dict(n=17, L=26, w=8, v=4, u=17, n_g=36, n_pre=30, b=14),
    "slh-endpoint-486": dict(n=25, L=28, w=12, v=9, u=29, n_g=34, n_pre=25, h=20, shake=True),
    "slh-shake-128s-486": dict(n=26, L=28, w=12, v=9, u=29, n_g=36, n_pre=25, h=20),
}


def ml_cases():
    assert not ml.check_anchors()
    sizes = {}
    for variant in ("44", "44m", "87", "87m"):
        base = int(variant.rstrip("m"))
        params = f"params{variant}.rs"
        origin, selected = ml.params(base), ml.params(base, params)
        diff = {k for k in origin.keys() | selected.keys() if origin.get(k) != selected.get(k)}
        assert diff <= {"MSG_BYTES", "STMT_LOG"}
        c = ml.constants(base, pfile=params)
        m = ml.default_m(base)
        path = HERE / f"ledger-mldsa{'' if variant == '44' else variant}-census.json"
        saved = json.loads(path.read_text())["cases"]
        assert [case["b"] for case in saved] == [0, 1, 2, 10, 15]
        for case in saved:
            assert case == ml.census_case(c, case["b"], m, True)
        assert all(ok for _, ok in ml.prime_ranges(base).values())
        for b in range(c["B_MAX"] + 1):
            r = ml.ledger(c, b, m, {}, linked=True)
            assert not r["violations"], r["violations"]
            assert not r["multi"]
        sizes[variant] = dict(m=m, b_max=c["B_MAX"], w_claims=c["CLAIMS"] + 1,
                              statement_bits_log=c["STMT_LOG"])
    return sizes


def frontend(n, L, w, v, u, n_g, n_pre, l_g=None, b=None, h=None, shared_v1=None, shake=False):
    # Reth has the committed program, M lane and pair table. The signature
    # guests have a public program and a trusted-advice precommitment.
    assert sum(x is not None for x in (l_g, b, h)) == 1
    l, lp, ops = (17, 22, 1353) if l_g is not None else (0, 0, 0)
    program = (n_pre, j.ROM_CLAIMS[j.FULL] + j.IMAGE_CLAIMS + j.PROGRAM_REGISTER_LEAVES) if l else None
    ta = None if l else (n_pre, 2 + int(b is not None))
    ulog = None if u is None else u + 3
    reg = dict(j.A_REGISTRY, final_ram_window_log=v)
    lg = j.frontend_sites(n, l, ops, lp, w, L, program, ta, ulog, registry=reg, l_g=l_g)
    j.check_lanes(lg.sites, n, l, lp, w)
    base = j.layout(n, l, lp, w + 1, ulog, l_g=l_g)
    extra, detail = 0, {}
    if b is not None:
        c = ml.constants(44, pfile="params44m.rs")
        assert c["STMT_LOG"] + b == n_pre and u == b + 3
        if shared_v1 is None:
            # W occupies one aligned half. Other components fit in the other.
            assert base["n_G"] <= c["CALL_LOG"] + b == n_g - 1
        else:
            # Rotate the high call-bit selectors behind the invocation index.
            # An independent circuit test checks the free interval against all rows.
            assert shared_v1 == [21, 18, 6]
            row, block, index = shared_v1
            assert c["CALL_LOG"] == row and n_g == row + b
            assert index < 1 << (row - block)
            assert base["used_bits"] <= 1 << (block + b)
            detail.update(reserved_bits=1 << (block + b), ordinary_bits=base["used_bits"])
        lane = ml.ledger(c, b, ml.default_m(44), {}, linked=True)
        assert not lane["violations"]
        extra = lane["total"]
        if shared_v1 is not None:
            seed, = [row["site"] for row in lane["rows"] if row["site"].kind == "seed"]
            assert seed.loss == math.ceil(2**128 * lane["kappa0"])
            assert 9 * seed.loss <= 8 * (1 << seed.grind)
            detail.update(seed_loss=seed.loss, seed_grind=seed.grind)
        detail.update(ml_sigma_K=lane["sum_k"], ml_sigma_Fp=lane["sum_fp"],
                      ml_log_kappa0=round(math.log2(lane["kappa0"]), 6))
    elif h is not None:
        assert u == h + 9
        used = base["used_bits"]
        private = () if shake else (h + 12, h + 15)  # compact tail then head
        for log in private:
            size = 1 << log
            used = ((used + size - 1) // size + 1) * size
        assert (used - 1).bit_length() == n_g
        # The lookup starts with a positive nonce and ends by sending the
        # slot value and the three ports. No run crosses these boundaries.
        lane = keccak.endpoint(h) if shake else keccak.compact(h)
        detail.update(keccak_loss=lane.check(), lookup_loss=keccak.lookup(n, h, w, shake).check())
        extra = (detail["keccak_loss"] + detail["lookup_loss"]) / 2**128
    else:
        assert base["n_G"] == n_g

    # G grows before any commitments. Independent Mosaic coefficients cost
    # loss 1 regardless of count. The lane's fork/digest have zero algebraic
    # loss, and a join absorbs a message before alpha. Charge each extra round.
    rounds, = [s for s in lg.sites if s["stage"] == "7.2 Mosaic" and s["role"].startswith("rounds")]
    assert rounds["multiplicity"] == base["n_G"] and rounds["loss"] == 2
    rounds["multiplicity"] = n_g
    assert j.runs_ok(lg) and all(r["within_target"] for r in j.physical_runs(lg))
    error = sum(Fraction(s["loss"], ml.P if s["field"] == "Fp" else 2**128)
                for s in lg.expanded())
    return float(error) + extra, detail


def check_akita(path, saved):
    # The CLI also prints catalog planning diagnostics before the JSON object.
    text = path.read_text()
    doc = json.loads(text[text.index("{"):])
    assert doc["backend"] == "akita"
    rows = doc["per_log_carriers"]
    assert set(map(int, rows)) == set(saved)
    for log, expected in saved.items():
        live = rows[str(log)]
        assert abs(live["interactive_error_log2"] - expected["interactive_error_log2"]) < 1e-9
        assert live["meets_target"] and len(live["sites"]) == len(expected["sites"])
        for x, y in zip(live["sites"], expected["sites"]):
            # The grid uses compact role names, the CLI uses Rust Debug.
            role = x["role"]
            if role != y["role"] and " {" in role:
                role, args = role.removesuffix(" }").split(" { ")
                for item in args.split(", "):
                    key, val = item.split(": ")
                    if key == "level":
                        assert int(val) == y["level"]
                    elif key == "protocol":
                        role += "/" + val
                    else:
                        assert key in ("stage", "round")
                        role += "/" + key + val
            assert role == y["role"], (log, role, y["role"])
            # 'order' annotates the reference table. zip checks actual ordering.
            for key, val in y.items():
                if key in ("role", "order"):
                    continue
                assert x[key] == val or (isinstance(val, float) and abs(x[key] - val) < 1e-9), (log, role, key)


def check_whir(path, rows):
    profiles = json.loads(path.read_text())
    assert set(profiles) == {"whir-r2", "whir-r4", "whir-R"}
    for name, roles in profiles.items():
        assert set(roles) == {"trace", "program", "trusted"}
        for key, logs in roles.items():
            role = "trace" if key == "trace" else "precommitted"
            expected = rows[name]["raw"][role]
            assert set(map(int, logs)) == set(expected)
            for log, live in logs.items():
                reference = expected[int(log)]["sites"]
                assert len(live["sites"]) == len(reference)
                for x, y in zip(live["sites"], reference):
                    assert x.keys() == y.keys()
                    for k, val in y.items():
                        assert x[k] == val or (isinstance(val, float) and abs(x[k] - val) < 1e-9), (name, key, log, k)
            checked = j.check_rows(logs)
            rows[name][role] = {int(k): r for k, r in checked.items()}


def tables(directory):
    pcs = j.pcs_rows()
    rows = j.backend_rows(pcs, j.load_backends())
    check_akita(directory / "akita.json", pcs)
    check_whir(directory / "whir.json", rows)
    for role in ("trace", "precommitted"):
        for k, row in rows["akita"][role].items():
            row["min_run_margin_bits"] = pcs[k]["min_margin_bits"]
    for name in ("flock-slim", "flock-fast", "flock-ud"):
        fresh = json.loads((directory / f"{name}.json").read_bytes())
        assert fresh["backend"] == "flock" and fresh["profile"] == name
        for role, prefix in (("trace", ""), ("precommitted", "precommitted_")):
            checked = j.check_rows(fresh[prefix + "per_log_carriers"])
            assert set(map(int, checked)) == set(range(15, 32))
            rows[name][role] = {int(k): r for k, r in checked.items()}
    return rows


def check_layout(path, args):
    """Compare every imported dimension and both slots with guest_layout."""
    actual = json.loads(path.read_text())
    block = "l_g" in args
    expected = {k: args.get(k) for k in ("n", "L", "u", "v", "w", "n_g", "b", "h")}
    size = args["n_pre"]
    expected.update(l=17 if block else 0, lp=22 if block else 0, ops=1353 if block else 0,
                    l_g=args.get("l_g", 0), r1=17, n_p=size if block else None,
                    n_t=None if block else size,
                    slots=[dict(role="Program" if block else "TrustedAdvice", log_carriers=size - 7),
                           dict(role="Trace", log_carriers=args["n_g"] - 7)])
    if args.get("shake"):
        expected["shake"] = True
    if "shared_v1" in args:
        expected["shared_v1"] = args["shared_v1"]
    assert actual == expected, (path, actual, expected)


def generate(directory, layouts):
    rows = tables(directory)
    result = dict(ml=ml_cases(), profiles={}, cases={},
                  live_rows=dict(akita=len(j.pcs_rows()), whir=sum(3 * len(p["trace"]) for k, p in rows.items()
                                                                 if k.startswith("whir-")),
                                 flock=sum(2 * len(p["trace"]) for k, p in rows.items() if k.startswith("flock-"))))
    for name, profile in rows.items():
        inventory = [r for role in ("trace", "precommitted") for r in profile[role].values()]
        margin = min(r["min_run_margin_bits"] for r in inventory)
        assert margin >= 0
        result["profiles"][name] = dict(role_rows=len(inventory), margin_bits=round(margin, 6))
    for name, args in CASES.items():
        if layouts:
            check_layout(layouts / f"{name}.json", args)
        error, detail = frontend(**args)
        out = dict(layout=args, extra=detail, frontend_log2=round(math.log2(error), 6), backends={})
        for backend, profile in rows.items():
            a, b = (j.slot_row(profile, args[key]) for key in ("n_g", "n_pre"))
            trace, pre = profile["trace"][a], profile["precommitted"][b]
            total = error + sum(2**r["interactive_error_log2"] for r in (trace, pre))
            margin = min(r["min_run_margin_bits"] for r in (trace, pre))
            out["backends"][backend] = dict(trace=a, precommitted=b, pcs_margin_bits=round(margin, 6),
                                             interactive_log2=round(math.log2(total), 6))
        result["cases"][name] = out
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites-dir", type=Path, required=True)
    ap.add_argument("--layout-dir", type=Path, help="check fresh guest_layout output for every case")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.write and not args.layout_dir:
        ap.error("--write needs --layout-dir to check the candidate shapes")
    data = generate(args.sites_dir, args.layout_dir)
    if args.write:
        RESULT.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    assert data == json.loads(RESULT.read_text()), "stale workload inventory"
    print("Reproduced", len(data["cases"]), "modeled cases and", len(data["profiles"]), "profiles.")
    if args.layout_dir:
        print("Matched", len(data["cases"]), "exported guest layouts.")
    else:
        print("Guest layouts unchecked. Supply --layout-dir to check exported layouts.")
