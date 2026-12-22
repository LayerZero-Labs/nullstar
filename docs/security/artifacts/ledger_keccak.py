"""Conditional K-site accounting for compact Keccak and its optional CPU lookup.

Run without arguments to check the live-test fixture. --write updates that file.
Conventions match zkvm::prover::sites. No PCS or fork/join extraction claim.
"""
import argparse
import json
from pathlib import Path

if not __debug__:
    raise SystemExit("run with assertions enabled")


class Transcript:
    def __init__(self, stage):
        self.stage = stage
        self.sites = []
        self.runs = []

    def add(self, role, loss, gate, words, elements=1, rounds=1, degree=None):
        assert elements > 0 and rounds > 0 and 0 <= gate < 128
        fresh = bool(words or gate)
        assert rounds == 1 or (fresh and degree is not None)
        if fresh or not self.runs:
            self.runs.append([gate, 0])
        first = len(self.runs) - 1
        self.runs[first][1] += loss
        self.runs.extend([gate, loss] for _ in range(rounds - 1))
        self.sites.append(dict(index=len(self.sites), stage=self.stage, role=role,
                               field="K", kind="site", elements=elements, multiplicity=rounds,
                               degree=degree, loss=loss, grind_bits=gate, fresh=fresh,
                               message_words=words, runs=[first, len(self.runs) - 1]))

    def sumcheck(self, role, d, rounds, extra=0):
        self.add(role, d, (d - 1).bit_length(), d + extra, rounds=rounds, degree=d)

    def tree(self, name, bits, n, preceding):
        # One address root. Each sigma and the next gamma share a single nonce.
        for i in range((bits - 1).bit_length()):
            self.add(f"{name} {i} gamma", 1, 0, preceding if i == 0 else 0)
            self.sumcheck(f"{name} {i} product", 3, n + i)
            self.add(f"{name} {i} sigma", 1, 1, 2)

    def check(self):
        for gate, loss in self.runs:
            assert loss <= 1 << gate, (self.stage, gate, loss)
        total = sum(loss for _, loss in self.runs)
        assert total == sum(s["loss"] * s["multiplicity"] for s in self.sites)
        return total


def compact(h):
    assert h >= 0
    t = Transcript("compact Keccak")
    # 6 lane bits use the univariate skip. Seven deterministic equality
    # coordinates inject 128 Boolean residuals into K (live rank test).
    # h + 2 random suffix variables and one independent pairing
    # coefficient. Each coefficient of the latter has binary residuals.
    t.add("suffix and chi pairing", h + 3, (h + 14).bit_length(), 0, h + 3)
    # 64 coset values, zero on the base coset. Bound degree by 127.
    t.add("skip", 127, 7, 64, degree=127)
    t.sites[-1]["round_message_words"] = 64
    t.sumcheck("outer", 3, h + 9)
    t.add("affine wiring batch", 1, 0, 3, 3)
    t.sumcheck("inner", 2, 16)
    t.add("digest", 0, 0, 3, 4)
    assert t.check() == 190 + 4 * h
    return t


def endpoint(h):
    assert h >= 0
    t = Transcript("endpoint Keccak")
    variables = 11 + h
    t.add("output", variables, (variables - 1).bit_length(), 0, variables)
    for layer in reversed(range(24)):
        # The top value, then the terminal V_r of each preceding layer.
        t.sumcheck(f"round {layer} chi", 3, variables, extra=1)
        t.add(f"round {layer} batch", 2, 1, 3)
        t.sumcheck(f"round {layer} wiring", 2, 11)
    loss = sum(7 + h + i for i in range(3))
    t.add("padding", loss, (loss - 1).bit_length(), 1, 9 + h)
    t.add("digest", 0, 0, 0, 4)
    assert t.check() == variables + 24 * (3 * variables + 24) + loss
    return t


def lookup(n, h, w_f, shake=False):
    assert n > 0 and h >= 0 and w_f > 1
    t = Transcript("input Shout")
    # f and tau are contiguous. Use the implementation's conservative n+7.
    t.add("word", 7, (n + (11 if shake else 6)).bit_length(), 0, 6)
    if shake:
        t.add("SHAKE suffix", 5, 0, 0, 5)
    t.add("cycle", n, 0, 0, n)
    t.sumcheck("gated difference", 3, n)
    t.sumcheck("address histogram", 2, h + 5, extra=3)
    t.tree("input address", h + 5, n, 6 if shake else 2)
    t.add("ROM tags", 1, 0, h + 5, 6)
    t.sumcheck("ROM Shout", 2, w_f + n)
    t.tree("fetch", w_f, n, 1)
    t.add("register merge", 1, 0, w_f, h + 4)
    t.sumcheck("register Mosaic", 2, n + 8)
    # One slot value and three port evaluations follow, before RAM.
    t.check()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    # Arithmetic coverage, including transitions in the product tree depths and
    # the grind-bit ceilings. This grid does not assert that every layout fits.
    for h in range(0, 25):
        compact(h)
        endpoint(h)
        for n in range(17, 33):
            for w_f in range(8, 16):
                lookup(n, h, w_f)
                lookup(n, h, w_f, True)
    n, h, w_f = 17, 3, 8
    data = dict(n=n, h=h, w_f=w_f, compact=compact(h).sites, lookup=lookup(n, h, w_f).sites,
                endpoint=endpoint(h).sites, shake=lookup(n, h, w_f, True).sites)
    path = Path(__file__).with_name("ledger-keccak-census.json")
    if args.write:
        path.write_text(json.dumps(data, indent=1) + "\n")
    assert json.loads(path.read_text()) == data, "stale Keccak census"
    print("Keccak census matches. Run the keccak_shout::census tests in magnetar.")


if __name__ == "__main__":
    main()
