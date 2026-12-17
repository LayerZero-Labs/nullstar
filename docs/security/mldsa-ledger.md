# ML-DSA challenge accounting

Research implementation. Full guest verification remains unadmitted. The
[specification](../../specs/nullstar/mldsa.md) defines the relation. The
[executable ledger](artifacts/ledger_mldsa.py) supplies the site-by-site tables,
and the [workload inventory](artifacts/ledger-workloads.json) records selected
compositions. These files supersede the pre-filter snapshot of V12.

## Parameters and claim counts

Here m is the log of the padded Boolean constraint count **per call**, s is
the log of the record size **in bits**, and b is the log of the padded count.
The last column is the arithmetic bound from the prime stream. Commitment rows,
advice limits and available memory impose separate restrictions.

| Instance and census | m | s | log bits of W per call | Standalone W claims | Linked W claims | Added G coefficients | Maximum b |
|---|---:|---:|---:|---:|---:|---:|---:|
| [44](artifacts/ledger-mldsa-census.json) | 20 | 15 | 21 | 9 | 10 | 11 | 20 |
| [44m](artifacts/ledger-mldsa44m-census.json) | 20 | 16 | 21 | 9 | 10 | 11 | 20 |
| [87](artifacts/ledger-mldsa87-census.json) | 21 | 16 | 22 | 15 | 16 | 17 | 19 |
| [87m](artifacts/ledger-mldsa87m-census.json) | 21 | 16 | 22 | 15 | 16 | 17 | 19 |

The m suffix selects V17, pure ML-DSA with a 512-byte message and empty
context hashed in the lane. In the default relation μ is supplied. A claim
about a message then requires the pinned guest to compute and check it.
Both versions check tr. For the exact external and internal verification
algorithms see [FIPS 204, Algorithms 3 and 8](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf).

## Reproduction

From the repository root, with Python 3.10 or later and assertions enabled,
the following commands print the standalone table and the linked V17 table.

```sh
python3 docs/security/artifacts/ledger_mldsa.py --set 44 --b 0,5,7,10,20
python3 docs/security/artifacts/ledger_mldsa.py --set 44m --linked --b 0,1,2,10,14,15
```

A lane that declares `bitz_r1` (spec V19) is checked with `--linked --r1 r`.
Every set passes for every r in [12, 20] at b ≤ 14. The standalone batch always
runs the shipped profile, so `--r1` requires `--linked`:

```sh
python3 docs/security/artifacts/ledger_mldsa.py --set 44m --linked --b 0,1,2,7,10,14 --r1 12
```

Each set also has a saved census at r₁ = 12 (`ledger-mldsa*-census-r1-12.json`,
regenerated with `--linked --b 0,1,2 --r1 12 --census PATH`). The live test
`the_lane_transcript_is_the_ledgers_census_at_r1_12` compares the verifier's draws
with it, including the seed's 20 grinding bits. The prime-lane attack suite runs
at r₁ = 12, 15, 17 and 20 (`bitz_attacks_at_every_declared_r1`).

For any of the four sets, use `--linked --b 0,1,2,10,15 --census PATH` to
regenerate that instance's saved census. The [workload script](artifacts/ledger_workloads.py)
checks all four files, every b through the respective arithmetic bound (82
linked cases), the source anchors and integer ranges. It reports the main
PCS costs separately from the linked lane. Use the fresh Akita, WHIR and flock exports
described in [the guide](../report/MAINTAINING.md). The standalone script
uses the saved backend exports. Its PCS rows do not certify a linked guest.

The live lane tests in [link/tests.rs](../../crates/arguments/mldsa/src/mldsa/link/tests.rs)
compare m against the canonical circuit and check each draw at b = 0, 1, 2.
The [guest test](../../crates/composition/src/zkvm/prover/e2e.rs) separately
compares the changes to the main transcript. Larger shapes in the inventory
are arithmetic evaluations of the same site formulas.

## Where the losses enter

1. The Boolean reduction checks a multilinear residual, cubic rounds, a
   quadratic combination of three evaluations and a quadratic reshape.
   The permutation proof runs a separate GKR instance on each covered block.
   For set 87 the two unused blocks also contribute input/output zero claims.
2. The ExpandA filter checks the ordered rejection sampling relation. Its
   degree-11 filter rounds, batching challenge and two gather reductions
   contribute four claims on W. The prime checks use Fp, including the
   extra unit of loss on the call rounds. The integer range checks guard
   the reduction from integer equalities to this field. They rely on the
   Boolean comparisons for canonical representatives.
3. BitZ has a separate seed event κ₀. The ledger checks both the fresh-stream
   charge and the fixed-good-stream 9/8 bound at the configured grinding.
   The single-copy table uses the fresh-stream charge. Fixing a stream
   introduces an additional good-stream hypothesis.
4. The shared sequence gives 8 or 14 claims. Standalone mode adds one
   statement claim and batches powers of one challenge, loss 8 or 14.
   Linked mode adds two W claims, a T claim and a U claim after W is fixed.
   The link uses one run for the record and verdict points. Its two
   multilinear identities cost at most s + 6 + 2b by a union bound, even
   though they share the b call coordinates.
5. On the main transcript, the fork and digest carry zero algebraic loss.
   The join precedes the independent Mosaic coefficients. Each existing
   independent batch still costs one unit. T gains one coefficient and G
   gains the entries in the table. Increasing the dimension of G adds
   quadratic rounds. Any change to the number of slots, batch scheme,
   transcript labels or commitment rows needs its own accounting.

The ledger checks each physical run against L · 2^128 ≤ |C| · 2^g for loss L,
challenge set C and g grinding bits. The single-copy sum instead includes
κ₀, ΣL_K / 2^128 and ΣL_Fp / p **before** grinding. Neither calculation prices
an adaptive end-to-end Fiat–Shamir reduction, extraction across forks, setup
failure or digest collisions. See the [security supplement](sections/optional-circuits.tex).
