# Experimental Keccak endpoints and SHAKE256 blocks

The application pins the full program, provider, backend, capacities,
trusted record commitment and required success outputs. These profiles
use the experimental verifier. Full-program admission remains closed.
The ML-DSA statement and transcript are unchanged.

## Public profile

The module descriptor consists of a module byte, a little-endian u64 byte
offset and a u8 table exponent $h$. The existing module-table framing
binds it in the program key and instance digest. Keccak call markers in
the ROM require one matching table. It occupies an aligned $512\cdot2^h$
bytes in $U$. Entries contain two banks of 32 little-endian words, input
first. Profiles 6 through 8 require lanes 25 through 31 of **both** banks
to be zero. All capacity rows must satisfy the permutation. Honest padding
uses the permutation of zero.

| ID | Input binding | Permutation proof | Marker |
|---:|---|---|---|
| 4 | ordinary Shout | compact | 0x4b534854 |
| 5 | protected stores | compact | 0x4b53544f |
| 6 | ordinary Shout | endpoints | 0x4b534854 |
| 7 | protected stores | endpoints | 0x4b53544f |
| 8 | Shout with SHAKE suffixes | endpoints | 0x4b53484b |

The program key authenticates the concrete template expansion. Its row
count alone cannot authenticate a template. Select the profile before
commitment. No circuit wiring, pointer list, signing keys or chain lengths
are provided as verifier hints.

## Guest instructions

Use opcode 0x0b, funct3 2 and a nonzero destination. Sources hold aligned
byte addresses. Read the inputs before overwriting the destination. Every
instruction returns the output bank address using the same bounded index
and held pointer as the input checks. The destination may alias a source.

| funct7 | Payload from rs1 | Payload from rs2 | Meaning | Shout rows |
|---:|---:|---:|---|---:|
| 1 | 200 bytes | rs2 must be x0 | Keccak-f[1600] | 30 |
| 125 | 48 bytes | 16 bytes | SHAKE256 of the concatenation | 14 |
| 126 | 64 bytes | rs2 must be x0 | SHAKE256 | 14 |
| 127 | 80 bytes | rs2 must be x0 | SHAKE256 | 16 |

Only profile 8 enables the last three instructions. Their output bank
holds the entire post-permutation state. The first 136 bytes form the
first squeeze block. With $m$ payload words, input lane $m$ is 0x1f,
lane 16 is $2^{63}$ and every other non-payload lane is zero.

Four pointer rows precede the loads. Each Shout load holds the output
pointer on RV2 and writes cell $96+i$ for lane $i$. The split form reads
lanes 6 and 7 at offsets 0 and 8 from rs2. Each short form appends an
ADD of immediate zero to x0 with destination cell 121 for $m=8$ or 122
for $m=10$. RV2 still holds the pointer. ROM and CPU constraints force
the result to zero. A final move publishes the pointer. Ordinary full
calls have no suffix row. Protected stores retain their 55-row expansion.

## Compact reduction for profiles 4 and 5

The compact instance and round labels use v2. Profiles 6 through 8 keep their v1 labels.
Let $b$ be a five-lane row after the linear map and $o$ its committed output after removing
the round constant. Indices wrap within that row. For $j=0,2$, set

$$
A=b_{j+2}, \quad B=1+b_{j+1}+α b_{j+3}, \quad
C=o_j+b_j+α(o_{j+1}+b_{j+1}+b_{j+3}).
$$

Then $AB+C$ equals the original residual at $j$ plus $α$ times the residual at $j+1$.
Position 4 uses only the first residual. Across 24 rounds, the first 240 word positions
hold the pairs and the next 120 hold the singletons. Pad to 512 words. The committed state
layout and 16-variable inner check stay unchanged.

Draw $α$ with the $h+2$ random suffix coordinates after commitment. The seven fixed
coordinates inject the 128 binary residuals separately for the constant and linear
coefficients of $α$. A nonzero residual therefore gives a nonzero polynomial of total
degree at most $h+3$ before the skip challenge. The skip kernel processes both binary
products in separate 128-word windows and scales the second stream by $α$. It sends
one 64-element message. The outer check then takes $h+9$ cubic rounds. The verifier
applies the transpose of the three affine forms to the same three committed regions.
The conditional sum of the compact lane losses is $190+4h$ in units of $2^{-128}$.
This accounting excludes the lookup, the PCS and the fork and join analysis.

## Endpoint reduction

After commitment, fork with label `nullstar/keccak-endpoints/fork/v1` and
the existing four-element seed. The session is `nullstar/keccak-gkr/lane/v1`.
Label the reduction `nullstar/keccak-endpoints/rounds/v1`. Apply the
[ML-DSA Keccak reduction](../mldsa.md) to $2^h$ copies. Each of 24
layers uses $11+h$ cubic sumcheck rounds. After the three wire values,
a degree-two batch and eleven quadratic wiring rounds give the previous
state's evaluation. The verifier uses the fixed transpose of Keccak
wiring. Open the top and bottom claims in $U$ by inserting the bank bit
at coordinate 11 and extending by the table offset.

After the final value, label `nullstar/keccak-endpoints/padding/v1` and
draw $9+h$ coordinates after grinding for $24+3h$. Require three zero
openings on intervals $[25,26),[26,28),[28,32)$. A block of width $2^i$
uses the first $6+i$ coordinates, then its fixed high lane bits, then the
last $1+h$ coordinates for bank and copy. Both endpoints and all three
zero claims enter the trace Mosaic. Retain the compact lane digest and
join labels, exact section consumption, and digest equality before Mosaic.
These profiles have no committed private round columns.

## SHAKE input lookup

Profile 8 labels the main lookup `nullstar/keccak-shout/shake-blocks/v1`.
Grind for $n+12$ and draw six word coordinates $f$, five lane coordinates
$z$ and $n$ CPU coordinates in one run. Let $U_i(c)$ be input word $i$
of entry $c$ folded at $f$. Define

$$
D_m(c)=\sum_{i=m}^{31}\mathrm{eq}(z,i)
 \left(U_i(c)+\mathrm{fold}_f(\mathrm{pad}_m(i))\right).
$$

Use the ordinary Shout table with $D_8$ added at lane 25 and $D_{10}$
at lane 26. The padding proof requires the original cells to be zero.
Enable the gated comparison on ordinary Keccak loads and the two
specified zero-result rows. The latter check the suffix at the same
pointer as the payload.

At the histogram point $(q_l,q_c)$ the prover sends the histogram and
table evaluations followed by four input-bank evaluations. In order the
lane blocks are $[8,10),[10,12),[12,16),[16,32)$. For a block of width
$2^i$, use $f$, the low $i$ coordinates of $z$, the block's fixed high
bits, bank zero and $q_c$. Open all four claims in $U$. Weight each
evaluation by the equality of the fixed high bits to the rest of $z$.
All four terms and the known padding contribution recover $D_8(q_c)$.
The last three and the corresponding padding recover $D_{10}(q_c)$.
Add their lane-25 and lane-26 contributions at $q_l$ to the received
value. Open this raw input-bank claim at $(f,q_l,0,q_c)$ in $U$.
This reconstruction needs no division by a selector.

The address tree, ROM Shout, register merge, CPU, RAM, Mosaic and PCS
checks remain mandatory. The [site ledger](../../../docs/security/artifacts/ledger_keccak.py)
covers the added algebraic events. Its conditional estimates do not
establish extraction for concurrent Fiat–Shamir lanes.
