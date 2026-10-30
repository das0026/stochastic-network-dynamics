# Third-party code

This copy keeps the comparison implementations and dependencies needed to
build the three C++ programs. It does not claim that all files share one
licence. Existing notices inside source files are kept unchanged.

## PA and PA*

The proposal-array headers come from
[Daniel Allendorf's proposal-array project](https://github.com/Daniel-Allendorf/proposal-array).
The MIT licence is retained at
`samplers/ProposalArrayStar_Allendorf/proposal-array-main/LICENSE`.
The local adapter and copied headers include changes from the working project;
this is not an untouched upstream release.

## FT and FT*

The local C++ implementations are associated with Matias-style sampling and
the [dynamic-weighted-index project](https://github.com/manpen/dynamic-weighted-index).
The existing upstream MIT licence is retained at
`samplers/FT_Matias/dynamic-weighted-index-master/LICENSE`.
The upstream Rust implementation, examples, and benchmarks are not included.

## BUS

The BUS adapter uses modified headers from
[CUHK-DBGroup/WSS-WIRS](https://github.com/CUHK-DBGroup/WSS-WIRS).
The upstream citation is:

Fangyuan Zhang, Mengxu Jiang, and Sibo Wang. *Efficient Dynamic Weighted Set
Sampling and Its Extension*. Proceedings of the VLDB Endowment, 17(1):15–27,
2023.

The copied upstream snapshot has no standalone licence file. Its README asks
users to cite the paper, but that request is not a redistribution licence.
Please confirm permission with the authors before publishing this component;
this copy does not assign it an MIT, BSD, or other licence.

Two dependencies retain their MIT notices inside their headers:

- `XoshiroCpp.hpp`, by Ryo Suzuki;
- `robin_hood.h`, by Martin Ankerl.

Both are under `samplers/BUS_Zhang/WSS-WIRS-main/WSSWIRS/`.

## EBUS

`samplers/EBUS_Hafner/EBUSSampler.hpp` remains because the shared comparison
header includes it. The EBUS reference project is
[WeightVectors.jl](https://github.com/LilithHafner/WeightVectors.jl), by Lilith
Orion Hafner, Adriano Meligrana, and contributors. Its existing GPL-3.0-or-later
licence is retained at `samplers/EBUS_Hafner/WeightVectors.jl-main/LICENSE`.
The Julia source, tests, and benchmarks are not included. The presence of this
reference licence is not a new project-wide licence or a claim that all local
implementations have identical licensing terms.

## dSFMT

The random-number generator comes from
[MersenneTwister-Lab/dSFMT](https://github.com/MersenneTwister-Lab/dSFMT), by
Mutsuo Saito, Makoto Matsumoto, and the institutions named in its source.
The BSD licence referred to by the existing headers is included at
`SFMT/dSFMT/LICENSE.txt`, using the text published by that upstream project.

## Dataset

Hamsterster is separate from the software. See `data/README.md` for its source,
the preparation already applied, and the provider's sharing terms.

No new licence has been selected for the project's own code in this copy.
The project authors should settle that choice, and any unresolved third-party
permissions, before releasing a public repository.
