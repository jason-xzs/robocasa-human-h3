# Third-party code and assets

The root MIT license covers this project's original orchestration, prompts and
documentation. It does not replace third-party licenses.

`third_party/VideoX-Fun/` contains the H3 import dependencies extracted from the
working local copy of [VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun).
Its Apache-2.0 license is preserved in that directory. Original copyright and
license notices within individual source files also remain in force.
`SOURCE.json` records the exact source hashes. The local extraction has no Git
metadata; an upstream commit is intentionally not claimed. This snapshot includes
local changes for mixed BF16/FP32 FSDP CPU offload, sequence parallelism, resuming
sampling and a narrowed H3 import surface. It is not an unmodified upstream release.

MiniMax-H3 weights, the RoboCasa/GR1 dataset, and HumanGen reference videos are
not redistributed here. Obtain them from their publishers under their own terms.
The repository only includes download metadata, hashes, and source descriptions.
CUDA, PyTorch, FlashAttention, xfuser and other dependencies keep their own licenses.
