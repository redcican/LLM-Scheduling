# Worked prompt input/output pairs

This directory holds a small audit trail of concrete prompt/response examples
useful for spot-checking the encoder and the JSON validator. The figure
`fig:prompt_fjsp` in the manuscript renders one such pair (4-job, 3-machine,
2-worker, generation 47) for the reader; the JSON files below carry it (and a
few mutation examples) in machine-readable form for direct replay.

| File                          | Mode      | Instance        | Generation |
|-------------------------------|-----------|-----------------|------------|
| `crossover_4x3x2_g47.json`    | crossover | 4×3×2 toy       | 47         |
| `crossover_BSI_M_g120.json`   | crossover | BS-I Medium     | 120        |
| `mutation_MK05_g350.json`     | mutation  | MK05            | 350        |

The author-verified replay files will be added before camera-ready submission.
