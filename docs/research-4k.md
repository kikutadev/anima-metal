# 4K research

4K is a research topic. Fixed-grid 3072×4096 generation can finish but currently duplicates limbs or fails to form a subject. Square 4096² progressive generation has also completed; stable high-quality direct generation remains unresolved.

| Mode | Resolution | Wall time | Peak physical footprint |
|---|---|---:|---:|
| Progressive + spectral RoPE | 2304×4096 | 83.76 s | 5.10 GiB |
| Fixed grid, dense Turbo 8 steps | 3072×4096 | 955.34 s | 5.29 GiB |
| Fixed grid, Base + 4-step LoRA, mixed attention, RoPE 768 | 3072×4096 | 234.56 s | 5.34 GiB |

![Progressive 4K research output](../examples/4k-research.jpg)

[Fixed-grid failure](../examples/fullbody-fixed4k-failure.jpg) · [Fixed-grid position-scale comparison](../examples/4k-position-comparison.jpg) · [Dense report](../benchmarks/fixed4k-dense.json) · [Position control report](../benchmarks/fixed4k-position768.json) · [Progressive report](../benchmarks/progressive4k.json)

Future research: preserve global anatomy and fine detail at a fixed grid; isolate position encoding and attention concentration; compare against dense attention; optimize after quality is established. Progressive expansion is a separate comparison path.
