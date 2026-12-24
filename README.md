# paged-attention-wgsl

Zero-dependency **PagedAttention** block-pool allocator, sequence manager, WGSL decode shader generator, WebGPU compute pipeline wrapper, and CPU reference implementation in TypeScript.

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Install

```bash
npm install paged-attention-wgsl
```

Requires Node.js >= 20 for the analytical/CPU modules and a WebGPU-capable runtime for `GpuContext`, `PagedKvCache`, and `PagedAttentionPipeline`.

## Quick Start

```typescript
import {
  BlockAllocator,
  SequenceManager,
  ShaderBuilder,
  FragmentationAnalyzer,
} from 'paged-attention-wgsl';

// 1. Allocate a physical block pool (64 blocks, 16 tokens per block)
const allocator = new BlockAllocator(64, 16);
const seqManager = new SequenceManager(allocator);

// 2. Create a sequence and fork it with reference-counted prefix sharing
const prompt = seqManager.createSequence([101, 2045, 1037, 2812, 102]);
const branch = seqManager.forkSequence(prompt.seqId);

console.log(prompt.blockTable, branch.blockTable);

// 3. Generate a WGSL decode kernel
const wgsl = ShaderBuilder.build({
  blockSize: 16,
  headDim: 64,
  isGqa: true,
});

// 4. Compare contiguous vs. paged memory waste analytically
const paged = FragmentationAnalyzer.analyzePaged([128, 256, 512], 16, 16384);
console.log(`Paged waste: ${paged.wastePercentage.toFixed(2)}%`);
```

## Exported API

- **Core**: `BlockAllocator`, `SequenceManager`, and types `CacheConfig`, `PhysicalBlock`, `BlockTable`, `Sequence`, `AttentionMetadata`.
- **Math (CPU reference)**: `naiveScaledDotProductAttention`, `OnlineSoftmaxAccumulator`, `pagedCpuAttentionDecode`, `mapQueryHeadToKvHead`, `generateCausalMaskMatrix`, `isCausalMasked`.
- **Shaders**: `ShaderBuilder.build({ blockSize, headDim, isGqa? })` generating WGSL paged decode and GQA compute shaders.
- **WebGPU Runtime**: `GpuContext`, `PagedKvCache`, `PagedAttentionPipeline`.
- **Analysis**: `FragmentationAnalyzer`, `ThroughputPlanner`, `formatThroughputTable`.

## Development

```bash
npm ci
npm run build   # tsc -> dist/
npm test      # vitest run (7 test suites, 24 tests)
```

## License

Apache-2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

---

### Why this exists (Research Notes)

Naive LLM inference reserves one giant, contiguous block of GPU memory per conversation — like renting an entire empty parking lot because you might buy a bus someday. Most of that VRAM sits wasted while browsers crash out of memory. These notes break down how splitting the KV-cache into fixed-size pages (just like an OS does with RAM) fixes that fragmentation in pure WGSL.

→ [Read the PagedAttention write-up on Lunar Paradox Labs](https://labs.lunarparadox.com/paged-attention-wgsl)  
More write-ups: [labs.lunarparadox.com](https://labs.lunarparadox.com/) · Free browser tools: [products.lunarparadox.com](https://products.lunarparadox.com/)
