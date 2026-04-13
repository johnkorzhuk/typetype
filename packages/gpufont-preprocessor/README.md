# GPU Font Preprocessor

Converts TTF/OTF fonts to GPU-optimized format for Slug algorithm rendering.

## Build & Run

```bash
cargo build --release
cargo run --bin preprocess -- input.ttf -o output.gpufont
```

## What It Does

1. Parses font with ttf-parser
2. Extracts glyph outlines as quadratic Béziers
3. Converts any cubic Béziers to quadratics
4. Computes bands for Slug rendering optimization
5. Serializes to binary .gpufont format

## Output Format

```
Header (32 bytes): magic "GPUF", version, glyph count, metrics
Glyph Table: per-glyph bbox, curve offset/count, advance width
Curve Data: 6 floats per curve (p1, p2, p3)
Cmap: unicode → glyph_id mapping
```

## Files

- `src/curves.rs` - Curve extraction and cubic→quadratic conversion
- `src/bands.rs` - Slug band computation
- `src/processor.rs` - Main processing orchestration
- `src/serialization.rs` - Binary format output
- `src/types.rs` - Data structures
