//! GPU Font Preprocessor
//!
//! Preprocesses TrueType/OpenType fonts into a GPU-optimized binary format
//! for use with the Slug rendering algorithm.
//!
//! # Architecture
//!
//! ```text
//! Font.ttf/.otf
//!       ↓
//! ┌─────────────────────────────────────────────┐
//! │           ttf-parser                        │
//! │  - Parse font tables                        │
//! │  - Extract glyph outlines via OutlineBuilder│
//! └─────────────────────────────────────────────┘
//!       ↓
//! ┌─────────────────────────────────────────────┐
//! │           Curve Processing                  │
//! │  - Convert cubic Béziers to quadratics     │
//! │  - Compute tight bounding boxes             │
//! └─────────────────────────────────────────────┘
//!       ↓
//! ┌─────────────────────────────────────────────┐
//! │           Slug Optimizations                │
//! │  - Compute horizontal/vertical bands        │
//! │  - Calculate band split locations           │
//! │  - Clip bounding box corners                │
//! └─────────────────────────────────────────────┘
//!       ↓
//! ┌─────────────────────────────────────────────┐
//! │           Serialization                     │
//! │  - Pack into GPU-friendly binary format     │
//! │  - Compress with gzip                       │
//! └─────────────────────────────────────────────┘
//!       ↓
//! Font.gpufont (ready for GPU upload)
//! ```

pub mod curves;
pub mod bands;
pub mod clipping;
pub mod types;
pub mod processor;
pub mod serialization;
pub mod error;
pub mod variation;

#[cfg(feature = "wasm")]
pub mod wasm;

pub use error::{Error, Result};
pub use processor::FontProcessor;
pub use types::*;
