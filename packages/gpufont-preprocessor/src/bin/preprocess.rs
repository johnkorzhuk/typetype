//! Simple CLI to preprocess a font file
//!
//! Usage: preprocess input.ttf -o output.gpufont

use clap::Parser;
use gpufont_preprocessor::{FontProcessor, serialization::serialize_gpufont};
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "preprocess")]
#[command(about = "Convert a font to GPU-optimized format")]
struct Args {
    /// Input font file (TTF/OTF)
    input: PathBuf,

    /// Output file
    #[arg(short, long)]
    output: PathBuf,
}

fn main() {
    tracing_subscriber::fmt::init();

    let args = Args::parse();

    println!("Reading: {}", args.input.display());
    let font_data = std::fs::read(&args.input).expect("Failed to read input file");

    println!("Processing...");
    let processor = FontProcessor::default();
    let (processed, stats) = processor.process(&font_data).expect("Failed to process font");

    println!("  Family: {}", processed.metadata.family);
    println!("  Glyphs: {}", stats.total_glyphs);
    println!("  Curves: {}", stats.total_curves);
    println!("  Time: {}ms", stats.processing_time_ms);

    println!("Serializing...");
    let output_data = serialize_gpufont(&processed).expect("Failed to serialize");

    println!("Writing: {}", args.output.display());
    std::fs::write(&args.output, &output_data).expect("Failed to write output");

    println!("Done! Output size: {} bytes", output_data.len());
}
