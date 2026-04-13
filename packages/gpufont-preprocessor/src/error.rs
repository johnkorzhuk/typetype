//! Error types for the GPU font preprocessor

use thiserror::Error;

#[derive(Error, Debug)]
pub enum Error {
    #[error("Failed to parse font: {0}")]
    FontParse(String),

    #[error("Invalid font data: {0}")]
    InvalidFont(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serialization(String),

    #[error("HTTP error: {0}")]
    Http(String),

    #[error("Storage error: {0}")]
    Storage(String),
}

pub type Result<T> = std::result::Result<T, Error>;
