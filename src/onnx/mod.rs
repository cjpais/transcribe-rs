//! ONNX-based speech recognition engines.
//!
//! Each model is available as a top-level module (e.g. `onnx::sense_voice::SenseVoiceModel`)
//! and implements the `SpeechModel` trait for a unified transcription API.

pub mod session;

/// Preferred precision for ONNX model loading.
///
/// This selects which model file variant to load. If the requested
/// variant is not found on disk, falls back to FP32 with a warning.
/// ONNX quantization is baked into the model file — this enum controls
/// file selection, not runtime behavior.
#[derive(Debug, Clone, Default, PartialEq)]
pub enum Quantization {
    #[default]
    FP32,
    FP16,
    Int8,
    Int4,
}

pub mod canary;
pub mod cohere;
pub mod gigaam;
pub mod gigaam_multilingual_v2;
pub mod moonshine;
pub mod paraformer;
pub mod parakeet;
pub mod sense_voice;
pub mod zipformer_ctc;
pub mod zipformer_transducer;
