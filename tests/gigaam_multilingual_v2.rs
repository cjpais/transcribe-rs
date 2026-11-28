mod common;

use std::path::{Path, PathBuf};

use transcribe_rs::onnx::gigaam_multilingual_v2::GigaamMultilingualV2Model;
use transcribe_rs::onnx::Quantization;
use transcribe_rs::{SpeechModel, TranscribeError, TranscribeOptions};

#[test]
fn transcribes_formatted_russian_and_handles_chunk_bounds() {
    env_logger::init();
    let model_dir = std::env::var_os("GIGAAM_MULTILINGUAL_V2_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/gigaam-multilingual-v2"));
    let wav = Path::new("samples/russian.wav");
    if !common::require_paths(&[&model_dir, wav]) {
        return;
    }

    let mut model = GigaamMultilingualV2Model::load(&model_dir, &Quantization::Int8)
        .expect("load INT8 model package");
    let options = TranscribeOptions {
        language: Some("ru".into()),
        ..Default::default()
    };
    let result = model
        .transcribe_file(wav, &options)
        .expect("transcribe Russian sample");
    assert_eq!(result.text, "Проверка связи.");
    assert!(result.segments.is_none());
    assert!(model
        .transcribe(&[0.0; 319], &options)
        .unwrap()
        .text
        .is_empty());
    for samples in [320, 480_000] {
        assert!(model
            .transcribe(&vec![0.0; samples], &options)
            .unwrap()
            .text
            .is_empty());
    }
    assert!(matches!(
        model.transcribe(&vec![0.0; 480_001], &options),
        Err(TranscribeError::Audio(_))
    ));
    let invalid = TranscribeOptions {
        language: Some("ja".into()),
        ..Default::default()
    };
    assert!(matches!(
        model.transcribe(&[], &invalid),
        Err(TranscribeError::Config(_))
    ));
}

#[test]
fn unsupported_precisions_report_a_configuration_error() {
    for precision in [Quantization::FP32, Quantization::FP16, Quantization::Int4] {
        assert!(matches!(
            GigaamMultilingualV2Model::load(Path::new("models/gigaam-multilingual-v2"), &precision),
            Err(TranscribeError::Config(_))
        ));
    }
}
