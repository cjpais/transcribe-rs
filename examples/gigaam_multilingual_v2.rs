use std::{io, path::PathBuf, time::Instant};

use transcribe_rs::onnx::gigaam_multilingual_v2::{
    GigaamMultilingualV2Model, GigaamMultilingualV2Params,
};
use transcribe_rs::onnx::Quantization;
use transcribe_rs::SpeechModel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    env_logger::init();
    let mut args = std::env::args_os().skip(1);
    let model_dir = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("models/gigaam-multilingual-v2"));
    let wav = args
        .next()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("samples/russian.wav"));
    let language = args
        .next()
        .map(|value| value.to_string_lossy().into_owned());
    if args.next().is_some() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: gigaam_multilingual_v2 [MODEL_DIR [WAV_FILE [LANGUAGE]]]",
        )
        .into());
    }

    let load_start = Instant::now();
    let mut model = GigaamMultilingualV2Model::load(&model_dir, &Quantization::Int8)?;
    eprintln!("Model loaded in {:.2?}", load_start.elapsed());

    let samples = transcribe_rs::audio::read_wav_samples(&wav)?;
    let audio_seconds = samples.len() as f64 / f64::from(model.capabilities().sample_rate);
    let start = Instant::now();
    let result = model.transcribe_with(&samples, &GigaamMultilingualV2Params { language })?;
    let elapsed = start.elapsed();
    eprintln!(
        "Transcribed {audio_seconds:.2}s in {elapsed:.2?} ({:.2}x real time)",
        audio_seconds / elapsed.as_secs_f64()
    );
    println!("{}", result.text);
    Ok(())
}
