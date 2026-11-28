use std::{io, path::Path};

use transcribe_rs::onnx::gigaam_multilingual_v2::GigaamMultilingualV2Model;
use transcribe_rs::{SpeechModel, TranscribeOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let model_dir = args.next();
    let wav = args.next();
    let language = args
        .next()
        .map(|value| value.to_string_lossy().into_owned());
    let (Some(model_dir), Some(wav), None) = (model_dir, wav, args.next()) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Usage: gigaam_multilingual_v2 MODEL_DIR WAV_FILE [LANGUAGE]",
        )
        .into());
    };
    let mut model = GigaamMultilingualV2Model::load(Path::new(&model_dir))?;
    let options = TranscribeOptions {
        language,
        ..Default::default()
    };
    let result = model.transcribe_file(Path::new(&wav), &options)?;
    println!("{}", result.text);
    Ok(())
}
