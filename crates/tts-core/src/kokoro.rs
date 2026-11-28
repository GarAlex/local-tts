use crate::{
    Audio, Language, SynthesisRequest, Synthesizer, TimedAudio, TimedSynthesizer, english::English,
};
use ndarray::Array2;
use ort::{session::Session, value::Tensor};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, path::Path, sync::OnceLock};

#[derive(Debug)]
pub struct Error(pub String);
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

/// Published ONNX variants. Quantization covers selected operations, not every tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    F32,
    Q8,
    Q4,
}
impl Variant {
    pub const ALL: [Self; 3] = [Self::F32, Self::Q8, Self::Q4];
    pub fn id(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "FP32",
            Self::Q8 => "Q8",
            Self::Q4 => "Q4 (mixed FP32)",
        }
    }
    pub fn folder(self) -> &'static str {
        match self {
            Self::F32 => "kokoro-en",
            Self::Q8 => "kokoro-en-q8",
            Self::Q4 => "kokoro-en-q4",
        }
    }
    fn from_digest(digest: &str) -> Result<Self, String> {
        static VARIANTS: OnceLock<serde_json::Value> = OnceLock::new();
        let variants = VARIANTS.get_or_init(|| {
            serde_json::from_str(include_str!("../../../assets/kokoro-variants.json"))
                .expect("bundled Kokoro variant pins are valid")
        });
        Self::ALL
            .into_iter()
            .find(|variant| variants[variant.id()]["sha256"].as_str() == Some(digest))
            .ok_or_else(|| "checksum mismatch for model.onnx; unsupported Kokoro variant".into())
    }
}

/// The encoder's per-token durations (frames, after Round and Clip ≥ 1),
/// before they are expanded: the same name in the F32, Q8 and Q4 exports.
pub const DURATIONS_TENSOR: &str = "/encoder/Clip_output_0";

/// Samples per predicted duration unit at 24 kHz: hexgrad's pipeline
/// doubles the predictor's durations and the decoder upsamples by 300.
/// Pinned by the `durations_sum_to_samples` test, not assumed: timing uses
/// the exact ratio of each chunk's samples to its frames.
pub const SAMPLES_PER_FRAME: f64 = 600.0;

/// The voice every Kokoro package has; the others are optional files.
pub const DEFAULT_VOICE: &str = "af_heart";

/// One pinned English voice style (`<name>.bin` in a package folder).
#[derive(Clone, Debug)]
pub struct KokoroVoice {
    pub name: String,
    /// `us` or `gb`. The text frontend is American for both.
    pub accent: String,
    pub gender: String,
    /// Upstream's own listening grade, A best.
    pub grade: String,
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
}

/// Every pinned English voice, the default first, then by grade order of
/// the upstream list.
pub fn voices() -> Vec<KokoroVoice> {
    static VOICES: OnceLock<Vec<KokoroVoice>> = OnceLock::new();
    VOICES
        .get_or_init(|| {
            let doc: serde_json::Value =
                serde_json::from_str(include_str!("../../../assets/kokoro-voices.json"))
                    .expect("bundled Kokoro voice pins are valid");
            let mut voices: Vec<KokoroVoice> = doc["voices"]
                .as_object()
                .expect("voices object")
                .iter()
                .map(|(name, v)| KokoroVoice {
                    name: name.clone(),
                    accent: v["accent"].as_str().unwrap_or_default().into(),
                    gender: v["gender"].as_str().unwrap_or_default().into(),
                    grade: v["grade"].as_str().unwrap_or_default().into(),
                    url: v["url"].as_str().unwrap_or_default().into(),
                    sha256: v["sha256"].as_str().unwrap_or_default().into(),
                    bytes: v["bytes"].as_u64().unwrap_or_default(),
                })
                .collect();
            voices.sort_by_key(|v| (v.name != DEFAULT_VOICE, v.accent != "us", v.name.clone()));
            voices
        })
        .clone()
}

fn parse_style(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if !bytes.len().is_multiple_of(256 * 4) || bytes.len() < 256 * 4 {
        return Err("invalid voice style data".into());
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect())
}

pub struct Kokoro {
    variant: Variant,
    session: Session,
    vocab: HashMap<char, i64>,
    styles: HashMap<String, Vec<f32>>,
    frontend: English,
}

impl Kokoro {
    pub fn load(root: &Path) -> Result<Self, Error> {
        Self::load_with(root, true)
    }

    /// The model exactly as the file holds it, with no durations output —
    /// the 0.6 session, for the test that holds the timed session's audio
    /// to it. Timing fails on an engine loaded this way.
    #[doc(hidden)]
    pub fn load_unpatched(root: &Path) -> Result<Self, Error> {
        Self::load_with(root, false)
    }

    fn load_with(root: &Path, patch: bool) -> Result<Self, Error> {
        let load = || -> Result<Self, Box<dyn std::error::Error>> {
            let assets: serde_json::Value =
                serde_json::from_str(include_str!("../../../assets/english-assets.json"))?;
            let read_verified = |name: &str, expected: &str| -> Result<Vec<u8>, std::io::Error> {
                let bytes =
                    crate::integrity::read_bounded(root, name).map_err(std::io::Error::other)?;
                let digest = format!("{:x}", Sha256::digest(&bytes));
                if digest != expected.to_lowercase() {
                    return Err(std::io::Error::other(format!(
                        "checksum mismatch for {name}"
                    )));
                }
                Ok(bytes)
            };
            // Read model.onnx once, verify its pinned digest in memory, then
            // expose durations if requested and drop the unpatched buffer before
            // ORT copies the graph into its session.
            let raw_model = crate::integrity::read_bounded(root, "model.onnx")
                .map_err(std::io::Error::other)?;
            let variant = Variant::from_digest(&format!("{:x}", Sha256::digest(&raw_model)))
                .map_err(std::io::Error::other)?;
            let tokenizer_bytes = read_verified(
                "tokenizer.json",
                assets["tokenizer.json"]["sha256"]
                    .as_str()
                    .ok_or("missing pinned checksum")?,
            )?;
            let default_style_bytes = read_verified(
                "af_heart.bin",
                assets["af_heart.bin"]["sha256"]
                    .as_str()
                    .ok_or("missing pinned checksum")?,
            )?;
            let config: serde_json::Value = serde_json::from_slice(&tokenizer_bytes)?;
            let mut vocab = HashMap::new();
            for (key, id) in config["model"]["vocab"]
                .as_object()
                .ok_or("missing vocab")?
            {
                let mut chars = key.chars();
                let c = chars.next().ok_or("empty vocab entry")?;
                if chars.next().is_some() {
                    return Err("non-character vocab entry".into());
                }
                vocab.insert(c, id.as_i64().ok_or("invalid token id")?);
            }
            let mut styles = HashMap::new();
            styles.insert(
                DEFAULT_VOICE.to_string(),
                parse_style(&default_style_bytes).map_err(std::io::Error::other)?,
            );
            // Further voices are optional; one that is present must match
            // its pin, so a tampered or truncated file never loads.
            for voice in voices().into_iter().filter(|v| v.name != DEFAULT_VOICE) {
                let file = format!("{}.bin", voice.name);
                if !root.join(&file).is_file() {
                    continue;
                }
                let bytes = read_verified(&file, &voice.sha256)?;
                styles.insert(
                    voice.name.clone(),
                    parse_style(&bytes).map_err(std::io::Error::other)?,
                );
            }
            // The pinned file's bytes, with the encoder's per-token
            // durations exposed as an extra output — in memory only, after
            // the checksum: the file and its pin never change.
            let model = if patch {
                let patched = crate::onnx_output::expose(
                    &raw_model,
                    DURATIONS_TENSOR,
                    "durations",
                    crate::onnx_output::ElemType::Float,
                )
                .map_err(std::io::Error::other)?;
                drop(raw_model);
                patched
            } else {
                raw_model
            };
            Ok(Self {
                variant,
                session: Session::builder()?
                    .with_intra_threads(2)?
                    .commit_from_memory(&model)?,
                vocab,
                styles,
                frontend: English::load(&root.join("cmudict.dict"))
                    .map_err(std::io::Error::other)?,
            })
        };
        load().map_err(|e| Error(e.to_string()))
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// The voices this package has installed, the default first.
    pub fn speakers(&self) -> Vec<String> {
        voices()
            .into_iter()
            .map(|v| v.name)
            .filter(|name| self.styles.contains_key(name))
            .collect()
    }

    pub fn phonemize(&self, text: &str) -> Result<String, Error> {
        self.frontend.phonemize_american(text).map_err(Error)
    }

    fn unknown_speaker(&self, speaker: &str) -> Error {
        if voices().iter().any(|v| v.name == speaker) {
            Error(format!(
                "Kokoro voice {speaker} is not installed in this package; reinstall it to add every pinned voice"
            ))
        } else {
            Error(format!(
                "unknown Kokoro voice {speaker}; installed: {}",
                self.speakers().join(", ")
            ))
        }
    }

    /// Guess words the dictionary lacks; see [`English::set_fallback`].
    pub fn set_fallback(&mut self, enabled: bool) -> Result<(), Error> {
        self.frontend.set_fallback(enabled).map_err(Error)
    }

    /// What the fallback guessed since the last call.
    pub fn take_guesses(&self) -> Vec<crate::english::Guess> {
        self.frontend.take_guesses()
    }

    /// Adds CMU-format user pronunciations; see [`English::add_lexicon`].
    pub fn add_lexicon(&mut self, path: &Path) -> Result<usize, Error> {
        self.frontend.add_lexicon(path).map_err(Error)
    }

    /// Phonemes in the default voice.
    pub fn synthesize_phonemes(
        &mut self,
        phonemes: &str,
        duration_scale: f32,
    ) -> Result<Audio, Error> {
        self.synthesize_phonemes_as(DEFAULT_VOICE, phonemes, duration_scale)
    }

    pub fn synthesize_phonemes_as(
        &mut self,
        speaker: &str,
        phonemes: &str,
        duration_scale: f32,
    ) -> Result<Audio, Error> {
        self.synthesize_phonemes_timed_as(speaker, phonemes, duration_scale)
            .map(|(audio, _)| audio)
    }

    /// [`Self::synthesize_phonemes_as`] and each token's duration in frames
    /// — the padding tokens at both ends included — from the same run.
    pub fn synthesize_phonemes_timed_as(
        &mut self,
        speaker: &str,
        phonemes: &str,
        duration_scale: f32,
    ) -> Result<(Audio, Vec<i64>), Error> {
        if !duration_scale.is_finite() || !(0.5..=2.0).contains(&duration_scale) {
            return Err(Error("duration scale must be 0.5–2.0".into()));
        }
        let tokens: Vec<i64> = phonemes
            .chars()
            .map(|c| {
                self.vocab
                    .get(&c)
                    .copied()
                    .ok_or_else(|| Error(format!("unsupported phoneme '{c}'")))
            })
            .collect::<Result<_, _>>()?;
        if tokens.is_empty() || tokens.len() > 510 {
            return Err(Error(
                "phoneme input must contain 1–510 characters; shorten the sentence".into(),
            ));
        }
        let row = tokens.len() - 1;
        let style = self
            .styles
            .get(speaker)
            .ok_or_else(|| self.unknown_speaker(speaker))?
            .get(row * 256..(row + 1) * 256)
            .ok_or_else(|| Error("voice style row unavailable".into()))?
            .to_vec();
        let mut padded = vec![0];
        padded.extend(tokens);
        padded.push(0);
        // The model is deterministic here, but on some hosts (an emulated x86
        // container, for one) a run occasionally yields NaN samples that the
        // same input does not reproduce; another run of the same chunk recovers.
        const ATTEMPTS: usize = 3;
        type Run = Result<Option<(Audio, Vec<i64>)>, Box<dyn std::error::Error>>;
        let mut run = || -> Run {
            let outputs = self.session.run(ort::inputs![
                "input_ids" => Tensor::from_array(Array2::from_shape_vec((1, padded.len()), padded.clone())?)?,
                "style" => Tensor::from_array(Array2::from_shape_vec((1, 256), style.clone())?)?,
                "speed" => Tensor::from_array(([1usize], vec![1.0 / duration_scale]))?
            ])?;
            let (_, samples) = outputs["waveform"].try_extract_tensor::<f32>()?;
            // A broken int8 kernel (an AVX-512/AMX x86 CPU, issue
            // GarAlex/promoshot#31) can also answer finite samples of 1e15,
            // which would encode as full-scale noise: refused the same way.
            if samples.is_empty() || samples.iter().any(|s| !s.is_finite() || s.abs() > 4.0) {
                return Ok(None);
            }
            let durations: Vec<f32> = match outputs.get("durations") {
                Some(value) => value.try_extract_tensor::<f32>()?.1.to_vec(),
                None => Vec::new(),
            };
            if durations.iter().any(|d| !d.is_finite()) {
                return Ok(None);
            }
            Ok(Some((
                Audio {
                    sample_rate: 24000,
                    samples: samples.to_vec(),
                },
                durations.iter().map(|d| d.round() as i64).collect(),
            )))
        };
        for _ in 0..ATTEMPTS {
            if let Some(audio) = run().map_err(|e| Error(e.to_string()))? {
                return Ok(audio);
            }
        }
        Err(Error(format!(
            "model produced invalid audio {ATTEMPTS} times in a row for this chunk"
        )))
    }
}

impl TimedSynthesizer for Kokoro {
    fn synthesize_timed(&mut self, request: &SynthesisRequest<'_>) -> Result<TimedAudio, Error> {
        self.synthesize_timed_cancellable(request, &std::sync::atomic::AtomicBool::new(false))
    }
}

impl Kokoro {
    /// Timed synthesis observing cancellation before and after each model chunk.
    pub fn synthesize_timed_cancellable(
        &mut self,
        request: &SynthesisRequest<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<TimedAudio, Error> {
        crate::paragraph::check_cancel(cancel).map_err(Error)?;
        if request.language != Language::En {
            return Err(Error("Kokoro packages support English only".into()));
        }
        if !self.styles.contains_key(request.speaker) {
            return Err(self.unknown_speaker(request.speaker));
        }
        if request.text.chars().count() > 10000 {
            return Err(Error("text exceeds 10000 characters".into()));
        }
        let (phonemes, spans) = self
            .frontend
            .phonemize_american_spans(request.text)
            .map_err(Error)?;
        let chunks = crate::paragraph::chunks_with_offsets(&phonemes, 510).map_err(Error)?;
        let mut output: Option<Audio> = None;
        let mut words: Vec<(usize, crate::SpokenWord)> = Vec::new();
        let mut frame_seconds = SAMPLES_PER_FRAME / 24000.0;
        for (chunk, offset) in &chunks {
            crate::paragraph::check_cancel(cancel).map_err(Error)?;
            let (audio, durations) =
                self.synthesize_phonemes_timed_as(request.speaker, chunk, request.duration_scale)?;
            crate::paragraph::check_cancel(cancel).map_err(Error)?;
            let frames: i64 = durations.iter().map(|d| (*d).max(0)).sum();
            if frames <= 0 {
                return Err(Error(
                    "this Kokoro session reports no durations (loaded unpatched)".into(),
                ));
            }
            // Exact: the chunk's samples over its frames (600 on every export).
            let unit = audio.samples.len() as f64 / frames as f64;
            frame_seconds = unit / 24000.0;
            let start_samples = output.as_ref().map_or(0, |a| {
                a.samples.len() + crate::paragraph::gap_samples(a.sample_rate)
            });
            let in_chunk = chunk_tokens(chunk, *offset, &spans, 1);
            words.extend(crate::words_from_durations(
                &in_chunk,
                &durations,
                frame_seconds,
                start_samples as f64 / 24000.0,
                audio.samples.len() as f64 / 24000.0,
            ));
            crate::paragraph::append(&mut output, audio).map_err(Error)?;
        }
        crate::paragraph::check_cancel(cancel).map_err(Error)?;
        Ok(TimedAudio {
            audio: output.ok_or_else(|| Error("enter text".into()))?,
            words: crate::merge_split_words(words),
            frame_seconds,
        })
    }
}

/// The words of `spans` (byte ranges in the whole phoneme string) that fall
/// in the chunk starting at byte `offset`, as token index ranges: the
/// chunk's `k`th character is token `k + lead` (the leading pad tokens).
pub(crate) fn chunk_tokens(
    chunk: &str,
    offset: usize,
    spans: &[crate::english::PhonemeWord],
    lead: usize,
) -> Vec<(usize, String, std::ops::Range<usize>)> {
    let end = offset + chunk.len();
    let char_at = |byte: usize| chunk[..byte.min(chunk.len())].chars().count();
    spans
        .iter()
        .enumerate()
        .filter(|(_, w)| w.range.start < end && w.range.end > offset)
        .map(|(index, w)| {
            let a = w.range.start.max(offset) - offset;
            let b = w.range.end.min(end) - offset;
            (
                index,
                w.spoken.clone(),
                char_at(a) + lead..char_at(b) + lead,
            )
        })
        .collect()
}

impl Synthesizer for Kokoro {
    type Error = Error;
    fn synthesize(&mut self, request: &SynthesisRequest<'_>) -> Result<Audio, Error> {
        self.synthesize_cancellable(request, &std::sync::atomic::AtomicBool::new(false))
    }
}
impl Kokoro {
    /// Observe cancellation before and after each model invocation. Partial audio is discarded.
    pub fn synthesize_cancellable(
        &mut self,
        request: &SynthesisRequest<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<Audio, Error> {
        crate::paragraph::check_cancel(cancel).map_err(Error)?;
        if request.language != Language::En {
            return Err(Error("Kokoro packages support English only".into()));
        }
        if !self.styles.contains_key(request.speaker) {
            return Err(self.unknown_speaker(request.speaker));
        }
        if request.text.chars().count() > 10000 {
            return Err(Error("text exceeds 10000 characters".into()));
        }
        let phonemes = self.phonemize(request.text)?;
        let chunks = crate::paragraph::chunks(&phonemes, 510).map_err(Error)?;
        let mut output = None;
        for chunk in chunks {
            crate::paragraph::check_cancel(cancel).map_err(Error)?;
            crate::paragraph::append(
                &mut output,
                self.synthesize_phonemes_as(request.speaker, &chunk, request.duration_scale)?,
            )
            .map_err(Error)?;
        }
        crate::paragraph::check_cancel(cancel).map_err(Error)?;
        output.ok_or_else(|| Error("enter text".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_pinned_variants_are_recognized() {
        let variants: serde_json::Value =
            serde_json::from_str(include_str!("../../../assets/kokoro-variants.json")).unwrap();
        for variant in Variant::ALL {
            assert_eq!(
                Variant::from_digest(variants[variant.id()]["sha256"].as_str().unwrap()).unwrap(),
                variant
            );
        }
        assert!(Variant::from_digest(&"0".repeat(64)).is_err());
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("model.onnx"),
            b"unsupported or damaged model",
        )
        .unwrap();
        assert!(
            Kokoro::load(root.path())
                .err()
                .unwrap()
                .to_string()
                .contains("checksum mismatch")
        );
    }
}
