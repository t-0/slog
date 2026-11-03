//! Audio I/O: WAV files, live playback/capture through cpal, and the
//! resampling needed when the sound device does not run at 48 kHz.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

use crate::modem::SAMPLE_RATE;

// ------------------------------------------------------------------ WAV

/// Read a WAV file of any rate/channel count/format, delivering mono f32 at
/// 48 kHz to `sink` in chunks until the file ends or `sink` returns false.
/// Returns the file's duration in seconds.
pub fn read_wav(path: &Path, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<f32> {
    let mut reader =
        hound::WavReader::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;
    let duration = reader.duration() as f32 / spec.sample_rate as f32;
    let mut resampler = Resampler::new(spec.sample_rate, SAMPLE_RATE);
    let chunk_frames = spec.sample_rate as usize; // one second at a time
    let mut interleaved: Vec<f32> = Vec::with_capacity(chunk_frames * channels);
    let mut total = 0usize;

    // A recording that was cut short (header promising more than is there)
    // is still worth decoding: keep what reads cleanly.
    let mut samples: Box<dyn Iterator<Item = f32>> = match spec.sample_format {
        hound::SampleFormat::Float => Box::new(reader.samples::<f32>().map_while(Result::ok)),
        hound::SampleFormat::Int => {
            let scale = 1.0 / ((1u64 << (spec.bits_per_sample - 1)) as f32);
            Box::new(
                reader
                    .samples::<i32>()
                    .map_while(Result::ok)
                    .map(move |v| v as f32 * scale),
            )
        }
    };
    loop {
        interleaved.clear();
        interleaved.extend(samples.by_ref().take(chunk_frames * channels));
        if interleaved.is_empty() {
            break;
        }
        total += interleaved.len();
        let mono: Vec<f32> = interleaved
            .chunks(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect();
        if !sink(&resampler.process(&mono)) {
            return Ok(duration);
        }
    }
    if total == 0 {
        anyhow::bail!("{} contains no audio samples", path.display());
    }
    sink(&resampler.process(&[0.0; 4]));
    Ok(duration)
}

/// Write mono 48 kHz audio, delivered in chunks, as a 16-bit WAV file.
pub fn write_wav(path: &Path, chunks: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut w = hound::WavWriter::create(path, spec)
        .with_context(|| format!("cannot create {}", path.display()))?;
    for chunk in chunks {
        for &s in &chunk {
            w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
        }
    }
    w.finalize()?;
    Ok(())
}

// ------------------------------------------------------------ resampling

/// Streaming resampler using 4-point cubic (Catmull-Rom) interpolation.
/// Plenty for tones well below Nyquist, which is all the modem uses.
pub struct Resampler {
    step: f64,
    pos: f64,
    hist: Vec<f32>,
    passthrough: bool,
}

impl Resampler {
    pub fn new(from: u32, to: u32) -> Self {
        Self {
            step: from as f64 / to as f64,
            pos: 1.0,
            hist: vec![0.0; 1],
            passthrough: from == to,
        }
    }

    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if self.passthrough {
            return input.to_vec();
        }
        self.hist.extend_from_slice(input);
        let mut out = Vec::with_capacity((input.len() as f64 / self.step) as usize + 2);
        // Need samples at i-1, i, i+1, i+2 where i = floor(pos).
        while (self.pos.floor() as usize) + 2 < self.hist.len() {
            let i = self.pos.floor() as usize;
            let f = (self.pos - i as f64) as f32;
            let (y0, y1, y2, y3) = (
                self.hist[i - 1],
                self.hist[i],
                self.hist[i + 1],
                self.hist[i + 2],
            );
            let a = -0.5 * y0 + 1.5 * y1 - 1.5 * y2 + 0.5 * y3;
            let b = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
            let c = -0.5 * y0 + 0.5 * y2;
            out.push(((a * f + b) * f + c) * f + y1);
            self.pos += self.step;
        }
        // Drop history we can no longer need, keeping one sample before `pos`.
        let keep_from = (self.pos.floor() as usize).saturating_sub(1);
        if keep_from > 0 {
            self.hist.drain(..keep_from);
            self.pos -= keep_from as f64;
        }
        out
    }
}

#[cfg(test)]
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return input.to_vec();
    }
    let mut r = Resampler::new(from, to);
    let mut out = r.process(input);
    // Flush the tail with a few zeros.
    out.extend(r.process(&[0.0; 4]));
    out
}

// -------------------------------------------------------------- playback

/// Play mono 48 kHz audio, delivered in chunks, through the default output
/// device, blocking until playback has finished. Chunks are rendered on
/// demand, so memory stays flat however long the transmission.
pub fn play(chunks: impl Iterator<Item = Vec<f32>>) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| anyhow!("no default audio output device"))?;
    let supported = device
        .default_output_config()
        .context("querying output config")?;
    let config = supported.config();
    let rate = config.sample_rate;
    let channels = config.channels as usize;

    // A few chunks of lookahead between the renderer and the audio callback.
    let (tx, rx) = mpsc::sync_channel::<Vec<f32>>(4);
    let done = Arc::new(AtomicBool::new(false));
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build_output::<f32>(&device, config, channels, rx, done.clone()),
        SampleFormat::I16 => build_output::<i16>(&device, config, channels, rx, done.clone()),
        SampleFormat::U16 => build_output::<u16>(&device, config, channels, rx, done.clone()),
        SampleFormat::I32 => build_output::<i32>(&device, config, channels, rx, done.clone()),
        f => return Err(anyhow!("unsupported output sample format {f:?}")),
    }?;
    stream.play().context("starting playback")?;

    let mut resampler = Resampler::new(SAMPLE_RATE, rate);
    for chunk in chunks {
        let chunk = resampler.process(&chunk);
        if tx.send(chunk).is_err() {
            break;
        }
    }
    let _ = tx.send(resampler.process(&[0.0; 4]));
    drop(tx);
    while !done.load(Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(50));
    }
    // Let the device drain its last buffer.
    std::thread::sleep(Duration::from_millis(300));
    drop(stream);
    Ok(())
}

fn build_output<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    rx: mpsc::Receiver<Vec<f32>>,
    done: Arc<AtomicBool>,
) -> Result<cpal::Stream>
where
    T: SizedSample + FromSample<f32>,
{
    let mut current: Vec<f32> = Vec::new();
    let mut idx = 0usize;
    let stream = device.build_output_stream(
        config,
        move |out: &mut [T], _| {
            for frame in out.chunks_mut(channels) {
                while idx >= current.len() {
                    match rx.try_recv() {
                        Ok(next) => {
                            current = next;
                            idx = 0;
                        }
                        Err(mpsc::TryRecvError::Empty) => {
                            // Renderer is behind: emit silence for now.
                            current = Vec::new();
                            idx = 0;
                            break;
                        }
                        Err(mpsc::TryRecvError::Disconnected) => {
                            done.store(true, Ordering::Relaxed);
                            current = Vec::new();
                            idx = 0;
                            break;
                        }
                    }
                }
                let s = current.get(idx).copied().unwrap_or(0.0);
                idx += 1;
                for ch in frame.iter_mut() {
                    *ch = T::from_sample(s);
                }
            }
        },
        |e| eprintln!("audio output error: {e}"),
        None,
    )?;
    Ok(stream)
}

// --------------------------------------------------------------- capture

/// Capture from the default input device, delivering mono 48 kHz chunks to
/// `sink` until it returns `false` or `stop` is set.
pub fn capture(stop: Arc<AtomicBool>, sink: &mut dyn FnMut(&[f32]) -> bool) -> Result<()> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .ok_or_else(|| anyhow!("no default audio input device (microphone)"))?;
    let supported = device
        .default_input_config()
        .context("querying input config")?;
    let config = supported.config();
    let rate = config.sample_rate;
    let channels = config.channels as usize;
    eprintln!(
        "listening on \"{}\" ({} Hz, {} ch)",
        device
            .description()
            .map(|d| d.name().to_string())
            .unwrap_or_else(|_| "input".into()),
        rate,
        channels
    );

    let (tx, rx) = mpsc::channel::<Vec<f32>>();
    let stream = match supported.sample_format() {
        SampleFormat::F32 => build_input::<f32>(&device, config, channels, tx),
        SampleFormat::I16 => build_input::<i16>(&device, config, channels, tx),
        SampleFormat::U16 => build_input::<u16>(&device, config, channels, tx),
        SampleFormat::I32 => build_input::<i32>(&device, config, channels, tx),
        f => return Err(anyhow!("unsupported input sample format {f:?}")),
    }?;
    stream.play().context("starting capture")?;

    let mut resampler = Resampler::new(rate, SAMPLE_RATE);
    while !stop.load(Ordering::Relaxed) {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(chunk) => {
                let chunk = resampler.process(&chunk);
                if !sink(&chunk) {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(stream);
    Ok(())
}

fn build_input<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    channels: usize,
    tx: mpsc::Sender<Vec<f32>>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _| {
            let mono: Vec<f32> = data
                .chunks(channels)
                .map(|frame| {
                    frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32
                })
                .collect();
            let _ = tx.send(mono);
        },
        |e| eprintln!("audio input error: {e}"),
        None,
    )?;
    Ok(stream)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampler_preserves_tone() {
        let from = 44_100;
        let n = 44_100;
        let f = 3000.0f32;
        let input: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / from as f32).sin())
            .collect();
        let out = resample(&input, from, 48_000);
        assert!((out.len() as i64 - 48_000).abs() < 8, "len {}", out.len());
        // Compare against the ideal 48 kHz tone, skipping the edges.
        let mut err = 0.0f32;
        for (i, &y) in out.iter().enumerate().take(47_000).skip(100) {
            let ideal = (2.0 * std::f32::consts::PI * f * i as f32 / 48_000.0).sin();
            err = err.max((y - ideal).abs());
        }
        assert!(err < 0.05, "max error {err}");
    }

    #[test]
    fn resampler_streaming_matches_oneshot() {
        let input: Vec<f32> = (0..10_000)
            .map(|i| ((i * 7919) % 1000) as f32 / 500.0 - 1.0)
            .collect();
        let oneshot = resample(&input, 48_000, 44_100);
        let mut r = Resampler::new(48_000, 44_100);
        let mut streamed = Vec::new();
        for c in input.chunks(333) {
            streamed.extend(r.process(c));
        }
        streamed.extend(r.process(&[0.0; 4]));
        assert_eq!(oneshot.len(), streamed.len());
        for (a, b) in oneshot.iter().zip(&streamed) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
