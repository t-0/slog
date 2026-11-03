//! slog — send files between computers as audio, the way 8-bit micros saved
//! programs to cassette tape (only faster, and with error correction).

mod audio;
mod framing;
mod modem;
#[cfg(test)]
mod sim_tests;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Parser, Subcommand, ValueEnum};

use framing::{Accept, Assembler};
use modem::{Decoded, Demodulator, Mode, Modulator, Plan};

#[derive(Parser)]
#[command(name = "slog", version, about = "Send files as 8-bit-tape-style audio")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Clone, Copy, ValueEnum)]
enum ModeArg {
    /// 16 tones, one at a time, 1.5-5.25 kHz. Robust through speakers and
    /// microphones in a room. About 90 bytes/s.
    Room,
    /// 36 tone pairs at once across 1-19 kHz. For a direct audio cable, or
    /// a quiet room at short range. About 800 bytes/s.
    Cable,
}

impl From<ModeArg> for Mode {
    fn from(m: ModeArg) -> Mode {
        match m {
            ModeArg::Room => Mode::Room,
            ModeArg::Cable => Mode::Cable,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// Encode a file as audio and play it (or write it to a WAV file).
    Send {
        /// File to send.
        #[arg(long = "in")]
        input: PathBuf,
        /// Write the audio to this WAV file instead of playing it.
        #[arg(long = "out")]
        output: Option<PathBuf>,
        /// Modulation: room (default) or cable. The receiver detects it.
        #[arg(long, value_enum, default_value_t = ModeArg::Room)]
        mode: ModeArg,
        /// Symbol rate. The receiver detects it.
        #[arg(long, default_value_t = modem::DEFAULT_BAUD)]
        baud: u32,
        /// Send the whole file this many times; the receiver fills in any
        /// blocks it missed from the repeats.
        #[arg(long, default_value_t = 1)]
        repeat: usize,
    },
    /// Decode audio from the microphone (or a WAV file) back into a file.
    Receive {
        /// Decode this WAV file instead of listening on the microphone.
        #[arg(long = "in")]
        input: Option<PathBuf>,
        /// Where to write the received file.
        #[arg(long = "out")]
        output: PathBuf,
        /// Only try this mode (default: detect automatically).
        #[arg(long, value_enum)]
        mode: Option<ModeArg>,
        /// Only try this symbol rate (default: detect automatically).
        #[arg(long)]
        baud: Option<u32>,
    },
}

fn main() {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Send {
            input,
            output,
            mode,
            baud,
            repeat,
        } => send(&input, output.as_deref(), mode.into(), baud, repeat),
        Command::Receive {
            input,
            output,
            mode,
            baud,
        } => receive(input.as_deref(), &output, mode.map(Mode::from), baud),
    };
    if let Err(e) = result {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn send(input: &Path, output: Option<&Path>, mode: Mode, baud: u32, repeat: usize) -> Result<()> {
    let plan = Plan::new(mode, baud).map_err(|e| anyhow!(e))?;
    if repeat == 0 {
        bail!("--repeat must be at least 1");
    }
    let data = std::fs::read(input).with_context(|| format!("cannot read {}", input.display()))?;
    let name = input
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();

    let blocks = framing::blocks_for_file(&data, &name);
    let (f_lo, f_hi) = plan.tone_range();
    let secs = plan.duration_seconds(blocks.len(), repeat);
    eprintln!(
        "{}: {} bytes, {} data blocks{}; {} mode, {} baud, {} tones {}-{} Hz, ~{:.0} B/s; {} of audio",
        name,
        data.len(),
        framing::data_block_count(data.len()),
        if repeat > 1 {
            format!(" x{repeat}")
        } else {
            String::new()
        },
        plan.mode,
        plan.baud,
        plan.nbins,
        f_lo,
        f_hi,
        plan.payload_rate(),
        human_duration(secs)
    );
    let modulator = Modulator::new(plan);
    let chunks = modulator.chunks(&blocks, repeat);

    match output {
        Some(path) => {
            audio::write_wav(path, chunks)?;
            eprintln!("wrote {}", path.display());
        }
        None => {
            eprintln!("playing...");
            audio::play(chunks)?;
            eprintln!("done");
        }
    }
    Ok(())
}

fn human_duration(secs: f32) -> String {
    let s = secs.round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{secs:.1} s")
    }
}

/// Reports blocks as they arrive and assembles the file.
struct Progress {
    asm: Assembler,
    /// Description of the plan whose demodulator is currently delivering.
    source: String,
    /// Set once the first block has arrived and the source been announced.
    announced: bool,
}

impl Progress {
    fn on_block(&mut self, d: Decoded) {
        if !self.announced {
            self.announced = true;
            eprintln!("detected {}", self.source);
        }
        let seq = d.block.seq;
        let is_meta = d.block.is_meta();
        let fix = if d.corrected > 0 {
            format!(", {} bytes corrected", d.corrected)
        } else {
            String::new()
        };
        match self.asm.accept(d.block) {
            Accept::New if is_meta => {
                let m = self.asm.meta().unwrap();
                eprintln!("meta: \"{}\", {} bytes{fix}", m.name, m.total_len);
            }
            Accept::New => {
                let n = self.asm.received_blocks();
                match self.asm.expected_blocks() {
                    // Big transfers: a line every ~2%, plus the last one.
                    Some(total) if total > 50 => {
                        let step = (total as usize / 50).max(1);
                        if n.is_multiple_of(step) || n == total as usize {
                            eprintln!("{n}/{total} blocks ({}%){fix}", n * 100 / total as usize);
                        }
                    }
                    Some(total) => eprintln!("block {seq}/{total} ok ({n} received{fix})"),
                    None => eprintln!("block {seq} ok ({n} received{fix})"),
                }
            }
            Accept::Duplicate => {
                if is_meta {
                    eprintln!("meta (duplicate{fix})");
                }
            }
            Accept::Ignored => eprintln!("block {seq} ignored (unrecognised)"),
        }
    }
}

/// Runs a demodulator per candidate plan until one of them decodes a block,
/// then keeps only that one.
struct Receiver {
    demods: Vec<Demodulator>,
    progress: Progress,
    locked: bool,
}

impl Receiver {
    fn new(plans: Vec<Plan>) -> Self {
        Self {
            demods: plans.into_iter().map(Demodulator::new).collect(),
            progress: Progress {
                asm: Assembler::new(),
                source: String::new(),
                announced: false,
            },
            locked: false,
        }
    }

    fn push(&mut self, chunk: &[f32]) {
        for d in &mut self.demods {
            let p = d.plan();
            self.progress.source = format!("{} mode at {} baud", p.mode, p.baud);
            d.push(chunk, &mut |b| self.progress.on_block(b));
        }
        self.lock_if_detected();
    }

    fn finish(&mut self) {
        for d in &mut self.demods {
            let p = d.plan();
            self.progress.source = format!("{} mode at {} baud", p.mode, p.baud);
            d.finish(&mut |b| self.progress.on_block(b));
        }
        self.lock_if_detected();
    }

    fn lock_if_detected(&mut self) {
        if self.locked {
            return;
        }
        if let Some(i) = self.demods.iter().position(|d| d.stats.blocks_ok > 0) {
            let winner = self.demods.swap_remove(i);
            self.demods = vec![winner];
            self.locked = true;
        }
    }

    fn complete(&self) -> bool {
        self.progress.asm.is_complete()
    }

    fn stats(&self) -> modem::DemodStats {
        let mut s = modem::DemodStats::default();
        for d in &self.demods {
            s.syncs += d.stats.syncs;
            s.blocks_ok += d.stats.blocks_ok;
            s.blocks_failed += d.stats.blocks_failed;
            s.bytes_corrected += d.stats.bytes_corrected;
        }
        s
    }
}

fn receive(
    input: Option<&Path>,
    output: &Path,
    mode: Option<Mode>,
    baud: Option<u32>,
) -> Result<()> {
    let plans: Vec<Plan> = match (mode, baud) {
        (Some(m), Some(b)) => vec![Plan::new(m, b).map_err(|e| anyhow!(e))?],
        (Some(m), None) => Plan::candidates()
            .into_iter()
            .filter(|p| p.mode == m)
            .collect(),
        (None, Some(b)) => {
            let v: Vec<Plan> = [Mode::Room, Mode::Cable]
                .into_iter()
                .filter_map(|m| Plan::new(m, b).ok())
                .collect();
            if v.is_empty() {
                bail!("{b} baud is not valid in any mode");
            }
            v
        }
        (None, None) => Plan::candidates(),
    };
    let mut rx = Receiver::new(plans);

    match input {
        Some(path) => {
            eprintln!("decoding {}", path.display());
            let secs = audio::read_wav(path, &mut |chunk| {
                rx.push(chunk);
                !rx.complete()
            })?;
            eprintln!("({} of audio)", human_duration(secs));
            rx.finish();
        }
        None => {
            let stop = Arc::new(AtomicBool::new(false));
            {
                let stop = stop.clone();
                ctrlc::set_handler(move || stop.store(true, Ordering::Relaxed))
                    .context("installing Ctrl-C handler")?;
            }
            eprintln!("waiting for transmission (Ctrl-C to stop)...");
            audio::capture(stop, &mut |chunk| {
                rx.push(chunk);
                !rx.complete()
            })?;
            rx.finish();
        }
    }

    let st = rx.stats();
    eprintln!(
        "syncs: {}, blocks ok: {}, failed: {}, FEC bytes corrected: {}",
        st.syncs, st.blocks_ok, st.blocks_failed, st.bytes_corrected
    );

    let asm = &rx.progress.asm;
    match asm.assemble() {
        Ok(data) => {
            std::fs::write(output, &data)
                .with_context(|| format!("cannot write {}", output.display()))?;
            eprintln!("received {} bytes -> {}", data.len(), output.display());
            if asm.meta().is_none() {
                eprintln!("note: metadata block was never received; whole-file CRC not verified");
            }
            Ok(())
        }
        Err(e) => {
            let partial = asm.assemble_partial();
            let missing = asm.missing();
            if partial.is_empty() {
                bail!("nothing received ({e})");
            }
            let partial_path = PathBuf::from(format!("{}.partial", output.display()));
            std::fs::write(&partial_path, &partial)
                .with_context(|| format!("cannot write {}", partial_path.display()))?;
            let detail = if missing.is_empty() {
                String::new()
            } else {
                format!(" (missing blocks: {})", summarise(&missing))
            };
            bail!(
                "transfer incomplete: {e}{detail}; wrote what arrived to {} with gaps zero-filled",
                partial_path.display()
            )
        }
    }
}

fn summarise(seqs: &[u32]) -> String {
    // Collapse runs: 3,4,5,9 -> "3-5, 9"
    let mut parts = Vec::new();
    let mut i = 0;
    while i < seqs.len() {
        let start = seqs[i];
        let mut end = start;
        while i + 1 < seqs.len() && seqs[i + 1] == end + 1 {
            i += 1;
            end = seqs[i];
        }
        parts.push(if start == end {
            start.to_string()
        } else {
            format!("{start}-{end}")
        });
        i += 1;
        if parts.len() > 20 {
            parts.push("...".into());
            break;
        }
    }
    parts.join(", ")
}
