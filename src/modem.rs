//! Audio modem: multi-tone frequency shift keying, a descendant of the
//! two-tone cassette formats of 8-bit computers, adapted for the open air.
//!
//! Two modes share one machinery:
//!
//! * **Room** (default): 16 tones, one sounding per symbol, 4 bits per
//!   symbol. At the default 250 baud the symbol is 4 ms and the tones run
//!   1.5-5.25 kHz, which laptop speakers and microphones all reproduce well.
//!   Symbols of several milliseconds are the key to working in a room: early
//!   reflections (1-3 ms) mostly land inside the symbol that produced them,
//!   instead of smearing into the next one.
//! * **Cable**: the band 1-19 kHz is split into pairs of adjacent tones
//!   ("lanes"); every lane sounds one of its two tones each symbol, carrying
//!   one bit. 36 lanes at 250 baud give 36 bits per symbol. Comparing the two
//!   tones of a lane needs no level reference, so the uneven frequency
//!   response of a real channel does not matter, but the per-tone power is
//!   low and the band is wide, so it wants a direct connection or a quiet
//!   room.
//!
//! In both modes:
//!
//! * Internal sample rate is 48 kHz. One symbol is `T = 48000 / baud` samples.
//!   Tones are spaced `baud` Hz apart, so each is a whole number of cycles per
//!   symbol (phase continuous, mutually orthogonal over a symbol).
//! * Every frame is preceded by a 16-symbol preamble and a 16-symbol sync
//!   word, so the receiver resyncs on every frame and a glitch costs at most
//!   one frame. A frame carries one codeword (room) or eight (cable).
//! * Detection is non-coherent: energy at each tone over a sliding
//!   one-symbol window. Insensitive to phase and level.

use crate::framing::{self, Block, CODEWORD_LEN};
use std::f32::consts::PI;

pub const SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_BAUD: u32 = 250;
pub const PREAMBLE_SYMBOLS: usize = 16;
pub const SYNC_SYMBOLS: usize = 16;
/// Room-mode sync word: 16 tone indices with no obvious structure.
const ROOM_SYNC: [u8; SYNC_SYMBOLS] = [1, 10, 12, 15, 2, 7, 13, 4, 9, 0, 14, 5, 11, 8, 3, 6];
/// Trailing preamble symbols included in the sync correlation.
const PATTERN_PREAMBLE: usize = 8;
const PATTERN_LEN: usize = PATTERN_PREAMBLE + SYNC_SYMBOLS;
const ROOM_TONES: usize = 16;
const CABLE_LOW_HZ: u32 = 1_000;
const CABLE_HIGH_HZ: u32 = 19_000;
const CABLE_CODEWORDS_PER_FRAME: usize = 8;

const SYNC_THRESHOLD: f32 = 0.5;
const LEADER_SECONDS: f32 = 1.0;
const TRAILER_SECONDS: f32 = 0.25;
const SILENCE_SECONDS: f32 = 0.15;
/// Maximum per-tone gain correction in room mode (as an energy ratio, ~5 dB)
/// relative to the median tone. Limits the damage a burst of noise landing
/// on the preamble can do to the channel estimate.
const MAX_CORRECTION: f32 = 3.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Room,
    Cable,
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Mode::Room => "room",
            Mode::Cable => "cable",
        })
    }
}

/// Everything both ends must agree on: mode, symbol rate, tone layout and
/// frame geometry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub mode: Mode,
    pub baud: u32,
    /// Samples per symbol.
    pub t: usize,
    /// Cycles per symbol of the lowest tone (tone j has `base + j` cycles).
    base: usize,
    /// Number of tones.
    pub nbins: usize,
    /// Cable mode: number of tone pairs. Room mode: 1.
    pub lanes: usize,
    pub bits_per_symbol: usize,
    pub codewords_per_frame: usize,
    /// Data symbols per frame (after preamble and sync).
    pub data_symbols: usize,
}

impl Plan {
    pub fn new(mode: Mode, baud: u32) -> Result<Plan, String> {
        if baud == 0 || !SAMPLE_RATE.is_multiple_of(baud) {
            return Err(format!(
                "baud must divide {SAMPLE_RATE} (e.g. 125, 200, 250, 400, 500)"
            ));
        }
        let t = (SAMPLE_RATE / baud) as usize;
        match mode {
            Mode::Room => {
                if !(100..=500).contains(&baud) {
                    return Err("room mode baud must be between 100 and 500".into());
                }
                // Centre the 16-tone band near 3.5 kHz whatever the rate.
                let base = ((3500.0 / baud as f32).round() as usize)
                    .saturating_sub(ROOM_TONES / 2)
                    .max(2);
                Ok(Plan {
                    mode,
                    baud,
                    t,
                    base,
                    nbins: ROOM_TONES,
                    lanes: 1,
                    bits_per_symbol: 4,
                    codewords_per_frame: 1,
                    data_symbols: CODEWORD_LEN * 2,
                })
            }
            Mode::Cable => {
                if !(200..=1000).contains(&baud) {
                    return Err("cable mode baud must be between 200 and 1000".into());
                }
                let base = CABLE_LOW_HZ.div_ceil(baud) as usize;
                let top = (CABLE_HIGH_HZ / baud) as usize;
                let lanes = (top + 1 - base) / 2;
                let bits = CABLE_CODEWORDS_PER_FRAME * CODEWORD_LEN * 8;
                Ok(Plan {
                    mode,
                    baud,
                    t,
                    base,
                    nbins: 2 * lanes,
                    lanes,
                    bits_per_symbol: lanes,
                    codewords_per_frame: CABLE_CODEWORDS_PER_FRAME,
                    data_symbols: bits.div_ceil(lanes),
                })
            }
        }
    }

    /// Plans the receiver tries when told nothing.
    pub fn candidates() -> Vec<Plan> {
        let mut v = Vec::new();
        for baud in [125, 250, 500] {
            v.push(Plan::new(Mode::Room, baud).unwrap());
        }
        for baud in [250, 500] {
            v.push(Plan::new(Mode::Cable, baud).unwrap());
        }
        v
    }

    pub fn frame_symbols(&self) -> usize {
        PREAMBLE_SYMBOLS + SYNC_SYMBOLS + self.data_symbols
    }

    pub fn frame_seconds(&self) -> f32 {
        (self.frame_symbols() * self.t) as f32 / SAMPLE_RATE as f32
    }

    /// Lowest and highest tone frequencies in Hz.
    pub fn tone_range(&self) -> (u32, u32) {
        let b = self.base as u32;
        (b * self.baud, (b + self.nbins as u32 - 1) * self.baud)
    }

    /// Approximate payload throughput in bytes per second.
    pub fn payload_rate(&self) -> f32 {
        (self.codewords_per_frame * framing::PAYLOAD_LEN) as f32 / self.frame_seconds()
    }

    /// Number of frames needed to carry `n_blocks` blocks.
    pub fn frames_for(&self, n_blocks: usize) -> usize {
        n_blocks.div_ceil(self.codewords_per_frame)
    }

    /// Seconds of audio for a transmission of `n_blocks` blocks sent `repeat` times.
    pub fn duration_seconds(&self, n_blocks: usize, repeat: usize) -> f32 {
        LEADER_SECONDS
            + self.frames_for(n_blocks) as f32 * repeat as f32 * self.frame_seconds()
            + TRAILER_SECONDS
            + SILENCE_SECONDS
    }

    /// Per-tone amplitude: a single tone can be loud; many simultaneous tones
    /// must leave headroom for their peaks adding up.
    fn amplitude(&self) -> f32 {
        match self.mode {
            Mode::Room => 0.8,
            Mode::Cable => 0.2 / (self.lanes as f32 / 2.0).sqrt(),
        }
    }

    /// Fixed phase offset per tone. Spreading the phases keeps the crest
    /// factor down when many tones sound at once (Schroeder phases).
    fn phase(&self, bin: usize) -> f32 {
        match self.mode {
            Mode::Room => 0.0,
            Mode::Cable => PI * (bin * bin) as f32 / self.nbins as f32,
        }
    }

    /// Tones sounding during preamble symbol `k` (0..16).
    fn preamble_bins(&self, k: usize) -> Vec<usize> {
        match self.mode {
            Mode::Room => vec![k % ROOM_TONES],
            // Checkerboard: every tone toggles every symbol, good for timing.
            Mode::Cable => (0..self.lanes).map(|l| 2 * l + ((k + l) & 1)).collect(),
        }
    }

    /// Tones sounding during sync symbol `k` (0..16).
    fn sync_bins(&self, k: usize) -> Vec<usize> {
        match self.mode {
            Mode::Room => vec![ROOM_SYNC[k] as usize],
            Mode::Cable => (0..self.lanes)
                .map(|l| 2 * l + (hash(k as u64 * 131 + l as u64 + 7) & 1) as usize)
                .collect(),
        }
    }

    /// Tones sounding during pattern symbol `k`: the last `PATTERN_PREAMBLE`
    /// preamble symbols followed by the sync word.
    fn pattern_bins(&self, k: usize) -> Vec<usize> {
        if k < PATTERN_PREAMBLE {
            self.preamble_bins(PREAMBLE_SYMBOLS - PATTERN_PREAMBLE + k)
        } else {
            self.sync_bins(k - PATTERN_PREAMBLE)
        }
    }

    /// Tones sounding for one data symbol given its bits (MSB first).
    fn data_bins(&self, bits: &[bool]) -> Vec<usize> {
        match self.mode {
            Mode::Room => {
                let v = bits.iter().fold(0usize, |acc, &b| (acc << 1) | b as usize);
                vec![v]
            }
            Mode::Cable => bits
                .iter()
                .enumerate()
                .map(|(l, &b)| 2 * l + b as usize)
                .collect(),
        }
    }

    /// The symbols (each a list of sounding tones) of one on-air frame:
    /// preamble, sync word, codewords.
    pub fn frame_symbols_for(&self, codewords: &[[u8; CODEWORD_LEN]]) -> Vec<Vec<usize>> {
        assert_eq!(codewords.len(), self.codewords_per_frame);
        let mut bits: Vec<bool> = codewords
            .iter()
            .flat_map(|cw| cw.iter())
            .flat_map(|b| (0..8).map(move |i| (b >> (7 - i)) & 1 == 1))
            .collect();
        bits.resize(self.data_symbols * self.bits_per_symbol, false);
        (0..PREAMBLE_SYMBOLS)
            .map(|k| self.preamble_bins(k))
            .chain((0..SYNC_SYMBOLS).map(|k| self.sync_bins(k)))
            .chain(bits.chunks(self.bits_per_symbol).map(|c| self.data_bins(c)))
            .collect()
    }
}

/// Small integer hash (splitmix64 finaliser) for the cable sync pattern.
fn hash(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

// ---------------------------------------------------------------- modulator

pub struct Modulator {
    plan: Plan,
    tones: Vec<Vec<f32>>,
}

impl Modulator {
    pub fn new(plan: Plan) -> Self {
        let t = plan.t;
        let a = plan.amplitude();
        let tones = (0..plan.nbins)
            .map(|j| {
                let cycles = (plan.base + j) as f32;
                let phase = plan.phase(j);
                (0..t)
                    .map(|n| a * (2.0 * PI * cycles * n as f32 / t as f32 + phase).sin())
                    .collect()
            })
            .collect();
        Self { plan, tones }
    }

    fn push_symbol(&self, out: &mut Vec<f32>, bins: &[usize]) {
        let start = out.len();
        out.resize(start + self.plan.t, 0.0);
        for &b in bins {
            for (o, s) in out[start..].iter_mut().zip(&self.tones[b]) {
                *o += s;
            }
        }
    }

    fn render(&self, symbols: impl Iterator<Item = Vec<usize>>) -> Vec<f32> {
        let mut out = Vec::new();
        for s in symbols {
            self.push_symbol(&mut out, &s);
        }
        out
    }

    fn preamble_run(&self, seconds: f32) -> Vec<f32> {
        let n = (seconds * SAMPLE_RATE as f32) as usize / self.plan.t;
        self.render((0..n).map(|k| self.plan.preamble_bins(k % PREAMBLE_SYMBOLS)))
    }

    /// Audio for one frame carrying `blocks` (fewer than a frame's worth are
    /// padded by repeating the first block, which the receiver de-duplicates).
    pub fn frame(&self, blocks: &[Block]) -> Vec<f32> {
        let k = self.plan.codewords_per_frame;
        assert!(!blocks.is_empty() && blocks.len() <= k);
        let codewords: Vec<[u8; CODEWORD_LEN]> = (0..k)
            .map(|i| framing::encode_block(blocks.get(i).unwrap_or(&blocks[0])))
            .collect();
        self.render(self.plan.frame_symbols_for(&codewords).into_iter())
    }

    /// The whole transmission, one chunk of audio at a time: leader, every
    /// frame (`repeat` times over), trailer and a little silence. Rendering
    /// lazily keeps memory flat however large the file.
    pub fn chunks<'a>(
        &'a self,
        blocks: &'a [Block],
        repeat: usize,
    ) -> impl Iterator<Item = Vec<f32>> + 'a {
        let k = self.plan.codewords_per_frame;
        let fade = (SAMPLE_RATE / 100) as usize; // 10 ms
        let leader = {
            let mut l = self.preamble_run(LEADER_SECONDS);
            for (i, s) in l.iter_mut().take(fade).enumerate() {
                *s *= i as f32 / fade as f32;
            }
            l
        };
        let trailer = {
            let mut t = self.preamble_run(TRAILER_SECONDS);
            let n = t.len();
            for i in 0..fade.min(n) {
                t[n - 1 - i] *= i as f32 / fade as f32;
            }
            t.extend(std::iter::repeat_n(
                0.0,
                (SILENCE_SECONDS * SAMPLE_RATE as f32) as usize,
            ));
            t
        };
        std::iter::once(leader)
            .chain((0..repeat).flat_map(move |_| blocks.chunks(k).map(move |b| self.frame(b))))
            .chain(std::iter::once(trailer))
    }

    /// Convenience for tests: the whole transmission in one buffer.
    #[cfg(test)]
    pub fn modulate(&self, blocks: &[Block], repeat: usize) -> Vec<f32> {
        self.chunks(blocks, repeat).flatten().collect()
    }
}

// -------------------------------------------------------------- demodulator

#[derive(Debug, Default, Clone)]
pub struct DemodStats {
    pub syncs: usize,
    pub blocks_ok: usize,
    pub blocks_failed: usize,
    pub bytes_corrected: usize,
}

/// Decoded block plus FEC statistics, delivered via the demodulator callback.
pub struct Decoded {
    pub block: Block,
    pub corrected: usize,
}

#[cfg(test)]
pub(crate) type RawHook = Box<dyn FnMut(&[u8; CODEWORD_LEN])>;

pub struct Demodulator {
    plan: Plan,
    /// cos/sin tables, one pair per tone, for direct (re-seeding) DFTs.
    cos: Vec<Vec<f32>>,
    sin: Vec<Vec<f32>>,
    /// Per-tone rotation applied when sliding the window by one sample.
    rot: Vec<(f32, f32)>,
    /// Sliding DFT state (re, im per tone) for the most recent window.
    state: Vec<(f32, f32)>,
    /// Tones expected during each pattern symbol.
    pattern: Vec<Vec<usize>>,

    /// Samples not yet discarded; `samples[0]` is absolute index `base`.
    samples: Vec<f32>,
    base: usize,
    /// Per-tone energies, `nbins` per window, for windows starting at
    /// absolute index base + i.
    metrics: Vec<f32>,
    nwindows: usize,

    /// Absolute index of the next sync-hunt position.
    search: usize,
    /// A frame whose sync was found but which has not been decoded yet
    /// (waiting for samples): (first data symbol, per-tone gain correction).
    pending: Option<(usize, Vec<f32>)>,
    eof: bool,
    pub stats: DemodStats,
    /// Test-only: sees every raw codeword before FEC.
    #[cfg(test)]
    pub(crate) raw_hook: Option<RawHook>,
}

impl Demodulator {
    pub fn new(plan: Plan) -> Self {
        let t = plan.t;
        let table = |j: usize, f: fn(f32) -> f32| -> Vec<f32> {
            let cycles = (plan.base + j) as f32;
            (0..t)
                .map(|n| f(2.0 * PI * cycles * n as f32 / t as f32))
                .collect()
        };
        Self {
            cos: (0..plan.nbins).map(|j| table(j, f32::cos)).collect(),
            sin: (0..plan.nbins).map(|j| table(j, f32::sin)).collect(),
            rot: (0..plan.nbins)
                .map(|j| {
                    let a = 2.0 * PI * (plan.base + j) as f32 / t as f32;
                    (a.cos(), a.sin())
                })
                .collect(),
            state: vec![(0.0, 0.0); plan.nbins],
            pattern: (0..PATTERN_LEN).map(|k| plan.pattern_bins(k)).collect(),
            samples: Vec::new(),
            base: 0,
            metrics: Vec::new(),
            nwindows: 0,
            search: 0,
            pending: None,
            eof: false,
            stats: DemodStats::default(),
            #[cfg(test)]
            raw_hook: None,
            plan,
        }
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Feed more audio (mono, 48 kHz). Every block decoded as a result is
    /// passed to `sink`.
    pub fn push(&mut self, samples: &[f32], sink: &mut dyn FnMut(Decoded)) {
        self.samples.extend_from_slice(samples);
        self.compute_metrics();
        self.process(sink);
        self.trim();
    }

    /// Signal end of input: decode whatever is still buffered.
    pub fn finish(&mut self, sink: &mut dyn FnMut(Decoded)) {
        self.eof = true;
        self.process(sink);
    }

    fn metrics_end(&self) -> usize {
        self.base + self.nwindows
    }

    fn energies(&self, abs: usize) -> Option<&[f32]> {
        if abs < self.base || abs - self.base >= self.nwindows {
            return None;
        }
        let i = (abs - self.base) * self.plan.nbins;
        Some(&self.metrics[i..i + self.plan.nbins])
    }

    /// Extend `metrics` for every window that is now complete, using a
    /// sliding DFT re-seeded with a direct DFT once per symbol length.
    fn compute_metrics(&mut self) {
        let t = self.plan.t;
        let nb = self.plan.nbins;
        if self.samples.len() < t {
            return;
        }
        let target = self.samples.len() - t + 1;
        let mut i = self.nwindows;
        while i < target {
            if i.is_multiple_of(t) {
                let w = &self.samples[i..i + t];
                for j in 0..nb {
                    let (mut re, mut im) = (0.0f32, 0.0f32);
                    let (c, s) = (&self.cos[j], &self.sin[j]);
                    for k in 0..t {
                        re += w[k] * c[k];
                        im += w[k] * s[k];
                    }
                    self.state[j] = (re, im);
                }
            } else {
                // Slide the window one sample: drop x[i-1], add x[i-1+t],
                // then rotate by one sample's worth of phase for each tone.
                // Tables use e^{+i*theta*k}, so the shift rotates by e^{-i*theta}.
                let d = self.samples[i - 1 + t] - self.samples[i - 1];
                for ((re, im), &(cr, ci)) in self.state.iter_mut().zip(&self.rot) {
                    let re2 = *re + d;
                    let im2 = *im;
                    *re = re2 * cr + im2 * ci;
                    *im = im2 * cr - re2 * ci;
                }
            }
            self.metrics
                .extend(self.state.iter().map(|&(re, im)| re * re + im * im));
            self.nwindows += 1;
            i += 1;
        }
    }

    /// How well one symbol's energies match an expected set of tones: 1 when
    /// all the energy is where it should be, ~0 on noise or random data.
    fn symbol_score(&self, e: &[f32], expected: &[usize]) -> f32 {
        match self.plan.mode {
            // Fraction of the energy in the expected tone (1/16 on random data).
            Mode::Room => e[expected[0]] / (e.iter().sum::<f32>() + 1e-12),
            // Per lane, how decisively the expected tone beats its partner;
            // random data averages to 0.
            Mode::Cable => {
                let mut acc = 0.0;
                for &b in expected {
                    let other = e[b ^ 1];
                    acc += (e[b] - other) / (e[b] + other + 1e-12);
                }
                (acc / expected.len() as f32).max(0.0)
            }
        }
    }

    /// How well the sync pattern fits at `abs`, averaged over the pattern.
    /// The per-symbol normalisation stops a loud burst over a few symbols
    /// from dominating the score.
    fn sync_correlation(&self, abs: usize) -> f32 {
        let mut acc = 0.0f32;
        for (k, expected) in self.pattern.iter().enumerate() {
            let e = self.energies(abs + k * self.plan.t).unwrap();
            acc += self.symbol_score(e, expected);
        }
        acc / PATTERN_LEN as f32
    }

    /// Room mode: estimate each tone's channel gain from the preamble sweep
    /// that precedes the sync pattern at `pattern_start`, and return
    /// multipliers that flatten the response (clamped so a burst on the
    /// preamble, or a dead tone, cannot do much harm). Cable mode needs none.
    fn channel_correction(&self, pattern_start: usize) -> Vec<f32> {
        let nb = self.plan.nbins;
        if self.plan.mode != Mode::Room {
            return vec![1.0; nb];
        }
        let preamble_start = pattern_start - PATTERN_PREAMBLE * self.plan.t;
        let g: Vec<f32> = (0..nb)
            .map(|j| {
                self.energies(preamble_start + j * self.plan.t)
                    .map_or(0.0, |e| e[j])
            })
            .collect();
        let mut sorted = g.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = 0.5 * (sorted[nb / 2 - 1] + sorted[nb / 2]);
        if median <= 0.0 {
            return vec![1.0; nb];
        }
        g.iter()
            .map(|&gj| (median / gj.max(1e-12)).clamp(1.0 / MAX_CORRECTION, MAX_CORRECTION))
            .collect()
    }

    fn process(&mut self, sink: &mut dyn FnMut(Decoded)) {
        let t = self.plan.t;
        loop {
            if let Some((start, corr)) = self.pending.take() {
                // Need the whole frame plus slack for timing adjustments.
                let need = start + (self.plan.data_symbols + 5) * t;
                if self.metrics_end() < need && !self.eof {
                    self.pending = Some((start, corr));
                    return;
                }
                match self.decode_frame_at(start, &corr) {
                    Some((codewords, end)) => {
                        #[cfg(test)]
                        if let Some(h) = self.raw_hook.as_mut() {
                            for cw in &codewords {
                                h(cw);
                            }
                        }
                        // Room mode: if the FEC rejects everything, retry
                        // assuming a flat channel in case the preamble (and
                        // so the channel estimate) was hit by interference.
                        let mut results: Vec<_> = codewords
                            .iter()
                            .map(|cw| framing::decode_block(cw))
                            .collect();
                        if self.plan.mode == Mode::Room
                            && results.iter().all(|r| r.is_err())
                            && let Some((cw2, _)) =
                                self.decode_frame_at(start, &vec![1.0; self.plan.nbins])
                        {
                            results = cw2.iter().map(|cw| framing::decode_block(cw)).collect();
                        }
                        let mut any_ok = false;
                        for r in results {
                            match r {
                                Ok((block, corrected)) => {
                                    any_ok = true;
                                    self.stats.blocks_ok += 1;
                                    self.stats.bytes_corrected += corrected;
                                    sink(Decoded { block, corrected });
                                }
                                Err(_) => self.stats.blocks_failed += 1,
                            }
                        }
                        if any_ok {
                            // The next frame's preamble starts at `end`; the
                            // part we correlate against starts a few symbols
                            // later. Back off a little to tolerate drift.
                            let pattern_start = end + (PREAMBLE_SYMBOLS - PATTERN_PREAMBLE) * t;
                            self.search = self.search.max(pattern_start.saturating_sub(t));
                        }
                    }
                    None => {
                        // Ran out of audio mid-frame (only possible at EOF).
                        self.stats.blocks_failed += self.plan.codewords_per_frame;
                        return;
                    }
                }
                continue;
            }

            // Hunting for a sync: need the preamble before it (for the channel
            // estimate) and the pattern span plus one symbol for the peak search.
            if self.search < self.base + PREAMBLE_SYMBOLS * t {
                self.search = self.base + PREAMBLE_SYMBOLS * t;
            }
            if self.search + (PATTERN_LEN + 1) * t > self.metrics_end() {
                return;
            }
            let c = self.sync_correlation(self.search);
            if c >= SYNC_THRESHOLD {
                let mut best = (c, self.search);
                for n in self.search + 1..self.search + t {
                    let cn = self.sync_correlation(n);
                    if cn > best.0 {
                        best = (cn, n);
                    }
                }
                self.stats.syncs += 1;
                let corr = self.channel_correction(best.1);
                self.pending = Some((best.1 + PATTERN_LEN * t, corr));
                // If this frame fails to decode, resume hunting just past it.
                self.search = best.1 + t;
            } else {
                self.search += 1;
            }
        }
    }

    /// Decide one data symbol: returns its bits (MSB first) and the tones
    /// chosen, which the timing gate watches.
    fn decide(&self, e: &[f32], corr: &[f32], bits: &mut Vec<bool>, chosen: &mut Vec<usize>) {
        match self.plan.mode {
            Mode::Room => {
                let mut best = 0usize;
                let mut best_v = f32::MIN;
                for j in 0..self.plan.nbins {
                    let v = e[j] * corr[j];
                    if v > best_v {
                        best_v = v;
                        best = j;
                    }
                }
                bits.extend((0..4).map(|i| (best >> (3 - i)) & 1 == 1));
                chosen.push(best);
            }
            Mode::Cable => {
                for l in 0..self.plan.lanes {
                    let hi = e[2 * l + 1] > e[2 * l];
                    bits.push(hi);
                    chosen.push(2 * l + hi as usize);
                }
            }
        }
    }

    /// Slice symbols starting at `start`, tracking symbol timing with an
    /// early/late gate. Returns the frame's codewords and the absolute index
    /// just past the last symbol.
    fn decode_frame_at(
        &self,
        start: usize,
        corr: &[f32],
    ) -> Option<(Vec<[u8; CODEWORD_LEN]>, usize)> {
        let t = self.plan.t;
        let delta = (t / 4).max(1);
        // Allow up to ~4 symbols of drift per frame (a few thousand ppm).
        let max_adjust = 4 * t as i64;
        let mut pos = start;
        let mut adjust: i64 = 0;
        let mut gate = 0.0f32;
        let mut bits = Vec::with_capacity(self.plan.data_symbols * self.plan.bits_per_symbol);
        let mut chosen = Vec::with_capacity(self.plan.lanes);
        for k in 0..self.plan.data_symbols {
            let e = self.energies(pos)?;
            chosen.clear();
            self.decide(e, corr, &mut bits, &mut chosen);

            // Early/late gate: the chosen tones' energy peaks when the window
            // is aligned with the symbol, so compare slightly before and after.
            if let (Some(early), Some(late)) = (
                self.energies(pos.saturating_sub(delta)),
                self.energies(pos + delta),
            ) {
                let ev: f32 = chosen.iter().map(|&b| early[b]).sum();
                let lv: f32 = chosen.iter().map(|&b| late[b]).sum();
                gate += (lv - ev) / (lv + ev + 1e-12);
            }
            if k % 4 == 3 {
                if gate > 0.03 && adjust < max_adjust {
                    pos += 1;
                    adjust += 1;
                } else if gate < -0.03 && adjust > -max_adjust {
                    pos -= 1;
                    adjust -= 1;
                }
                gate = 0.0;
            }
            pos += t;
        }

        let mut codewords = vec![[0u8; CODEWORD_LEN]; self.plan.codewords_per_frame];
        for (i, bit) in bits
            .iter()
            .enumerate()
            .take(codewords.len() * CODEWORD_LEN * 8)
        {
            if *bit {
                codewords[i / (CODEWORD_LEN * 8)][(i / 8) % CODEWORD_LEN] |= 0x80 >> (i % 8);
            }
        }
        Some((codewords, pos))
    }

    /// Discard samples/metrics that can no longer be needed.
    fn trim(&mut self) {
        let keep_from = match &self.pending {
            Some((p, _)) => (*p).min(self.search),
            None => self.search,
        }
        .saturating_sub((PREAMBLE_SYMBOLS + 2) * self.plan.t);
        // `search` may run ahead of the metrics computed so far, so clamp.
        let drop = keep_from.saturating_sub(self.base).min(self.nwindows);
        if drop >= 1 << 16 {
            self.samples.drain(..drop);
            self.metrics.drain(..drop * self.plan.nbins);
            self.nwindows -= drop;
            self.base += drop;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::framing::{Assembler, blocks_for_file};

    fn roundtrip(data: &[u8], plan: Plan, transform: impl Fn(Vec<f32>) -> Vec<f32>) -> Vec<u8> {
        let blocks = blocks_for_file(data, "t");
        let audio = transform(Modulator::new(plan.clone()).modulate(&blocks, 1));
        let mut demod = Demodulator::new(plan);
        let mut asm = Assembler::new();
        let mut sink = |d: Decoded| {
            asm.accept(d.block);
        };
        for chunk in audio.chunks(1234) {
            demod.push(chunk, &mut sink);
        }
        demod.finish(&mut sink);
        asm.assemble()
            .unwrap_or_else(|e| panic!("{e}: {:?}", demod.stats))
    }

    fn test_data(n: usize) -> Vec<u8> {
        let mut x: u32 = 12345;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }

    #[test]
    fn clean_roundtrip_room() {
        let data = test_data(1000);
        let plan = Plan::new(Mode::Room, DEFAULT_BAUD).unwrap();
        assert_eq!(roundtrip(&data, plan, |a| a), data);
    }

    #[test]
    fn clean_roundtrip_cable() {
        let data = test_data(5000);
        let plan = Plan::new(Mode::Cable, DEFAULT_BAUD).unwrap();
        assert_eq!(roundtrip(&data, plan, |a| a), data);
    }

    #[test]
    fn clean_roundtrip_other_bauds() {
        let data = test_data(450);
        for baud in [125, 200, 400, 500] {
            let plan = Plan::new(Mode::Room, baud).unwrap();
            assert_eq!(roundtrip(&data, plan, |a| a), data, "room {baud}");
        }
        for baud in [200, 500, 1000] {
            let plan = Plan::new(Mode::Cable, baud).unwrap();
            assert_eq!(roundtrip(&data, plan, |a| a), data, "cable {baud}");
        }
    }

    #[test]
    fn plans() {
        let room = Plan::new(Mode::Room, 250).unwrap();
        assert_eq!(room.tone_range(), (1500, 5250));
        assert_eq!(room.data_symbols, 510);
        assert_eq!(
            Plan::new(Mode::Room, 125).unwrap().tone_range(),
            (2500, 4375)
        );
        assert_eq!(
            Plan::new(Mode::Room, 500).unwrap().tone_range(),
            (1000, 8500)
        );
        assert!(Plan::new(Mode::Room, 1000).is_err());
        assert!(Plan::new(Mode::Room, 333).is_err());

        let cable = Plan::new(Mode::Cable, 250).unwrap();
        assert_eq!(cable.lanes, 36);
        assert_eq!(cable.tone_range(), (1000, 18750));
        assert_eq!(cable.data_symbols, (8 * 255 * 8usize).div_ceil(36));
        assert!(cable.payload_rate() > 800.0, "{}", cable.payload_rate());
        assert!(Plan::new(Mode::Cable, 125).is_err());
        assert_eq!(Plan::candidates().len(), 5);
    }

    #[test]
    fn frame_layout_room() {
        let plan = Plan::new(Mode::Room, 250).unwrap();
        let cw = [0xA5u8; CODEWORD_LEN];
        let syms = plan.frame_symbols_for(&[cw]);
        assert_eq!(syms.len(), plan.frame_symbols());
        assert_eq!(&syms[..3], &[vec![0], vec![1], vec![2]]);
        assert_eq!(
            &syms[PREAMBLE_SYMBOLS..PREAMBLE_SYMBOLS + 2],
            &[vec![1], vec![10]]
        );
        assert_eq!(
            &syms[PREAMBLE_SYMBOLS + SYNC_SYMBOLS..][..2],
            &[vec![0xA], vec![0x5]]
        );
    }

    #[test]
    fn frame_layout_cable() {
        let plan = Plan::new(Mode::Cable, 250).unwrap();
        let cws = [[0xFFu8; CODEWORD_LEN]; 8];
        let syms = plan.frame_symbols_for(&cws);
        assert_eq!(syms.len(), plan.frame_symbols());
        // Every lane sounds exactly one of its two tones.
        for s in &syms {
            assert_eq!(s.len(), plan.lanes);
            for (l, &b) in s.iter().enumerate() {
                assert!(b == 2 * l || b == 2 * l + 1);
            }
        }
        // First data symbol: all ones -> every lane's high tone.
        let first = &syms[PREAMBLE_SYMBOLS + SYNC_SYMBOLS];
        assert!(first.iter().all(|&b| b % 2 == 1));
    }

    #[test]
    fn cable_peaks_stay_in_range() {
        let plan = Plan::new(Mode::Cable, 250).unwrap();
        let audio = Modulator::new(plan).modulate(&blocks_for_file(&test_data(3000), "t"), 1);
        let peak = audio.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let rms = (audio.iter().map(|v| v * v).sum::<f32>() / audio.len() as f32).sqrt();
        assert!(peak <= 1.0, "peak {peak}");
        assert!(rms > 0.1, "rms {rms}");
    }

    #[test]
    fn sliding_dft_matches_direct() {
        // Energies computed by the sliding update must match a fresh DFT.
        let plan = Plan::new(Mode::Cable, 250).unwrap();
        let t = plan.t;
        let nb = plan.nbins;
        let mut d = Demodulator::new(plan);
        let mut x: u32 = 99;
        let samples: Vec<f32> = (0..t * 10)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect();
        d.samples = samples.clone();
        d.compute_metrics();
        for i in [1usize, 7, t - 1, t + 5, 3 * t + 100] {
            for j in 0..nb {
                let (mut re, mut im) = (0.0f32, 0.0f32);
                for k in 0..t {
                    re += samples[i + k] * d.cos[j][k];
                    im += samples[i + k] * d.sin[j][k];
                }
                let direct = re * re + im * im;
                let slid = d.energies(i).unwrap()[j];
                assert!(
                    (direct - slid).abs() <= 1e-3 * (direct.abs() + 1.0),
                    "i={i} j={j}: {direct} vs {slid}"
                );
            }
        }
    }
}
