//! End-to-end tests through a simulated acoustic channel: additive noise,
//! room reverberation, speaker/mic frequency response, sample-clock drift,
//! bursts of interference, and a receiver that starts listening late.

use crate::audio::resample;
use crate::framing::{Assembler, blocks_for_file};
use crate::modem::{Decoded, DemodStats, Demodulator, Mode, Modulator, Plan, SAMPLE_RATE};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn uniform(&mut self) -> f32 {
        (self.next() >> 11) as f32 / (1u64 << 53) as f32
    }
    /// Approximately Gaussian (sum of 12 uniforms).
    fn gauss(&mut self) -> f32 {
        (0..12).map(|_| self.uniform()).sum::<f32>() - 6.0
    }
}

fn test_data(n: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.next() as u8).collect()
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

/// Add white Gaussian noise at the given wideband SNR (dB) relative to the
/// signal's RMS.
fn add_noise(x: &mut [f32], snr_db: f32, seed: u64) {
    let sigma = rms(x) / 10f32.powf(snr_db / 20.0);
    let mut r = Rng(seed);
    for v in x.iter_mut() {
        *v += sigma * r.gauss();
    }
}

/// Simple room: direct path plus a few discrete echoes and a decaying tail.
fn reverb(x: &[f32]) -> Vec<f32> {
    let ms = |m: f32| (m * SAMPLE_RATE as f32 / 1000.0) as usize;
    let echoes = [
        (ms(2.3), 0.5),
        (ms(7.1), 0.35),
        (ms(13.7), 0.25),
        (ms(29.0), 0.15),
        (ms(61.0), 0.08),
    ];
    let mut out = x.to_vec();
    for &(d, g) in &echoes {
        for i in d..x.len() {
            out[i] += g * x[i - d];
        }
    }
    // Diffuse tail: feedback comb at ~17 ms, -20 dB per pass.
    let d = ms(17.3);
    for i in d..out.len() {
        out[i] += 0.1 * out[i - d];
    }
    out
}

/// A milder room: one desk reflection and a faint tail.
fn mild_reverb(x: &[f32]) -> Vec<f32> {
    let ms = |m: f32| (m * SAMPLE_RATE as f32 / 1000.0) as usize;
    let mut out = x.to_vec();
    for &(d, g) in &[(ms(1.7), 0.3), (ms(9.0), 0.12), (ms(23.0), 0.05)] {
        for i in d..x.len() {
            out[i] += g * x[i - d];
        }
    }
    out
}

/// Speaker + mic response: DC-blocking high-pass (~200 Hz) and a one-pole
/// low-pass with the given coefficient (0.6 is ~7 kHz, 0.28 is ~2.5 kHz,
/// which tilts the band by about 7 dB).
fn bandlimit_with(x: &[f32], a_lp: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    let (mut prev_in, mut prev_hp, mut lp) = (0.0f32, 0.0f32, 0.0f32);
    let a_hp = 0.974; // ~200 Hz at 48 kHz
    for &v in x {
        let hp = a_hp * (prev_hp + v - prev_in);
        prev_in = v;
        prev_hp = hp;
        lp += a_lp * (hp - lp);
        out.push(lp);
    }
    out
}

fn bandlimit(x: &[f32]) -> Vec<f32> {
    bandlimit_with(x, 0.6)
}

fn stretch(x: &[f32], ppm: f32) -> Vec<f32> {
    // Pretend the sender's clock runs `ppm` fast relative to the receiver's.
    let fake_rate = (SAMPLE_RATE as f64 * (1.0 + ppm as f64 * 1e-6)).round() as u32;
    resample(x, fake_rate, SAMPLE_RATE)
}

fn gain(x: &[f32], g: f32) -> Vec<f32> {
    x.iter().map(|v| v * g).collect()
}

/// A loud thump of `len_ms`, at random intervals between `min_gap_ms` and
/// `max_gap_ms` (a chair creak, a cough, a dropped pen).
fn bursts(
    x: &mut [f32],
    min_gap_ms: usize,
    max_gap_ms: usize,
    len_ms: usize,
    level: f32,
    seed: u64,
) {
    let mut r = Rng(seed);
    let len = len_ms * SAMPLE_RATE as usize / 1000;
    let mut i = 0usize;
    loop {
        let gap_ms = min_gap_ms + (r.uniform() * (max_gap_ms - min_gap_ms) as f32) as usize;
        i += gap_ms * SAMPLE_RATE as usize / 1000;
        if i >= x.len() {
            break;
        }
        for j in i..(i + len).min(x.len()) {
            x[j] += level * r.gauss();
        }
    }
}

fn room() -> Plan {
    Plan::new(Mode::Room, 250).unwrap()
}

fn cable() -> Plan {
    Plan::new(Mode::Cable, 250).unwrap()
}

fn run(audio: &[f32], plan: Plan, chunk: usize) -> (Result<Vec<u8>, String>, DemodStats) {
    let mut demod = Demodulator::new(plan);
    let mut asm = Assembler::new();
    let mut sink = |d: Decoded| {
        asm.accept(d.block);
    };
    for c in audio.chunks(chunk) {
        demod.push(c, &mut sink);
    }
    demod.finish(&mut sink);
    (asm.assemble(), demod.stats.clone())
}

fn send(data: &[u8], plan: Plan, repeat: usize) -> Vec<f32> {
    Modulator::new(plan).modulate(&blocks_for_file(data, "sim.bin"), repeat)
}

fn assert_ok(result: (Result<Vec<u8>, String>, DemodStats), expected: &[u8], what: &str) {
    match result.0 {
        Ok(d) => assert!(d == expected, "{what}: data mismatch ({:?})", result.1),
        Err(e) => panic!("{what}: {e} ({:?})", result.1),
    }
}

// ------------------------------------------------------------- room mode

#[test]
fn survives_noise_0db() {
    let data = test_data(1500, 1);
    let mut a = send(&data, room(), 1);
    add_noise(&mut a, 0.0, 7);
    assert_ok(run(&a, room(), 4096), &data, "0 dB wideband SNR");
}

#[test]
fn survives_noise_minus_3db() {
    let data = test_data(1500, 2);
    let mut a = send(&data, room(), 1);
    add_noise(&mut a, -3.0, 8);
    assert_ok(run(&a, room(), 4096), &data, "-3 dB wideband SNR");
}

#[test]
fn survives_room_reverb_and_bandlimiting() {
    let data = test_data(2000, 3);
    let a = send(&data, room(), 1);
    let mut a = bandlimit(&reverb(&a));
    add_noise(&mut a, 15.0, 9);
    assert_ok(run(&a, room(), 4096), &data, "reverb + bandlimit + 15 dB");
}

#[test]
fn survives_strong_frequency_tilt() {
    // A speaker/mic chain that rolls off steeply: the top tone is ~7 dB down
    // on the bottom one, so echoes of a low tone can rival a direct high tone.
    let data = test_data(2000, 11);
    let a = send(&data, room(), 1);
    let mut a = bandlimit_with(&reverb(&a), 0.28);
    add_noise(&mut a, 15.0, 18);
    assert_ok(run(&a, room(), 4096), &data, "reverb + strong tilt");
}

#[test]
fn survives_room_at_high_baud() {
    let data = test_data(1200, 4);
    for baud in [300, 400, 500] {
        let plan = Plan::new(Mode::Room, baud).unwrap();
        let a = send(&data, plan.clone(), 1);
        let mut a = bandlimit(&reverb(&a));
        add_noise(&mut a, 15.0, 10);
        assert_ok(run(&a, plan, 4096), &data, &format!("room at {baud} baud"));
    }
}

#[test]
fn survives_clock_drift() {
    let data = test_data(3000, 5);
    let a = send(&data, room(), 1);
    for ppm in [-300.0, 300.0, 1000.0] {
        let mut s = stretch(&a, ppm);
        add_noise(&mut s, 10.0, 11);
        assert_ok(
            run(&s, room(), 4096),
            &data,
            &format!("{ppm} ppm clock drift"),
        );
    }
}

#[test]
fn survives_low_level_and_clipping() {
    let data = test_data(800, 6);
    let a = send(&data, room(), 1);
    let mut quiet = gain(&a, 0.02);
    add_noise(&mut quiet, 12.0, 12);
    assert_ok(run(&quiet, room(), 4096), &data, "quiet (-34 dBFS)");

    let loud: Vec<f32> = reverb(&a)
        .iter()
        .map(|v| (v * 4.0).clamp(-1.0, 1.0))
        .collect();
    assert_ok(run(&loud, room(), 4096), &data, "hard clipping");
}

#[test]
fn short_bursts_are_corrected_by_fec() {
    let data = test_data(2000, 7);
    let mut a = send(&data, room(), 1);
    // 40 ms thumps every ~1 s: about 5 bytes per hit, well inside FEC capacity.
    bursts(&mut a, 800, 1400, 40, 3.0, 13);
    add_noise(&mut a, 15.0, 14);
    let r = run(&a, room(), 4096);
    assert!(
        r.1.bytes_corrected > 0,
        "expected FEC to do some work: {:?}",
        r.1
    );
    assert_ok(r, &data, "short bursts");
}

/// Every frame must be found and must arrive within FEC reach, even with
/// thumps landing on sync words.
#[test]
fn short_bursts_raw_error_budget() {
    use crate::framing::encode_block;
    let data = test_data(2000, 7);
    let blocks = blocks_for_file(&data, "sim.bin");
    let expected: Vec<[u8; 255]> = blocks.iter().map(encode_block).collect();
    let mut a = send(&data, room(), 1);
    bursts(&mut a, 800, 1400, 40, 3.0, 13);
    add_noise(&mut a, 15.0, 14);
    let mut demod = Demodulator::new(room());
    let report = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let r2 = report.clone();
    demod.raw_hook = Some(Box::new(move |cw: &[u8; 255]| {
        let (best, dist) = expected
            .iter()
            .enumerate()
            .map(|(i, e)| (i, e.iter().zip(cw).filter(|(x, y)| x != y).count()))
            .min_by_key(|&(_, d)| d)
            .unwrap();
        r2.lock().unwrap().push((best, dist));
    }));
    let mut sink = |_d: Decoded| {};
    for c in a.chunks(4096) {
        demod.push(c, &mut sink);
    }
    demod.finish(&mut sink);
    let report = report.lock().unwrap().clone();
    eprintln!(
        "frames (block index, wrong bytes): {report:?} {:?}",
        demod.stats
    );
    let mut seen: Vec<usize> = report.iter().map(|r| r.0).collect();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(
        seen.len(),
        blocks.len() - 1,
        "every block should be found once: {report:?}"
    );
    let worst = report.iter().map(|r| r.1).max().unwrap();
    assert!(
        worst <= 22,
        "worst frame has {worst} wrong bytes: {report:?}"
    );
}

#[test]
fn long_bursts_recovered_by_repeat() {
    let data = test_data(2000, 8);
    // 300 ms of loud interference every 3-6 s destroys roughly every third block...
    let mut once = send(&data, room(), 1);
    bursts(&mut once, 3000, 6000, 300, 3.0, 15);
    let r = run(&once, room(), 4096);
    assert!(
        r.1.blocks_failed > 0,
        "single pass should have lost blocks: {:?}",
        r.1
    );

    // ...but repeats fill the gaps, since the bursts land on different blocks each pass.
    let mut thrice = send(&data, room(), 3);
    bursts(&mut thrice, 3000, 6000, 300, 3.0, 15);
    let r = run(&thrice, room(), 4096);
    assert!(r.1.blocks_failed > 0, "{:?}", r.1);
    assert_ok(r, &data, "long bursts with --repeat 3");
}

#[test]
fn receiver_can_start_late() {
    let data = test_data(1500, 9);
    let a = send(&data, room(), 1);
    // Miss the leader, the first meta block and half of block 1.
    let skip = (SAMPLE_RATE as f32 * 4.0) as usize;
    let late = &a[skip..];
    let (res, stats) = run(late, room(), 4096);
    // Block 1 is gone, so a single pass cannot complete...
    assert!(res.is_err(), "{stats:?}");
    // ...but with repeat, the second pass supplies it, and the trailing meta
    // block gives us the whole-file CRC.
    let a2 = send(&data, room(), 2);
    assert_ok(
        run(&a2[skip..], room(), 4096),
        &data,
        "late start with repeat",
    );
}

#[test]
fn silence_and_noise_produce_nothing() {
    let mut a = vec![0.0f32; SAMPLE_RATE as usize * 5];
    let mut r = Rng(99);
    for v in a.iter_mut() {
        *v = 0.3 * r.gauss();
    }
    for plan in Plan::candidates() {
        let (res, stats) = run(&a, plan.clone(), 4096);
        assert!(res.is_err());
        assert_eq!(stats.blocks_ok, 0, "{plan:?} {stats:?}");
    }
}

#[test]
fn tiny_chunks_match_big_chunks() {
    let data = test_data(600, 10);
    let mut a = send(&data, room(), 1);
    add_noise(&mut a, 5.0, 17);
    assert_ok(run(&a, room(), 7), &data, "7-sample chunks");
    assert_ok(run(&a, room(), 1_000_000), &data, "one big chunk");
}

// ------------------------------------------------------------ cable mode

#[test]
fn cable_survives_line_level_noise() {
    // A real line connection is 60 dB+; 10 dB wideband is a very bad cable.
    let data = test_data(20_000, 20);
    let mut a = send(&data, cable(), 1);
    add_noise(&mut a, 10.0, 21);
    assert_ok(run(&a, cable(), 4096), &data, "cable at 10 dB SNR");
}

#[test]
fn cable_survives_tilt_and_drift() {
    // Sound cards are not flat to 19 kHz, and have their own clocks.
    let data = test_data(12_000, 22);
    let a = send(&data, cable(), 1);
    let a = bandlimit_with(&a, 0.6);
    let mut a = stretch(&a, 200.0);
    add_noise(&mut a, 30.0, 23);
    assert_ok(
        run(&a, cable(), 4096),
        &data,
        "cable with 7 kHz rolloff and 200 ppm drift",
    );
}

#[test]
fn cable_survives_mic_input_clipping() {
    // Line level into a mic input: heavy clipping.
    let data = test_data(8_000, 24);
    let a = send(&data, cable(), 1);
    let loud: Vec<f32> = a.iter().map(|v| (v * 6.0).clamp(-1.0, 1.0)).collect();
    assert_ok(run(&loud, cable(), 4096), &data, "cable clipped");
}

#[test]
fn cable_in_a_quiet_room() {
    // Short range in a quiet, not too reverberant room: a desk reflection,
    // a speaker/mic chain rolling off above 7 kHz, and 25 dB SNR.
    let data = test_data(12_000, 25);
    let a = send(&data, cable(), 1);
    let mut a = bandlimit(&mild_reverb(&a));
    add_noise(&mut a, 25.0, 26);
    let r = run(&a, cable(), 4096);
    eprintln!("quiet room cable: {:?}", r.1);
    assert_ok(r, &data, "cable in a quiet room");
}

#[test]
fn cable_frame_padding_and_short_files() {
    // Files that do not fill a frame, including the empty file.
    for n in [0usize, 1, 199, 200, 201, 1600, 1601] {
        let data = test_data(n, 30 + n as u64);
        let a = send(&data, cable(), 1);
        assert_ok(run(&a, cable(), 4096), &data, &format!("{n} bytes"));
    }
}

#[test]
fn cable_late_start_with_repeat() {
    let data = test_data(20_000, 27);
    let a = send(&data, cable(), 2);
    let skip = (SAMPLE_RATE as f32 * 3.0) as usize;
    assert_ok(run(&a[skip..], cable(), 4096), &data, "cable late start");
}

// --------------------------------------------------------- mode detection

/// The receiver must pick out the right plan from the candidates without
/// being told, and the wrong plans must stay quiet.
#[test]
fn receiver_detects_mode_and_baud() {
    let data = test_data(3000, 40);
    for plan in Plan::candidates() {
        let mut a = send(&data, plan.clone(), 1);
        add_noise(&mut a, 15.0, 41);
        for cand in Plan::candidates() {
            let (res, stats) = run(&a, cand.clone(), 4096);
            if cand == plan {
                assert!(res.is_ok(), "{plan:?} should decode itself: {stats:?}");
            } else {
                assert_eq!(
                    stats.blocks_ok, 0,
                    "{cand:?} decoded blocks sent as {plan:?}"
                );
            }
        }
    }
}
