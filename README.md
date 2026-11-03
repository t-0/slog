# slog

Send a file from one computer to another as sound, the way 8-bit micros
saved programs to cassette, but faster and with error correction. Plays
through the speaker on one machine, listens on the microphone of the other.

```
slog send    --in <file> [--out <wav>] [--mode room|cable] [--baud N] [--repeat N]
slog receive [--in <wav>]  --out <file> [--mode room|cable] [--baud N]
```

`send` plays the file through the default output device, or writes the audio
to a WAV file with `--out`. `receive` listens on the default microphone until
the whole file has arrived (Ctrl-C to give up), or decodes a WAV given with
`--in`. The receiver works out the mode and symbol rate by itself; `--mode`
and `--baud` on `receive` only restrict what it tries.

```
# machine B first:
slog receive --out notes.txt

# then machine A:
slog send --in notes.txt            # through the air, ~90 bytes/s
slog send --in notes.txt --mode cable   # line out to line in, ~800 bytes/s
```

## Build

```
cargo build --release
./target/release/slog --help
```

On macOS the terminal needs microphone permission the first time you run
`receive`; the system will prompt.

## Robustness

- **Resync on every block.** Each 200-byte block is preceded by a tone sweep
  (preamble) and a 16-symbol sync word. The receiver re-acquires timing and
  alignment on every block, so a glitch costs at most one block.
- **Forward error correction.** Blocks are Reed-Solomon (255,211) codewords
  and carry a CRC32, so up to 22 corrupted bytes per block (about 90 ms of
  noise) are repaired, and anything beyond that is rejected rather than
  written. The file as a whole is checked against a length and CRC32 sent in
  a metadata block at the start and end of the transmission.
- **Repeats.** `send --repeat 3` plays the file three times; the receiver
  keeps the blocks it has and fills gaps from later passes, and stops as soon
  as it has everything. Use this in a noisy room, or if the receiver started
  listening late.
- **Partial results.** If the transmission ends incomplete, nothing is written
  to `--out`; the received blocks go to `<out>.partial` (gaps zero-filled),
  the missing block numbers are listed, and the exit code is 1.

## Two modes

**Room** (the default) is 16-tone FSK: each 4 ms symbol is one of 16 tones
(1.5 to 5.25 kHz at the default 250 baud) and carries 4 bits, for 1000 bit/s
on the air and about 90 bytes/s of payload after framing and FEC. Symbols
that long matter in a room: early reflections off a desk or wall arrive 1 to
3 ms late and mostly land inside the symbol that produced them rather than
smearing into the next one. Detection is non-coherent (energy per tone over a
sliding window), with the preamble sweep used to flatten the speaker/mic
response, and an early/late gate tracking symbol timing within each block.

**Cable** splits 1 to 19 kHz into 36 pairs of adjacent tones. Every pair
sounds one of its two tones each symbol and so carries one bit; 36 bits per
4 ms symbol is 9 kbit/s, about 800 bytes/s of payload, so a 5 MB file takes
around 1h40m instead of 15 hours. Each pair is decided by comparing its two
tones, which needs no level reference, so an uneven frequency response does
not matter. The per-tone power is low and the band is wide, though, so it is
meant for a direct connection (line out to line in; a mic input that clips
is fine too). It also works at short range in a quiet, not too reverberant
room, with `--repeat` as insurance.

Frames in both modes carry a tone-sweep preamble and sync word; a cable
frame carries eight blocks (1.6 KB) per resync instead of one.

The test suite pushes both modes through a simulated channel: wideband noise
down to -3 dB SNR, a reverberant room, a 7 dB frequency tilt, 1000 ppm clock
drift, clipping, a -34 dBFS signal, loud thumps, a receiver that joins
mid-transmission, and mode/baud detection. Run it with `cargo test --release`.

## Options

`--mode` picks room (default) or cable on `send`; the receiver detects it.

`--baud` is the symbol rate; the receiver detects 125, 250 and 500 (room)
and 250 and 500 (cable) by itself, and can be told any other valid rate.
Lower gives longer symbols and more tolerance of a bad room. In cable mode
the rate barely changes the throughput, since the bits per second are set
by the bandwidth.

`send` renders audio as it goes and `receive` decodes as it reads, so file
size is limited by patience, not memory.

Sound devices that run at 44.1 kHz (or anything else) are handled by
resampling; the modem itself always works at 48 kHz.
