//! Block framing: Reed-Solomon FEC + CRC32 on fixed-size blocks, plus the
//! metadata block and the receiver-side assembler.
//!
//! Wire layout of one codeword (255 bytes):
//!
//! ```text
//! +-----------+-----------+-------+------------------+---------+-------------+
//! | seq (u32) | len (u16) | flags | payload (200 B)  | crc32   | RS ecc (44) |
//! +-----------+-----------+-------+------------------+---------+-------------+
//! |<------------- data (211 B), covered by crc ---------->|
//! ```
//!
//! RS(255,211) corrects up to 22 corrupted bytes per block; the CRC guards
//! against the (rare) miscorrection when there are more errors than that.

use std::collections::BTreeMap;
use std::fmt;

use reed_solomon::{Decoder, Encoder};

pub const PAYLOAD_LEN: usize = 200;
pub const HEADER_LEN: usize = 7;
pub const CRC_LEN: usize = 4;
pub const DATA_LEN: usize = HEADER_LEN + PAYLOAD_LEN + CRC_LEN; // 211
pub const ECC_LEN: usize = 44;
pub const CODEWORD_LEN: usize = DATA_LEN + ECC_LEN; // 255

pub const FLAG_LAST: u8 = 0x01;
pub const FLAG_META: u8 = 0x02;

const META_MAGIC: &[u8; 4] = b"SLOG";
const META_VERSION: u8 = 1;
const MAX_NAME_LEN: usize = 120;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub seq: u32,
    pub flags: u8,
    pub payload: Vec<u8>,
}

impl Block {
    pub fn is_last(&self) -> bool {
        self.flags & FLAG_LAST != 0
    }
    pub fn is_meta(&self) -> bool {
        self.flags & FLAG_META != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeError {
    WrongLength,
    TooManyErrors,
    BadCrc,
    BadHeader,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DecodeError::WrongLength => write!(f, "wrong codeword length"),
            DecodeError::TooManyErrors => write!(f, "too many errors for FEC"),
            DecodeError::BadCrc => write!(f, "CRC mismatch"),
            DecodeError::BadHeader => write!(f, "invalid block header"),
        }
    }
}

impl std::error::Error for DecodeError {}

/// Encode a block into a 255-byte codeword (header + padded payload + CRC + RS parity).
pub fn encode_block(block: &Block) -> [u8; CODEWORD_LEN] {
    assert!(block.payload.len() <= PAYLOAD_LEN, "payload too large");
    let mut data = [0u8; DATA_LEN];
    data[0..4].copy_from_slice(&block.seq.to_be_bytes());
    data[4..6].copy_from_slice(&(block.payload.len() as u16).to_be_bytes());
    data[6] = block.flags;
    data[HEADER_LEN..HEADER_LEN + block.payload.len()].copy_from_slice(&block.payload);
    let crc = crc32fast::hash(&data[..HEADER_LEN + PAYLOAD_LEN]);
    data[HEADER_LEN + PAYLOAD_LEN..].copy_from_slice(&crc.to_be_bytes());

    let encoded = Encoder::new(ECC_LEN).encode(&data);
    let mut out = [0u8; CODEWORD_LEN];
    out.copy_from_slice(&encoded[..]);
    out
}

/// Decode a received codeword. Returns the block and the number of bytes the
/// FEC had to correct.
pub fn decode_block(codeword: &[u8]) -> Result<(Block, usize), DecodeError> {
    if codeword.len() != CODEWORD_LEN {
        return Err(DecodeError::WrongLength);
    }
    let (buf, corrected) = Decoder::new(ECC_LEN)
        .correct_err_count(codeword, None)
        .map_err(|_| DecodeError::TooManyErrors)?;
    let data = buf.data();
    let crc_expected = u32::from_be_bytes(data[HEADER_LEN + PAYLOAD_LEN..].try_into().unwrap());
    if crc32fast::hash(&data[..HEADER_LEN + PAYLOAD_LEN]) != crc_expected {
        return Err(DecodeError::BadCrc);
    }
    let seq = u32::from_be_bytes(data[0..4].try_into().unwrap());
    let len = u16::from_be_bytes(data[4..6].try_into().unwrap()) as usize;
    let flags = data[6];
    if len > PAYLOAD_LEN {
        return Err(DecodeError::BadHeader);
    }
    let payload = data[HEADER_LEN..HEADER_LEN + len].to_vec();
    Ok((
        Block {
            seq,
            flags,
            payload,
        },
        corrected,
    ))
}

/// File-level metadata, carried in the meta block (seq 0) which is sent at
/// both the start and the end of a transmission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    pub total_len: u64,
    pub crc: u32,
    pub name: String,
}

impl Meta {
    pub fn encode(&self) -> Vec<u8> {
        let mut name = self.name.as_bytes().to_vec();
        if name.len() > MAX_NAME_LEN {
            // Truncate on a char boundary.
            let mut cut = MAX_NAME_LEN;
            while !self.name.is_char_boundary(cut) {
                cut -= 1;
            }
            name.truncate(cut);
        }
        let mut v = Vec::with_capacity(18 + name.len());
        v.extend_from_slice(META_MAGIC);
        v.push(META_VERSION);
        v.extend_from_slice(&self.total_len.to_be_bytes());
        v.extend_from_slice(&self.crc.to_be_bytes());
        v.push(name.len() as u8);
        v.extend_from_slice(&name);
        v
    }

    pub fn decode(b: &[u8]) -> Option<Meta> {
        if b.len() < 18 || &b[0..4] != META_MAGIC || b[4] != META_VERSION {
            return None;
        }
        let total_len = u64::from_be_bytes(b[5..13].try_into().ok()?);
        let crc = u32::from_be_bytes(b[13..17].try_into().ok()?);
        let name_len = b[17] as usize;
        let name = b.get(18..18 + name_len)?;
        Some(Meta {
            total_len,
            crc,
            name: String::from_utf8_lossy(name).into_owned(),
        })
    }
}

/// Split a file into the sequence of blocks to transmit:
/// meta, data 1..=n (last flagged), meta again.
pub fn blocks_for_file(data: &[u8], name: &str) -> Vec<Block> {
    let meta = Block {
        seq: 0,
        flags: FLAG_META,
        payload: Meta {
            total_len: data.len() as u64,
            crc: crc32fast::hash(data),
            name: name.to_string(),
        }
        .encode(),
    };
    let n = data.len().div_ceil(PAYLOAD_LEN).max(1);
    let mut blocks = Vec::with_capacity(n + 2);
    blocks.push(meta.clone());
    for i in 0..n {
        let start = i * PAYLOAD_LEN;
        let end = (start + PAYLOAD_LEN).min(data.len());
        let payload = if start < data.len() {
            data[start..end].to_vec()
        } else {
            Vec::new()
        };
        blocks.push(Block {
            seq: (i + 1) as u32,
            flags: if i + 1 == n { FLAG_LAST } else { 0 },
            payload,
        });
    }
    blocks.push(meta);
    blocks
}

/// Number of data blocks a file of `len` bytes will be split into.
pub fn data_block_count(len: usize) -> usize {
    len.div_ceil(PAYLOAD_LEN).max(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Accept {
    New,
    Duplicate,
    Ignored,
}

/// Collects received blocks (in any order, with duplicates) and rebuilds the file.
#[derive(Default)]
pub struct Assembler {
    meta: Option<Meta>,
    blocks: BTreeMap<u32, Vec<u8>>,
    last_seq: Option<u32>,
}

impl Assembler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn accept(&mut self, block: Block) -> Accept {
        if block.is_meta() {
            match Meta::decode(&block.payload) {
                Some(m) => {
                    let new = self.meta.is_none();
                    self.meta = Some(m);
                    return if new { Accept::New } else { Accept::Duplicate };
                }
                None => return Accept::Ignored,
            }
        }
        if block.seq == 0 {
            return Accept::Ignored;
        }
        if block.is_last() {
            self.last_seq = Some(block.seq);
        }
        match self.blocks.entry(block.seq) {
            std::collections::btree_map::Entry::Occupied(_) => Accept::Duplicate,
            std::collections::btree_map::Entry::Vacant(v) => {
                v.insert(block.payload);
                Accept::New
            }
        }
    }

    pub fn meta(&self) -> Option<&Meta> {
        self.meta.as_ref()
    }

    /// Total data blocks expected, if known from either the meta block or a
    /// block carrying the LAST flag.
    pub fn expected_blocks(&self) -> Option<u32> {
        self.last_seq.or_else(|| {
            self.meta
                .as_ref()
                .map(|m| data_block_count(m.total_len as usize) as u32)
        })
    }

    pub fn received_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn missing(&self) -> Vec<u32> {
        match self.expected_blocks() {
            Some(n) => (1..=n).filter(|s| !self.blocks.contains_key(s)).collect(),
            None => Vec::new(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.expected_blocks().is_some() && self.missing().is_empty()
    }

    /// Reassemble the file. Fails if blocks are missing or the result does not
    /// match the metadata (length / CRC) when metadata was received.
    pub fn assemble(&self) -> Result<Vec<u8>, String> {
        let n = self
            .expected_blocks()
            .ok_or_else(|| "end of transmission never seen".to_string())?;
        let missing = self.missing();
        if !missing.is_empty() {
            return Err(format!("missing {} of {} blocks", missing.len(), n));
        }
        let mut out = Vec::new();
        for s in 1..=n {
            out.extend_from_slice(&self.blocks[&s]);
        }
        if let Some(m) = &self.meta {
            if out.len() as u64 != m.total_len {
                return Err(format!(
                    "length mismatch: got {} bytes, metadata says {}",
                    out.len(),
                    m.total_len
                ));
            }
            if crc32fast::hash(&out) != m.crc {
                return Err("whole-file CRC mismatch".to_string());
            }
        }
        Ok(out)
    }

    /// Best-effort reconstruction with missing blocks zero-filled. Used for
    /// writing a `.partial` file when the transfer did not complete.
    pub fn assemble_partial(&self) -> Vec<u8> {
        let n = self
            .expected_blocks()
            .unwrap_or_else(|| self.blocks.keys().next_back().copied().unwrap_or(0));
        let mut out = Vec::new();
        for s in 1..=n {
            match self.blocks.get(&s) {
                Some(p) => out.extend_from_slice(p),
                None => out.extend(std::iter::repeat_n(0u8, PAYLOAD_LEN)),
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_clean() {
        let b = Block {
            seq: 7,
            flags: FLAG_LAST,
            payload: vec![1, 2, 3],
        };
        let cw = encode_block(&b);
        let (d, n) = decode_block(&cw).unwrap();
        assert_eq!(d, b);
        assert_eq!(n, 0);
    }

    #[test]
    fn corrects_up_to_22_bytes() {
        let b = Block {
            seq: 1,
            flags: 0,
            payload: (0..200).map(|x| x as u8).collect(),
        };
        let mut cw = encode_block(&b);
        for i in 0..22 {
            cw[i * 11] ^= 0xA5;
        }
        let (d, n) = decode_block(&cw).unwrap();
        assert_eq!(d, b);
        assert_eq!(n, 22);
    }

    #[test]
    fn rejects_garbage() {
        let cw = [0x5Au8; CODEWORD_LEN];
        assert!(decode_block(&cw).is_err());
    }

    #[test]
    fn meta_roundtrip() {
        let m = Meta {
            total_len: 123456,
            crc: 0xDEADBEEF,
            name: "hello.txt".into(),
        };
        assert_eq!(Meta::decode(&m.encode()), Some(m));
    }

    #[test]
    fn assembler_out_of_order_and_duplicates() {
        let data: Vec<u8> = (0..1000u32).map(|x| (x * 7) as u8).collect();
        let blocks = blocks_for_file(&data, "x");
        let mut a = Assembler::new();
        assert!(!a.is_complete());
        for b in blocks.iter().rev() {
            a.accept(b.clone());
        }
        for b in blocks.iter() {
            assert_eq!(a.accept(b.clone()), Accept::Duplicate);
        }
        assert!(a.is_complete());
        assert_eq!(a.assemble().unwrap(), data);
    }

    #[test]
    fn empty_file() {
        let blocks = blocks_for_file(&[], "empty");
        assert_eq!(blocks.len(), 3);
        let mut a = Assembler::new();
        for b in blocks {
            a.accept(b);
        }
        assert!(a.is_complete());
        assert_eq!(a.assemble().unwrap(), Vec::<u8>::new());
    }
}
