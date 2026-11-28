//! 16-bit PCM WAV encoder and `SoundFont` 2.04 (`.sf2`) builder (requires `alloc`).

use alloc::vec::Vec;

use crate::parse::{Error, Result, Sample, WebfootAudio};
use crate::{MIXER_SAMPLE_RATE_HZ, ROOT_KEY};

/// Maximum total decoded 16-bit PCM bytes allowed in a single export (32 MiB).
///
/// Prevents memory-amplification attacks via aliased or oversized sample pointers.
pub const MAX_TOTAL_PCM_BYTES: usize = 32 * 1024 * 1024;

/// Maximum accepted WAV sample rate in Hz (`192,000 Hz`).
pub const MAX_WAV_SAMPLE_RATE_HZ: u32 = 192_000;

/// Maximum byte length of the `INAM` `SoundFont` bank name (per SF2 2.04 specification).
pub const SF2_MAX_INAM_BYTES: usize = 255;

/// RIFF WAVE header size in bytes (12-byte RIFF header + 24-byte `fmt ` + 8-byte `data` header).
const WAV_HEADER_BYTES: usize = 44;

/// Byte size of the WAVE format header after the 8-byte RIFF prefix (`4 + 24 + 8`).
const WAV_RIFF_OVERHEAD: u32 = 36;

/// Number of zero-padding samples appended after each sample in the SF2 `smpl` pool.
const SF2_SAMPLE_PAD: u32 = 46;

/// Zero-padding bytes appended after each sample (`46 * 2`).
const SF2_SAMPLE_PAD_BYTES: [u8; 92] = [0u8; 92];

/// SF2 generator opcode for `instrument` (`41`).
const SF2_GEN_INSTRUMENT: u16 = 41;

/// SF2 generator opcode for `sampleID` (`53`).
const SF2_GEN_SAMPLE_ID: u16 = 53;

/// SF2 generator opcode for `sampleModes` (`54`).
const SF2_GEN_SAMPLE_MODES: u16 = 54;

/// Encodes a Webfoot signed 8-bit PCM [`Sample`] as a 16-bit signed mono PCM RIFF WAVE file.
///
/// A `sample_rate` of `0` falls back to [`MIXER_SAMPLE_RATE_HZ`] (`16,000 Hz`).
///
/// # Errors
/// - [`Error::InvalidSampleRate`] if `sample_rate > MAX_WAV_SAMPLE_RATE_HZ`.
/// - [`Error::AllocationLimitExceeded`] if the expanded 16-bit PCM exceeds [`MAX_TOTAL_PCM_BYTES`].
/// - [`Error::SizeOverflow`] if RIFF chunk sizes overflow 32-bit bounds.
pub fn export_wav(sample: &Sample<'_>, sample_rate: u32) -> Result<Vec<u8>> {
    let rate = if sample_rate == 0 {
        MIXER_SAMPLE_RATE_HZ
    } else {
        sample_rate
    };
    if rate > MAX_WAV_SAMPLE_RATE_HZ {
        return Err(Error::InvalidSampleRate(rate));
    }

    let data_bytes = sample.pcm.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
    if data_bytes > MAX_TOTAL_PCM_BYTES {
        return Err(Error::AllocationLimitExceeded {
            requested: data_bytes,
            limit: MAX_TOTAL_PCM_BYTES,
        });
    }
    let data_bytes_u32 = u32::try_from(data_bytes).map_err(|_| Error::SizeOverflow)?;
    let riff_size = WAV_RIFF_OVERHEAD
        .checked_add(data_bytes_u32)
        .ok_or(Error::SizeOverflow)?;
    let byte_rate = rate.checked_mul(2).ok_or(Error::SizeOverflow)?;
    let total_len = WAV_HEADER_BYTES
        .checked_add(data_bytes)
        .ok_or(Error::SizeOverflow)?;

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");

    // fmt chunk (PCM, mono, 16-bit)
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());

    // data chunk
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes_u32.to_le_bytes());
    append_pcm8_to_pcm16(&mut out, sample.pcm)?;
    Ok(out)
}

/// Encodes a [`Sample`] as a 16-bit mono WAV at its native descriptor sample rate
/// (`sample.header.sample_rate`).
///
/// # Errors
/// Propagates any error from [`export_wav`].
pub fn export_wav_native(sample: &Sample<'_>) -> Result<Vec<u8>> {
    export_wav(sample, u32::from(sample.header.sample_rate))
}

struct UniqueSample<'a> {
    rom_offset: u32,
    pcm: &'a [u8],
    start: u32,
    end: u32,
}

struct ShdrEntry {
    bank_idx: u16,
    prog_idx: u16,
    start: u32,
    end: u32,
    loop_start: u32,
    loop_end: u32,
    sample_rate: u32,
    looped: bool,
}

/// Builds a `SoundFont` 2.04 (`.sf2`) bank containing all samples across all sample tables in `audio`.
///
/// Each sample is exposed as its own GM preset with monotonic, collision-free numbering
/// (`bank = idx / 128`, `program = idx % 128`), preserving its exact native `sample_rate` in
/// `shdr`, root key 60 (Middle C), and loop points when [`crate::SampleHeader::is_looped`] is
/// true. Bidirectional (ping-pong) samples are emitted with forward loop mode (`sampleModes = 1`)
/// as `SoundFont` 2.04 does not define a native bidirectional loop generator.
///
/// Identical `(rom_offset, len)` sample payloads are deduplicated in the `smpl` pool, `INAM` is
/// truncated to at most [`SF2_MAX_INAM_BYTES`] bytes on a UTF-8 boundary, and total `smpl` size
/// is capped at [`MAX_TOTAL_PCM_BYTES`].
///
/// # Errors
/// - [`Error::EmptyBank`] if `audio` contains no non-empty samples.
/// - [`Error::AllocationLimitExceeded`] if the deduplicated `smpl` pool exceeds [`MAX_TOTAL_PCM_BYTES`].
/// - [`Error::TableLimitExceeded`] if preset or generator counts exceed 16-bit SF2 limits.
/// - [`Error::SizeOverflow`] if any RIFF/SF2 chunk size overflows 32-bit bounds.
pub fn build_sf2(audio: &WebfootAudio<'_>, bank_name: &str) -> Result<Vec<u8>> {
    let mut unique_samples: Vec<UniqueSample<'_>> = Vec::new();
    let mut entries: Vec<ShdrEntry> = Vec::new();
    let mut cursor_samples: u32 = 0;
    let mut total_smpl_bytes: usize = 0;
    let mut total_igens: usize = 0;

    // Pass 1: Deduplicate sample payloads by (rom_offset, len), enforce caps, collect metadata.
    for (t_idx, tbl) in audio.sample_tables().iter().enumerate() {
        for s_idx in 0..usize::from(tbl.sample_count) {
            let Some(sample) = audio.table_sample(t_idx, s_idx) else {
                continue;
            };
            let pcm_len = sample.pcm.len();
            if pcm_len == 0 {
                continue;
            }
            let len_u32 = u32::try_from(pcm_len).map_err(|_| Error::SizeOverflow)?;

            let (start, end) = if let Some(existing) = unique_samples
                .iter()
                .find(|u| u.rom_offset == sample.rom_offset && u.pcm.len() == pcm_len)
            {
                (existing.start, existing.end)
            } else {
                let added_bytes = pcm_len
                    .checked_add(SF2_SAMPLE_PAD as usize)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or(Error::SizeOverflow)?;
                let next_smpl_bytes = total_smpl_bytes
                    .checked_add(added_bytes)
                    .ok_or(Error::SizeOverflow)?;
                if next_smpl_bytes > MAX_TOTAL_PCM_BYTES {
                    return Err(Error::AllocationLimitExceeded {
                        requested: next_smpl_bytes,
                        limit: MAX_TOTAL_PCM_BYTES,
                    });
                }
                total_smpl_bytes = next_smpl_bytes;

                let s_start = cursor_samples;
                let s_end = s_start.checked_add(len_u32).ok_or(Error::SizeOverflow)?;
                cursor_samples = s_end
                    .checked_add(SF2_SAMPLE_PAD)
                    .ok_or(Error::SizeOverflow)?;

                unique_samples.push(UniqueSample {
                    rom_offset: sample.rom_offset,
                    pcm: sample.pcm,
                    start: s_start,
                    end: s_end,
                });
                (s_start, s_end)
            };

            let (loop_start, loop_end, looped) = if sample.header.is_looped()
                && usize::from(sample.header.loop_start) < pcm_len
            {
                let ls = start
                    .checked_add(u32::from(sample.header.loop_start))
                    .ok_or(Error::SizeOverflow)?;
                (ls, end, true)
            } else {
                (start, end, false)
            };

            let sample_rate = if sample.header.sample_rate == 0 {
                MIXER_SAMPLE_RATE_HZ
            } else {
                u32::from(sample.header.sample_rate)
            };

            let global_idx = entries.len();
            let bank_idx =
                u16::try_from(global_idx / 128).map_err(|_| Error::TableLimitExceeded)?;
            let prog_idx = u16::try_from(global_idx % 128).map_err(|_| Error::TableLimitExceeded)?;
            total_igens = total_igens
                .checked_add(if looped { 2 } else { 1 })
                .ok_or(Error::TableLimitExceeded)?;

            entries.push(ShdrEntry {
                bank_idx,
                prog_idx,
                start,
                end,
                loop_start,
                loop_end,
                sample_rate,
                looped,
            });
        }
    }

    if entries.is_empty() {
        return Err(Error::EmptyBank);
    }
    if entries.len() >= usize::from(u16::MAX) || total_igens >= usize::from(u16::MAX) {
        return Err(Error::TableLimitExceeded);
    }

    // Pass 2: Precompute exact byte sizes for single-allocation streaming assembly.
    let raw_name = if bank_name.is_empty() {
        "WebfootAudio"
    } else {
        bank_name
    };
    let name = truncate_utf8(raw_name, SF2_MAX_INAM_BYTES);

    let isng_payload_len = zstr_even_len("EMU8000");
    let inam_payload_len = zstr_even_len(name);
    let info_body_len = (8usize + 4)
        .checked_add(8 + isng_payload_len)
        .and_then(|v| v.checked_add(8 + inam_payload_len))
        .ok_or(Error::SizeOverflow)?;

    let smpl_bytes_u32 = u32::try_from(total_smpl_bytes).map_err(|_| Error::SizeOverflow)?;
    let sdta_body_len = 8usize
        .checked_add(total_smpl_bytes)
        .ok_or(Error::SizeOverflow)?;

    let pdta = PdtaSizes::compute(entries.len(), total_igens)?;

    let info_list_size = u32::try_from(4usize.checked_add(info_body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;
    let sdta_list_size = u32::try_from(4usize.checked_add(sdta_body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;
    let pdta_list_size = u32::try_from(4usize.checked_add(pdta.body_len).ok_or(Error::SizeOverflow)?)
        .map_err(|_| Error::SizeOverflow)?;

    let sfbk_len = 4usize
        .checked_add(12 + info_body_len)
        .and_then(|v| v.checked_add(12 + sdta_body_len))
        .and_then(|v| v.checked_add(12 + pdta.body_len))
        .ok_or(Error::SizeOverflow)?;
    let sfbk_len_u32 = u32::try_from(sfbk_len).map_err(|_| Error::SizeOverflow)?;
    let total_file_len = 8usize.checked_add(sfbk_len).ok_or(Error::SizeOverflow)?;

    // Pass 3: Single allocation — stream RIFF sfbk directly into `out`.
    let mut out = Vec::with_capacity(total_file_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&sfbk_len_u32.to_le_bytes());
    out.extend_from_slice(b"sfbk");

    // INFO LIST (SoundFont 2.04)
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&info_list_size.to_le_bytes());
    out.extend_from_slice(b"INFO");
    write_subchunk(&mut out, *b"ifil", &[2, 0, 4, 0])?;
    write_zstr_subchunk(&mut out, *b"isng", "EMU8000")?;
    write_zstr_subchunk(&mut out, *b"INAM", name)?;

    // sdta LIST -> smpl subchunk (written directly, zero intermediate copies)
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&sdta_list_size.to_le_bytes());
    out.extend_from_slice(b"sdta");
    out.extend_from_slice(b"smpl");
    out.extend_from_slice(&smpl_bytes_u32.to_le_bytes());
    for u in &unique_samples {
        append_pcm8_to_pcm16(&mut out, u.pcm)?;
        out.extend_from_slice(&SF2_SAMPLE_PAD_BYTES);
    }

    // pdta LIST
    out.extend_from_slice(b"LIST");
    out.extend_from_slice(&pdta_list_size.to_le_bytes());
    out.extend_from_slice(b"pdta");
    write_pdta_subchunks(&mut out, &entries, &pdta)?;

    Ok(out)
}

struct PdtaSizes {
    phdr: usize,
    pbag: usize,
    pmod: usize,
    pgen: usize,
    inst: usize,
    ibag: usize,
    imod: usize,
    igen: usize,
    shdr: usize,
    body_len: usize,
}

impl PdtaSizes {
    fn compute(entry_count: usize, total_igens: usize) -> Result<Self> {
        let n1 = entry_count.checked_add(1).ok_or(Error::SizeOverflow)?;
        let phdr = n1.checked_mul(38).ok_or(Error::SizeOverflow)?;
        let pbag = n1.checked_mul(4).ok_or(Error::SizeOverflow)?;
        let pmod = 10usize;
        let pgen = n1.checked_mul(4).ok_or(Error::SizeOverflow)?;
        let inst = n1.checked_mul(22).ok_or(Error::SizeOverflow)?;
        let ibag = n1.checked_mul(4).ok_or(Error::SizeOverflow)?;
        let imod = 10usize;
        let igen = total_igens
            .checked_add(1)
            .and_then(|v| v.checked_mul(4))
            .ok_or(Error::SizeOverflow)?;
        let shdr = n1.checked_mul(46).ok_or(Error::SizeOverflow)?;

        let body_len = (9usize * 8)
            .checked_add(phdr)
            .and_then(|v| v.checked_add(pbag))
            .and_then(|v| v.checked_add(pmod))
            .and_then(|v| v.checked_add(pgen))
            .and_then(|v| v.checked_add(inst))
            .and_then(|v| v.checked_add(ibag))
            .and_then(|v| v.checked_add(imod))
            .and_then(|v| v.checked_add(igen))
            .and_then(|v| v.checked_add(shdr))
            .ok_or(Error::SizeOverflow)?;

        Ok(Self {
            phdr,
            pbag,
            pmod,
            pgen,
            inst,
            ibag,
            imod,
            igen,
            shdr,
            body_len,
        })
    }
}

fn write_pdta_subchunks(out: &mut Vec<u8>, entries: &[ShdrEntry], sz: &PdtaSizes) -> Result<()> {
    let n = entries.len();
    let count_u16 = u16::try_from(n).map_err(|_| Error::TableLimitExceeded)?;

    // phdr
    write_chunk_header(out, *b"phdr", sz.phdr)?;
    for (idx, e) in entries.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        push_name20(out, b"P", idx);
        out.extend_from_slice(&e.prog_idx.to_le_bytes());
        out.extend_from_slice(&e.bank_idx.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
        out.extend_from_slice(&[0u8; 12]);
    }
    push_fixed20(out, b"EOP");
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);

    // pbag
    write_chunk_header(out, *b"pbag", sz.pbag)?;
    for idx in 0..n {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        out.extend_from_slice(&idx_u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&count_u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    // pmod
    write_chunk_header(out, *b"pmod", sz.pmod)?;
    out.extend_from_slice(&[0u8; 10]);

    // pgen
    write_chunk_header(out, *b"pgen", sz.pgen)?;
    for idx in 0..n {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        out.extend_from_slice(&SF2_GEN_INSTRUMENT.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 4]);

    // inst
    write_chunk_header(out, *b"inst", sz.inst)?;
    for idx in 0..n {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        push_name20(out, b"I", idx);
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    push_fixed20(out, b"EOI");
    out.extend_from_slice(&count_u16.to_le_bytes());

    // ibag
    write_chunk_header(out, *b"ibag", sz.ibag)?;
    let mut igen_idx: u16 = 0;
    for e in entries {
        out.extend_from_slice(&igen_idx.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        let step: u16 = if e.looped { 2 } else { 1 };
        igen_idx = igen_idx
            .checked_add(step)
            .ok_or(Error::TableLimitExceeded)?;
    }
    out.extend_from_slice(&igen_idx.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());

    // imod
    write_chunk_header(out, *b"imod", sz.imod)?;
    out.extend_from_slice(&[0u8; 10]);

    // igen
    write_chunk_header(out, *b"igen", sz.igen)?;
    for (idx, e) in entries.iter().enumerate() {
        let idx_u16 = u16::try_from(idx).map_err(|_| Error::TableLimitExceeded)?;
        if e.looped {
            out.extend_from_slice(&SF2_GEN_SAMPLE_MODES.to_le_bytes());
            out.extend_from_slice(&1u16.to_le_bytes());
        }
        out.extend_from_slice(&SF2_GEN_SAMPLE_ID.to_le_bytes());
        out.extend_from_slice(&idx_u16.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 4]);

    // shdr
    write_chunk_header(out, *b"shdr", sz.shdr)?;
    for (idx, e) in entries.iter().enumerate() {
        push_name20(out, b"S", idx);
        out.extend_from_slice(&e.start.to_le_bytes());
        out.extend_from_slice(&e.end.to_le_bytes());
        out.extend_from_slice(&e.loop_start.to_le_bytes());
        out.extend_from_slice(&e.loop_end.to_le_bytes());
        out.extend_from_slice(&e.sample_rate.to_le_bytes());
        out.push(ROOT_KEY);
        out.push(0); // chPitchCorrection
        out.extend_from_slice(&0u16.to_le_bytes()); // wSampleLink
        out.extend_from_slice(&1u16.to_le_bytes()); // sfSampleType = monoSample
    }
    push_fixed20(out, b"EOS");
    out.extend_from_slice(&[0u8; 26]);

    Ok(())
}

/// Auto-vectorizable signed 8-bit PCM to little-endian 16-bit PCM expansion (`s16 = (s8 as i16) << 8`).
fn append_pcm8_to_pcm16(out: &mut Vec<u8>, pcm: &[u8]) -> Result<()> {
    let base = out.len();
    let add_bytes = pcm.len().checked_mul(2).ok_or(Error::SizeOverflow)?;
    let new_len = base.checked_add(add_bytes).ok_or(Error::SizeOverflow)?;
    out.resize(new_len, 0);
    for (dst, &src) in out[base..].chunks_exact_mut(2).zip(pcm) {
        dst[0] = 0;
        dst[1] = src;
    }
    Ok(())
}

#[inline]
fn write_chunk_header(out: &mut Vec<u8>, tag: [u8; 4], len: usize) -> Result<()> {
    let len_u32 = u32::try_from(len).map_err(|_| Error::SizeOverflow)?;
    out.extend_from_slice(&tag);
    out.extend_from_slice(&len_u32.to_le_bytes());
    Ok(())
}

#[inline]
fn write_subchunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) -> Result<()> {
    write_chunk_header(out, tag, payload.len())?;
    out.extend_from_slice(payload);
    if (payload.len() & 1) != 0 {
        out.push(0);
    }
    Ok(())
}

#[inline]
fn zstr_even_len(s: &str) -> usize {
    let with_nul = s.len() + 1;
    with_nul + (with_nul & 1)
}

#[inline]
fn write_zstr_subchunk(out: &mut Vec<u8>, tag: [u8; 4], s: &str) -> Result<()> {
    let even_len = zstr_even_len(s);
    write_chunk_header(out, tag, even_len)?;
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    if ((s.len() + 1) & 1) != 0 {
        out.push(0);
    }
    Ok(())
}

#[inline]
fn truncate_utf8(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn push_fixed20(out: &mut Vec<u8>, s: &[u8]) {
    let mut buf = [0u8; 20];
    let n = s.len().min(19);
    buf[..n].copy_from_slice(&s[..n]);
    out.extend_from_slice(&buf);
}

fn push_name20(out: &mut Vec<u8>, prefix: &[u8], idx: usize) {
    let mut buf = [0u8; 20];
    let p_len = prefix.len().min(4);
    buf[..p_len].copy_from_slice(&prefix[..p_len]);
    let mut tmp = [0u8; 20];
    let mut v = idx;
    let mut d = 0usize;
    if v == 0 {
        tmp[0] = b'0';
        d = 1;
    } else {
        while v > 0 && d < tmp.len() {
            let digit = (v % 10) as u8;
            tmp[d] = b'0' + digit;
            v /= 10;
            d += 1;
        }
    }
    let mut pos = p_len;
    while d > 0 && pos < 19 {
        d -= 1;
        buf[pos] = tmp[d];
        pos += 1;
    }
    out.extend_from_slice(&buf);
}
