use std::hint::black_box;
use std::time::Instant;

use webfoot_audio::{
    build_sf2, detect, export_wav_native, parse, AccuracySynth, PatternIter, Sample, SampleHeader,
    StudioSynth, WebfootVoice, FP14_ONE, GBA_ROM_BASE, HARDWARE_SAMPLE_RATE_HZ, PITCH_TABLE,
};

fn bench_samples<F: FnMut()>(name: &str, frames: usize, iters: usize, mut f: F) {
    for _ in 0..50 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let ns_per_iter = elapsed.as_nanos() as f64 / iters as f64;
    let msamples_per_sec = ((iters * frames) as f64 / elapsed.as_secs_f64()) / 1_000_000.0;
    println!("{name:<52} {ns_per_iter:10.2} ns/iter ({msamples_per_sec:8.2} MSamples/sec)");
}

fn bench_throughput<F: FnMut()>(name: &str, bytes_per_iter: usize, iters: usize, mut f: F) {
    for _ in 0..5 {
        f();
    }
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let elapsed = start.elapsed();
    let us_per_iter = elapsed.as_secs_f64() * 1_000_000.0 / iters as f64;
    let mib_per_sec =
        ((iters * bytes_per_iter) as f64 / (1024.0 * 1024.0)) / elapsed.as_secs_f64();
    println!("{name:<52} {us_per_iter:10.2} us/iter ({mib_per_sec:8.2} MiB/s)");
}

fn build_synthetic_16mib_rom() -> Vec<u8> {
    let mut rom = vec![0u8; 16 * 1024 * 1024];

    // Place pitch table + hw literal pool + 16 samples + 1 RevB song near the end of ROM.
    let base = 15 * 1024 * 1024;
    for (i, &val) in PITCH_TABLE.iter().enumerate() {
        let off = base + i * 4;
        rom[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    let hw = base + 0x0400;
    rom[hw..hw + 4].copy_from_slice(&0x0400_0080u32.to_le_bytes());
    rom[hw + 4..hw + 8].copy_from_slice(&0x0000_9A0Eu32.to_le_bytes());
    rom[hw + 8..hw + 12].copy_from_slice(&0x0000_B660u32.to_le_bytes());

    let sample_count = 16usize;
    let sample_len = 4096usize;
    let pcm_base = base + 0x1000;
    let tbl_off = pcm_base + sample_count * sample_len;

    for i in 0..sample_count {
        let p_off = pcm_base + i * sample_len;
        for j in 0..sample_len {
            rom[p_off + j] = (((j % 32) as i8 - 16) * 8) as u8;
        }
        let d_off = tbl_off + i * 12;
        rom[d_off..d_off + 4].copy_from_slice(&(GBA_ROM_BASE + p_off as u32).to_le_bytes());
        rom[d_off + 4] = if i % 2 == 0 { 0x01 } else { 0x03 };
        rom[d_off + 5] = 0;
        rom[d_off + 6..d_off + 8].copy_from_slice(&64u16.to_le_bytes());
        rom[d_off + 8..d_off + 10].copy_from_slice(&(sample_len as u16).to_le_bytes());
        rom[d_off + 10..d_off + 12].copy_from_slice(&16_000u16.to_le_bytes());
    }

    let mlut_off = tbl_off + 0x0400;
    let mask_lut: [u8; 14] = [
        0x07, 0x01, 0x04, 0x08, 0x0F, 0x10, 0x20, 0x40, 0x80, 0x03, 0x05, 0x09, 0x0B, 0x0D,
    ];
    rom[mlut_off..mlut_off + 14].copy_from_slice(&mask_lut);

    let pat_off = mlut_off + 0x20;
    rom[pat_off] = 4;
    rom[pat_off + 1..pat_off + 6].copy_from_slice(&[0x21, 60, 0, 64, 0x00]);
    rom[pat_off + 6..pat_off + 9].copy_from_slice(&[0x00, 0x00, 0x00]);

    let pat_tbl_off = mlut_off + 0x40;
    rom[pat_tbl_off..pat_tbl_off + 4]
        .copy_from_slice(&(GBA_ROM_BASE + pat_off as u32).to_le_bytes());

    let olst_off = mlut_off + 0x50;
    rom[olst_off] = 0;
    rom[olst_off + 1] = 0xFF;

    let song_off = mlut_off + 0x60;
    rom[song_off..song_off + 4]
        .copy_from_slice(&(GBA_ROM_BASE + pat_tbl_off as u32).to_le_bytes());
    rom[song_off + 4..song_off + 8]
        .copy_from_slice(&(GBA_ROM_BASE + olst_off as u32).to_le_bytes());
    rom[song_off + 8..song_off + 12]
        .copy_from_slice(&(GBA_ROM_BASE + tbl_off as u32).to_le_bytes());
    rom[song_off + 12..song_off + 16]
        .copy_from_slice(&(GBA_ROM_BASE + mlut_off as u32).to_le_bytes());
    rom[song_off + 16] = 125;
    rom[song_off + 17] = 6;
    rom[song_off + 18..song_off + 20].copy_from_slice(&0u16.to_le_bytes());

    rom
}

fn main() {
    println!("=== webfoot-audio Performance Benchmarks ===");
    let rom = build_synthetic_16mib_rom();

    bench_throughput("detect (16 MiB ROM)", rom.len(), 200, || {
        black_box(detect(black_box(&rom)));
    });

    bench_throughput("parse (16 MiB ROM, 16 samples)", rom.len(), 50, || {
        let parsed = parse(black_box(&rom));
        let _ = black_box(parsed);
    });

    if let Ok(audio) = parse(&rom) {
        if let Some(s0) = audio.table_sample(0, 0) {
            bench_throughput("export_wav_native (4 KiB PCM8)", s0.pcm.len(), 20_000, || {
                let _ = black_box(export_wav_native(black_box(&s0)));
            });
        }
        bench_throughput("build_sf2 (16 samples, 64 KiB PCM)", 65_536, 2_000, || {
            let _ = black_box(build_sf2(black_box(&audio), "BenchBank"));
        });
    }

    // PatternIter decode throughput
    let mask_lut: [u8; 14] = [
        0x07, 0x01, 0x04, 0x08, 0x0F, 0x10, 0x20, 0x40, 0x80, 0x03, 0x05, 0x09, 0x0B, 0x0D,
    ];
    let mut pat = Vec::with_capacity(4096);
    pat.push(64);
    for _ in 0..64 {
        for ch in 1u8..=8 {
            pat.extend_from_slice(&[0x20 | ch, 60, 1, 64]);
        }
        pat.push(0x00);
    }
    bench_throughput("PatternIter decode (2,113 bytes)", pat.len(), 50_000, || {
        let count = PatternIter::new(black_box(&pat), mask_lut).count();
        black_box(count);
    });

    // Synth benchmarks
    let pcm: Vec<u8> = (0i32..4096).map(|i| (((i % 32) - 16) * 8) as u8).collect();
    let sample = Sample {
        header: SampleHeader {
            pcm_ptr: GBA_ROM_BASE,
            flags: 0x01,
            reserved: 0,
            loop_start: 64,
            length: pcm.len() as u16,
            sample_rate: 16_000,
        },
        rom_offset: 0,
        pcm: &pcm,
    };

    let synth = AccuracySynth::new(HARDWARE_SAMPLE_RATE_HZ);
    let mut acc_l = vec![0i16; 1024];
    let mut acc_r = vec![0i16; 1024];
    let mut out_l = vec![0i16; 1024];
    let mut out_r = vec![0i16; 1024];
    let iters = 50_000usize;

    bench_samples("AccuracySynth::mix_voice (fwd loop, 1024f)", 1024, iters, || {
        let mut voice = WebfootVoice::with_raw_params(FP14_ONE, 64, 0, 64, true, false);
        synth.mix_voice(black_box(&sample), &mut voice, &mut acc_l, &mut acc_r, true);
        black_box((&acc_l, &acc_r));
    });

    bench_samples("AccuracySynth::mix_voice (ping-pong, 1024f)", 1024, iters, || {
        let mut voice = WebfootVoice::with_raw_params(0x5555, 64, -16, 64, true, true);
        synth.mix_voice(black_box(&sample), &mut voice, &mut acc_l, &mut acc_r, true);
        black_box((&acc_l, &acc_r));
    });

    bench_samples("AccuracySynth::finalize_i16_stereo (1024f)", 1024, iters, || {
        AccuracySynth::finalize_i16_stereo(
            black_box(&acc_l),
            black_box(&acc_r),
            &mut out_l,
            &mut out_r,
        );
        black_box((&out_l, &out_r));
    });

    let studio = StudioSynth::new(48_000);
    let mut f_l = vec![0.0f32; 1024];
    let mut f_r = vec![0.0f32; 1024];
    bench_samples("StudioSynth::render_voice_f32 (48k stereo, 1024f)", 1024, 20_000, || {
        let mut pos = 0.0f64;
        f_l.fill(0.0);
        f_r.fill(0.0);
        studio.render_voice_f32(
            black_box(&sample),
            &mut pos,
            black_box(16_000.0),
            64,
            0,
            &mut f_l,
            &mut f_r,
        );
        black_box((&f_l, &f_r));
    });
}
