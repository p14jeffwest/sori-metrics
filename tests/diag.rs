//! The `diag` per-band values agree with the scores (feature `diag`).
#![cfg(feature = "diag")]
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use sori_metrics::diag;

fn tone(n: usize, f: f64, a: f64) -> Vec<f32> {
    (0..n)
        .flat_map(|i| {
            let v = (a * (2.0 * std::f64::consts::PI * f * i as f64 / 48_000.0).sin()) as f32;
            [v, 0.8 * v]
        })
        .collect()
}

#[test]
fn band_values_rebuild_the_block_detection() {
    let r = tone(48_000, 1_000.0, 0.3);
    let mut st = 7u32;
    let t: Vec<f32> = r
        .iter()
        .map(|&v| {
            st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            v + (f64::from(st >> 8) / f64::from(1u32 << 24) - 0.5) as f32 * 0.01
        })
        .collect();
    let (d, bands) = diag::twof_bands(&r, &t, 48_000, 2).unwrap();
    assert_eq!(d, sori_metrics::twof::detail(&r, &t, 48_000, 2).unwrap());
    assert_eq!(bands.len(), d.len());
    assert!(d.blocks().any(|b| b.distorted), "the noise is audible");
    for (b, bb) in d.blocks().zip(&bands) {
        assert_eq!(bb.p.len(), diag::BANDS);
        let keep: f64 = bb.p.iter().map(|&p| 1.0 - f64::from(p)).product();
        assert!((1.0 - keep - b.detection).abs() < 1e-5, "block {}", b.index);
    }
    assert!(diag::BAND_CENTRES.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn fft_inverts_by_conjugation() {
    let n = 1024;
    let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 - 50.0).collect();
    let f = diag::Fft::new(n);
    let mut b: Vec<diag::Complex> = x.iter().map(|&v| (v, 0.0)).collect();
    f.forward(&mut b);
    for v in &mut b {
        v.1 = -v.1;
    }
    f.forward(&mut b);
    for (a, v) in x.iter().zip(&b) {
        assert!((a - v.0 / n as f64).abs() < 1e-9);
    }
}
