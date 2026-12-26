//! `ViSQOL` of one channel (`visqol::score_channel`).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]

use sori_metrics::visqol;

/// A short music-like stereo pair: `same` makes L = R in both signals.
fn pair(same: bool) -> (Vec<f32>, Vec<f32>) {
    let n = 48_000 * 3;
    let mut st = 5u32;
    let mut rnd = move || {
        st = st.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(st >> 8) / f64::from(1u32 << 24) - 0.5
    };
    let (mut r, mut t) = (Vec::with_capacity(2 * n), Vec::with_capacity(2 * n));
    for i in 0..n {
        let x = i as f64 / 48_000.0;
        let l = 0.3 * (2.0 * std::f64::consts::PI * 440.0 * x).sin()
            + 0.1 * (2.0 * std::f64::consts::PI * 3_520.0 * x).sin();
        let rr = if same {
            l
        } else {
            0.25 * (2.0 * std::f64::consts::PI * 660.0 * x).sin()
        };
        let (nl, nr) = (3e-4 * rnd(), 3e-4 * rnd());
        r.push(l as f32);
        r.push(rr as f32);
        t.push((l + nl) as f32);
        t.push((rr + if same { nl } else { 30.0 * nr }) as f32);
    }
    (r, t)
}

#[test]
fn equal_channels_give_the_mono_score() {
    let (r, t) = pair(true);
    let mono = sori_metrics::visqol_score(&r, &t, 48_000, 2).unwrap();
    for c in 0..2 {
        let v = visqol::score_channel(&r, &t, 48_000, 2, c).unwrap();
        assert!(
            (v.moslqo - mono.moslqo).abs() < 1e-12,
            "{c}: {} vs {}",
            v.moslqo,
            mono.moslqo
        );
        assert_eq!(v.fvnsim.len(), mono.fvnsim.len());
    }
}

#[test]
fn channels_are_scored_apart() {
    let (r, t) = pair(false);
    let l = visqol::score_channel(&r, &t, 48_000, 2, 0).unwrap().moslqo;
    let rr = visqol::score_channel(&r, &t, 48_000, 2, 1).unwrap().moslqo;
    assert!(l > rr, "the right channel has 30× the noise: L {l} R {rr}");
    assert!(visqol::score_channel(&r, &t, 48_000, 2, 2).is_err());
    assert!(visqol::score_channel(&r, &t, 44_100, 2, 0).is_err());
}
