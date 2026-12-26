//! Diagnostic values for research tools (feature `diag`). **Not a stable API**: the
//! layout may change with any release; nothing here changes a score.
//!
//! - [`twof_bands`]: the 2f comparison with, per block and per band of the ear model, the
//!   binaural detection probability `Pbin[k, n]` (BS.1387 §4.7, eqs 72–79) and the
//!   excitation levels of the channel that sets it. The block's detection probability is
//!   `1 − Π_k (1 − Pbin[k, n])` (eq 80), so the bands' shares can be read off directly.
//! - [`BAND_CENTRES`]: the 109 band centre frequencies of the FFT ear model.
//! - [`Fft`]: the crate's radix-2 FFT (for band splitting in research tools).

use crate::peaq::{self, Input};
use crate::twof::Detail;
use crate::Error;

pub use crate::fft::{Complex, Fft};

/// Band centre frequencies of the 2f ear model, Hz (109 bands, BS.1387 Table 6).
pub const BAND_CENTRES: [f64; peaq::Z] = peaq::bands::FC;

/// Number of ear-model bands.
pub const BANDS: usize = peaq::Z;

/// One block of [`twof_bands`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BandBlock {
    /// `Pbin[k, n]` per band (max over channels).
    pub p: Vec<f32>,
    /// Reference excitation level `er` (dB) of the channel that sets `Pbin`, per band.
    pub er: Vec<f32>,
    /// Test excitation level `et` (dB) of that channel, per band.
    pub et: Vec<f32>,
}

/// 2f of an interleaved pair (as [`crate::twof::detail`]) and, per block, the per-band values.
///
/// # Errors
/// As [`crate::twof::score`].
pub fn twof_bands(
    reference: &[f32],
    test: &[f32],
    sample_rate: u32,
    channels: usize,
) -> Result<(Detail, Vec<BandBlock>), Error> {
    crate::twof::check(sample_rate, channels)?;
    let len = (reference.len() / channels).min(test.len() / channels);
    if len < 2048 {
        return Err(Error::TooShort(len));
    }
    let b = peaq::blocks_of(
        Input::Interleaved(reference, channels),
        Input::Interleaved(test, channels),
    )?;
    let z = BANDS;
    let blocks = b
        .bands
        .chunks_exact(z)
        .map(|c| BandBlock {
            p: c.iter().map(|v| v.0).collect(),
            er: c.iter().map(|v| v.1).collect(),
            et: c.iter().map(|v| v.2).collect(),
        })
        .collect();
    Ok((Detail::new(b), blocks))
}
