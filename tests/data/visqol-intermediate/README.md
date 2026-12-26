# ViSQOL v3 audio-mode intermediate outputs

Reference values for the stage-by-stage tests of `sori_metrics::visqol`. They are the public
fields of the result object of `visqol-python` 3.8.0, which was only **run**; the field names
come from `dir()` on that object, and the source code of `visqol-python` and of Google's ViSQOL
was not read. No audio is committed, only numbers.

## Settings

| | |
|---|---|
| Tool | `visqol-python` 3.8.0 (PyPI), Python 3.13, numpy 2.5, scipy 1.18, soundfile 0.14, numba 0.68 |
| Call | `VisqolApi().create(mode="audio")`, then `measure_from_arrays(ref.mean(axis=1), deg.mean(axis=1), sample_rate=48000)` |
| `create` arguments | `mode="audio"`, `search_window=60`, `use_unscaled_speech=False`, lattice model off, global alignment and realignment on |
| Model | `visqol/model/libsvm_nu_svr_model.txt` of the package, sha256 `1e8246ed33bf36dc5c859351f7110f2cd31f98661989715c0fcf974ec48d3e2e` — the same file as in Google's repository and in this crate's `data/visqol/` |
| Sample rate | 48 kHz for reference and test (originals at 48 kHz, decodes decoded straight to 48 kHz by ffmpeg) |
| Channels | mean of the two channels (the synthetic pairs are mono) |
| Spectrogram | 32 gammatone bands from 50 Hz (`num_bands = 32`, `min_freq = 50.0`) |
| Patches | 30 frames of 20 ms = 0.6 s |

## Pairs (this copy: 49)

- **23 public music items × 2 decodes = 46.**
  - `<item>.sori64`: sori-mp3 at 64 kbit/s CBR (the author's MP3 encoder); the md5 of each MP3
    is in `coded-md5.txt`.
  - `<item>.opus128`: ffmpeg 6.1.1 `-c:a libopus -b:a 128k` (VBR).
  - Alignment: original resampled to 48 kHz; decode decoded to 48 kHz by ffmpeg, shifted by the
    lag of the cross-correlation maximum, cut to the original's length, no gain matching,
    clipped to ±1, float WAV.
  - The development data set also holds one speech item (2 pairs); it is left out here.
- **3 synthetic pairs** (mono, 48 kHz; noise from xorshift32 instead of numpy's generator so that
  the tests can rebuild them exactly):
  - `syn-identical`: reference = test = sines at 220/440/1000/3000/8000 Hz (amplitudes
    .08/.05/.04/.02/.01) + uniform noise 0.01 (seed 1), 5 s.
  - `syn-sine-noise`: reference = 1 kHz sine, amplitude 0.1; test = reference + white noise 20 dB
    below the sine's RMS (seed 2), 5 s.
  - `syn-pad-silence`: reference = the `syn-identical` signal; test = 0.5 s silence + reference +
    0.5 s silence (6 s).
  - xorshift32: `s ^= s << 13; s ^= s >> 17; s ^= s << 5` (32 bits), value = `s / 2^31 − 1`.

## Files

| File | Content |
|---|---|
| `pairs.tsv` | per pair: `ref_md5`, `deg_md5`, frames, channels, `lag`, `moslqo`, `vnsim`, number of patches |
| `bands.tsv` | pair × 32 bands: `center_freq`, `fvnsim`, `fvnsim10`, `fstdnsim`, `fvdegenergy` |
| `patches.tsv` | pair × patch: start and end times of reference and test patches (s), `similarity` |
| `json/<pair>.json` | all of the above plus, per patch, the 32-band `freq_band_means`, `freq_band_stddevs`, `freq_band_deg_energy`, and the list of result fields |
| `coded-md5.txt` | md5 of the sori-mp3 64 kbit/s MP3 files |

Numbers are Python `repr` (full round-trip precision). The md5 values are of the sample data
(interleaved little-endian float32), not of the WAV file bytes, which change from run to run
because of a time-stamped PEAK chunk.

## Reproducibility

Two runs on the same input differ in 27 of 117 039 floating-point values, by at most 2.7e-14
(`moslqo`); structure, patch times and md5 values are identical.

## Relations seen in the outputs (observations, not source)

On every pair (difference 0 or ≤ 1e-15):

- `vnsim` is the mean of the 32 band values `fvnsim`.
- `fvnsim[b]` is the mean over patches of `freq_band_means[b]`; `fvdegenergy[b]` likewise of
  `freq_band_deg_energy[b]`.
- `fvnsim10[b]` is the mean of the lowest ⌊patches / 10⌋ (at least 1) patch values
  `freq_band_means[b]`.
- A patch's `similarity` is the mean of its 32 `freq_band_means`.
- `fstdnsim` is not as simple (within 0.007 of the pooled standard deviation); it is often 0.
- Reference patches start at 0.28 s and follow every 0.6 s. For `syn-pad-silence` the test patch
  times equal the reference times, so reported test times appear to be on the time axis after
  global alignment; its `moslqo` (4.7317) is close to that of identical signals (4.7321).
- Range: `moslqo` 2.28 to 4.73 on the public pairs, 3.38 for `syn-sine-noise`.
