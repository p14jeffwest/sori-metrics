#!/usr/bin/env python3
"""Score reference/test WAV pairs with external reference tools and with this crate.

The README's comparisons with Google's ViSQOL C++ program and with GstPEAQ were made this way.
The external programs are only run; their source code is not needed or read.

usage:
  compare-reference-tools.py visqol  PAIRS.tsv OUT.tsv --cpp PATH/TO/bazel-bin/visqol [--no-python]
  compare-reference-tools.py gstpeaq PAIRS.tsv OUT.tsv [--gst-plugin-path DIR]

PAIRS.tsv holds one `reference<TAB>test` line per pair (48 kHz WAV, same length; the README's
pairs were 16-bit for ViSQOL and float for GstPEAQ). Build this crate's examples first:
  cargo build --release --examples

visqol  : Google ViSQOL C++ (`--batch_input_csv`, default audio mode), `visqol-python`
          (pip install visqol-python==3.8.0 soundfile; audio mode, mono mean, search window 60,
          skipped with --no-python) and `examples/visqol` of this crate.
gstpeaq : GstPEAQ's GStreamer element `peaq` with console-output (Basic Version MOVs printed per
          pair: Total NMRB, ADBB, AvgModDiff1B) and `examples/twof` of this crate. 2f from the
          GstPEAQ MOVs uses the published regression of Kastner and Herre (2019).

Both write OUT.tsv (one line per pair) and print medians and maxima of the differences.
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
import tempfile

EX = os.path.join(os.environ.get("CARGO_TARGET_DIR", "target"), "release", "examples")


def read_pairs(path):
    pairs = []
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line and not line.startswith("#"):
            ref, test = line.split("\t")[:2]
            pairs.append((ref, test))
    return pairs


def summary(name, a, b):
    d = [abs(x - y) for x, y in zip(a, b)]
    print(f"{name}: n {len(d)}  |d| median {statistics.median(d):.4g}  max {max(d):.4g}")


def crate_batch(example, pairs):
    with tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False) as f:
        f.writelines(f"{r}\t{t}\n" for r, t in pairs)
    out = subprocess.run([os.path.join(EX, example), "--batch", f.name],
                         check=True, capture_output=True, text=True).stdout
    os.unlink(f.name)
    return [line.split("\t") for line in out.splitlines()]


def visqol(args):
    pairs = read_pairs(args.pairs)
    with tempfile.TemporaryDirectory() as tmp:
        batch, res = os.path.join(tmp, "batch.csv"), os.path.join(tmp, "results.csv")
        with open(batch, "w") as f:
            f.write("reference,degraded\n")
            f.writelines(f"{os.path.abspath(r)},{os.path.abspath(t)}\n" for r, t in pairs)
        # The C++ program finds its model file relative to the repository root. abspath, not
        # realpath: bazel-bin is a symlink into Bazel's cache, and a relative --cpp must still
        # resolve after the working directory changes.
        cpp_bin = os.path.abspath(args.cpp)
        root = os.path.dirname(os.path.dirname(cpp_bin))
        subprocess.run([cpp_bin, "--batch_input_csv", batch, "--results_csv", res],
                       check=True, cwd=root)
        cpp = {os.path.abspath(r["degraded"].strip()): float(r["moslqo"])
               for r in csv.DictReader(open(res))}
    cpp = [cpp[os.path.abspath(t)] for _, t in pairs]
    ours = [float(r[0]) for r in crate_batch("visqol", pairs)]
    py = [float("nan")] * len(pairs)
    if not args.no_python:
        import soundfile as sf
        from visqol import VisqolApi

        api = VisqolApi()
        api.create(mode="audio", search_window=60)
        for i, (r, t) in enumerate(pairs):
            a, _ = sf.read(r, always_2d=True)
            b, _ = sf.read(t, always_2d=True)
            py[i] = api.measure_from_arrays(a.mean(axis=1), b.mean(axis=1), sample_rate=48000).moslqo
    with open(args.out, "w") as f:
        f.write("# reference\ttest\tgoogle_cpp\tvisqol_python\tsori_metrics\n")
        for (r, t), c, p, o in zip(pairs, cpp, py, ours):
            f.write(f"{r}\t{t}\t{c!r}\t{p!r}\t{o!r}\n")
    summary("sori-metrics vs C++", ours, cpp)
    if not args.no_python:
        summary("visqol-python vs C++", py, cpp)


def mms(amd1, adb):
    x = -0.0282 * amd1 - 0.8628
    return min(100.0, max(0.0, 56.1345 / (1 + x * x) - 27.1451 * adb + 86.3515))


def gstpeaq(args):
    pairs = read_pairs(args.pairs)
    env = dict(os.environ)
    if args.gst_plugin_path:
        env["GST_PLUGIN_PATH"] = args.gst_plugin_path
    gst = []
    for r, t in pairs:
        out = subprocess.run(
            ["gst-launch-1.0", "-q", "peaq", "name=p", "console-output=true",
             "filesrc", f"location={r}", "!", "wavparse", "!", "audioconvert", "!", "p.ref",
             "filesrc", f"location={t}", "!", "wavparse", "!", "audioconvert", "!", "p.test"],
            check=True, capture_output=True, text=True, env=env).stdout
        mov = {}
        for line in out.splitlines():  # e.g. "      Total NMRB: -11.173748"
            name, sep, value = line.partition(":")
            if sep and name.strip() in ("Total NMRB", "ADBB", "AvgModDiff1B"):
                mov[name.strip().replace(" ", "")] = float(value)
        gst.append(mov)
    ours = crate_batch("twof", pairs)  # mushra, adb, avg_mod_diff1, ..., total_nmr
    with open(args.out, "w") as f:
        f.write("# reference\ttest\ttotnmr_db\tadb\tavg_mod_diff1\tmushra"
                "\tgst_totnmr_db\tgst_adb\tgst_avg_mod_diff1\tgst_mushra\n")
        for (r, t), o, g in zip(pairs, ours, gst):
            f.write("\t".join([r, t, o[4], o[1], o[2], o[0], repr(g["TotalNMRB"]), repr(g["ADBB"]),
                               repr(g["AvgModDiff1B"]), repr(mms(g["AvgModDiff1B"], g["ADBB"]))]) + "\n")
    summary("Total NMR (dB)", [float(o[4]) for o in ours], [g["TotalNMRB"] for g in gst])
    summary("2f (MUSHRA)", [float(o[0]) for o in ours],
            [mms(g["AvgModDiff1B"], g["ADBB"]) for g in gst])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="tool", required=True)
    v = sub.add_parser("visqol")
    v.add_argument("pairs"), v.add_argument("out")
    v.add_argument("--cpp", required=True, help="path to Google's built visqol binary")
    v.add_argument("--no-python", action="store_true")
    g = sub.add_parser("gstpeaq")
    g.add_argument("pairs"), g.add_argument("out")
    g.add_argument("--gst-plugin-path")
    args = ap.parse_args()
    {"visqol": visqol, "gstpeaq": gstpeaq}[args.tool](args)


if __name__ == "__main__":
    sys.exit(main())
