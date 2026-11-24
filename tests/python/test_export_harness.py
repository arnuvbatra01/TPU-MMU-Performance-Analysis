"""Acceptance test 11 (exports) plus harness / perfmodel checks."""
from __future__ import annotations

import re
import shutil
import subprocess

import numpy as np
import pytest

from MNIST import compiler, export, golden, harness, layout, perfmodel
from MNIST import config as C

HEX16 = re.compile(r"^[0-9a-f]{16}$")


@pytest.fixture(scope="module")
def exported(tmp_path_factory, q):
    out = tmp_path_factory.mktemp("artifacts")
    manifest = export.export_all(harness.configs(), q, out=out, mirror=out / "mirror",
                                 verbose=False)
    return out, manifest


def test_11_headers_compile(exported, tmp_path):
    gcc = shutil.which("gcc")
    if gcc is None:
        pytest.skip("gcc not installed")
    out, _ = exported
    src = tmp_path / "t.c"
    src.write_text('#include "weights.h"\n#include "inputs.h"\n#include "program.h"\n'
                   '#include "tpu_regs.h"\n'
                   "int main(void) { return W_BLOB[0] + labels[0] + golden_logits[0][0]"
                   " + X_BATCHES[0][0] + (int)TPU_CONFIGS[TPU_DEMO_CONFIG_INDEX].B"
                   " + (int)TPU_CONFIGS[0].infer_xfers[TPU_CONFIGS[0].n_infer_xfers - 1].bytes"
                   " + (int)TPU_REG_OUT_HI(1) + (int)TPU_CTRL_START; }\n")
    r = subprocess.run([gcc, "-std=c99", "-Wall", "-c", "-I", str(out), str(src),
                        "-o", str(tmp_path / "t.o")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "warning" not in r.stderr, r.stderr


def test_program_h_transfer_lists_and_register_map(exported, q):
    """Spec 1.1.0: program.h lists what the ARM pushes; tpu_regs.h mirrors config.REGS."""
    out, manifest = exported
    ph = (out / "program.h").read_text()
    # P = 100: PRELOAD pushes the pinned tiles then the biases; INFER the batch then the rest
    assert "2, {{0, 0, 6400}, {0, 51200, 320}}, 2, {{1, 0, 6272}, {0, 6400, 44800}}}" in ph
    # demo (P = 800, B = 1): the whole blob in one transfer, then one padded image per run
    assert "1, {{0, 0, 51520}}, 1, {{1, 0, 832}}}" in ph
    assert "#define TPU_MAX_STREAM_BYTES 57472" in ph
    for cfg in manifest["configs"]:
        c = compiler.compile(cfg["P"], cfg["prefetch"], cfg["B"], q)
        assert cfg["stream_infer"] == [list(s) for s in c.stats["stream_infer"]]
        assert cfg["stream_preload"] == [list(s) for s in c.stats["stream_preload"]]
    rh = (out / "tpu_regs.h").read_text()
    assert C.SPEC_VERSION in rh
    for name, off in C.REGS.items():
        assert any(line.split() == ["#define", f"TPU_REG_{name}", f"0x{off:02X}u"]
                   for line in rh.splitlines()), name


def test_11_mem_files_are_16_hex_digits(exported):
    out, _ = exported
    mems = list(out.rglob("*.mem"))
    assert len(mems) >= 19 + 2 + 8
    for p in mems:
        lines = p.read_text().splitlines()
        assert lines, p
        bad = [ln for ln in lines if not HEX16.match(ln)]
        assert not bad, f"{p.name}: {bad[:3]}"


def test_exported_contents(exported, q, blob, test_set):
    out, manifest = exported
    assert manifest["spec_version"] == C.SPEC_VERSION
    assert len(manifest["configs"]) == 19
    # wblob.mem == blob; weights.h carries it and the version
    assert layout.from_words(layout.read_mem(out / "wblob.mem")) == blob
    wh = (out / "weights.h").read_text()
    assert "W_BLOB_BYTES 51520" in wh and C.SPEC_VERSION in wh
    assert "__attribute__((aligned(64)))" in wh
    # every program .mem equals the compiler's output
    for cfg in harness.configs():
        c = compiler.compile(cfg.P, cfg.prefetch, cfg.B, q)
        words = [int(w) for w in layout.read_mem(out / f"prog_{cfg.id}.mem")]
        assert words == c.preload + c.infer
    ph = (out / "program.h").read_text()
    assert "PROG_DEMO_PC_INFER 5" in ph and "TPU_N_CONFIGS 19" in ph
    # inputs: 125 batches of 6,272 B; golden logits match
    x = test_set[2][:C.N_INPUT_IMAGES]
    bin_ = (out / "inputs.bin").read_bytes()
    assert len(bin_) == 125 * 6272
    assert bin_[:6272] == layout.pack_batch(x[:8], 8)
    assert layout.from_words(layout.read_mem(out / "xbatch0.mem")) == bin_[:6272]
    ih = (out / "inputs.h").read_text()
    assert "X_BATCHES[125][6272]" in ih and "golden_logits[1000][16]" in ih


def test_golden_vectors(exported, q, x64):
    out, _ = exported
    z = np.load(out / "golden_vectors.npz")
    h_acc, h, l_acc, logits = golden.mlp(x64, q)
    for k, v in dict(x=x64, h_acc=h_acc, h=h, logit_acc=l_acc, logits=logits).items():
        assert (z[k] == v).all(), k
    assert str(z["spec_version"]) == C.SPEC_VERSION and int(z["s1"]) == q.s1
    g = out / "golden"
    assert (layout.read_mem(g / "logits.mem").size == 2 * len(x64))
    lw = layout.from_words(layout.read_mem(g / "logits.mem"))
    assert (np.frombuffer(lw, np.int8).reshape(-1, 16) == logits).all()
    aw = layout.from_words(layout.read_mem(g / "h_acc.mem"))
    assert (np.frombuffer(aw, "<i4").reshape(-1, 64) == h_acc).all()
    mirror = out / "mirror"
    assert (mirror / "wblob.mem").exists() and (mirror / "golden" / "h.mem").exists()


# ---------------------------------------------------------------- harness
def test_parse_lines_ignores_noise():
    good = ",".join(["p000_pf1_b8", "0", "1", "8", "1", "1000", "970", "0",
                     "100", "50", "10", "20", "50", "7184000"])
    lines = ["boot banner", "CSV,cfg_id,P,prefetch", f"CSV,{good}", "debug: x=3",
             f"CSV,{good}", "DONE", f"CSV,{good}"]
    rows, done = harness.parse_lines(lines)
    assert done and len(rows) == 2 and rows[0]["P"] == 0 and rows[0]["ddr_bytes"] == 7184000
    with pytest.raises(ValueError):
        harness.parse_lines(["CSV,a,b"])


def test_csv_round_trip_and_figures(tmp_path):
    rows = harness.fake_results(n_images=64)
    assert len(rows) == 18 * len(C.THROTTLES)
    assert all(r["ddr_bytes"] == harness.predicted_ddr_bytes(r) for r in rows)
    p = tmp_path / "r.csv"
    harness.write_csv(rows, p)
    assert harness.read_csv(p) == rows
    rows[0] = {**rows[0], "bitexact_fail": 3}
    with pytest.warns(UserWarning, match="bitexact_fail"):
        paths = harness.figures(rows, out_dir=tmp_path / "fig", fake=True)
    assert len(paths) == 8 and all(x.stat().st_size > 0 for x in paths)


def test_perfmodel_trends(q):
    def total(P, pf, thr):
        return perfmodel.predict_cycles(compiler.compile(P, pf, 8, q).infer, thr)["cycles_total"]
    for thr in (1, 4, 16):
        assert total(800, True, thr) <= total(400, True, thr) <= total(0, True, thr)
        assert total(0, True, thr) <= total(0, False, thr)
    assert total(0, True, 1) < total(0, True, 16)
    c = perfmodel.predict_cycles(compiler.compile(800, True, 8, q).infer, 1)
    assert c["cycles_active"] == 800 * 8
