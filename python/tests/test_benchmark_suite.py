"""Unit tests for the native benchmark inventory."""

from pathlib import Path


def test_case_ids_respects_component_source_backend(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    from benchmarks import suite

    monkeypatch.setattr(suite, "HERE", tmp_path)
    folder = tmp_path / "perf" / "components" / "nested"
    folder.mkdir(parents=True)
    (folder / "shared.h").write_text('ATV_COMPONENT("shared", w, expr);')
    (folder / "pair.cpp").write_text('ATV_COMPONENT("pair", w, expr);')
    (folder / "bias.cu").write_text('ATV_COMPONENT("bias", w, expr);')
    (folder / "driver.cpp").write_text('ATV_PERF_CASE(s, {"md.explicit-cuda", Backend::cuda})')

    ids, wrong = suite.case_ids()
    assert not wrong
    assert ids == {
        "component.shared-cpu",
        "component.shared-cuda",
        "component.pair-cpu",
        "component.bias-cuda",
        "md.explicit-cuda",
    }
