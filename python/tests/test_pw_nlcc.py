"""Scalar XML core density validation at the public provider boundary."""

from pathlib import Path

import pytest
from atomiverse._binding import _cpp, extension_available

pytestmark = pytest.mark.skipif(
    not extension_available() or not hasattr(_cpp, "PW"),
    reason="extension built without ATV_BUILD_PW",
)
SI = Path(__file__).resolve().parents[2] / "regressions/pw/nlcc/Si.upf"


def test_upf_accepts_declared_core():
    from atomiverse.pw import UpfPseudopotential

    provider = UpfPseudopotential(str(SI))
    assert provider.atomic_number == 14
    assert provider.valence == 4


@pytest.mark.parametrize("fault", ["undeclared", "missing", "duplicate"])
def test_upf_rejects_inconsistent_core(tmp_path, fault):
    from atomiverse.pw import UpfPseudopotential

    text = SI.read_text()
    block = text[text.index("<PP_NLCC") : text.index("</PP_NLCC>") + len("</PP_NLCC>")]
    if fault == "undeclared":
        text = text.replace('core_correction="T"', 'core_correction="F"')
    else:
        text = text.replace(block, "" if fault == "missing" else block + "\n" + block)
    path = tmp_path / "Si.upf"
    path.write_text(text)
    with pytest.raises(ValueError, match="PP_NLCC"):
        UpfPseudopotential(str(path))
