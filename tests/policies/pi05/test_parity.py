"""
Compare our pi0.5 with LeRobot's on the real ``lerobot/pi05_base`` weights.

Needs a reference file from ``scripts/pi05_reference.py`` (see its docstring) and ~15 GB RAM, so
it runs on the GPU machine and is skipped elsewhere. Set ``PI05_REFERENCE`` to use another path.
"""

import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the vla extra: make setup-vla")
pytest.importorskip("transformers", reason="needs the vla extra: make setup-vla")

from clumsy.policies.pi05 import (  # noqa: E402
    Pi05Batch,
    Pi05Config,
    Pi05Policy,
    download_pi05_base,
    load_pi05_base,
)

REFERENCE = Path(os.environ.get("PI05_REFERENCE", "outputs/pi05_reference.pt"))

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not REFERENCE.exists(), reason=f"no reference file at {REFERENCE}"),
]


def test_matches_lerobot_reference() -> None:
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = torch.load(REFERENCE)
    with torch.device(device):
        model = Pi05Policy(Pi05Config())
    load_pi05_base(model, download_pi05_base())
    model.freeze_backbone()
    model.eval()
    batch = Pi05Batch(
        images=ref["images"],
        tokens=ref["tokens"],
        token_mask=ref["token_mask"],
        actions=ref["actions"],
    ).to(device)

    with torch.no_grad():
        errors = model.flow_matching_errors(batch, ref["noise"].to(device), ref["time"].to(device))

    torch.testing.assert_close(errors.cpu(), ref["errors"], rtol=1e-3, atol=1e-4)
