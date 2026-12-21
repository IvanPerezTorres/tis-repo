"""Check the archived study and the outputs of make_all.py."""
import hashlib
from pathlib import Path

import numpy as np

from common import ca, config
from figS1_S6_phase_polar import mean_density


def main():
    root = Path(__file__).resolve().parents[1]
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Data checksum mismatch: {name}")
    archive = root / "data" / "published"
    if ca.records_path() != archive / "records.csv" or ca.phases_path() != archive / "spike_phases.npz":
        raise ValueError("Check input overrides. This test expects the bundled data.")
    d = ca.load_records()
    counts = d.groupby(["cell_id", "target_hz"]).size()
    if len(counts) != 117 or not counts.eq(15).all() or d.rid.nunique() != 1755:
        raise ValueError("Expected 39 neurons × 3 targets × 15 recordings")
    with np.load(ca.phases_path(), allow_pickle=False) as phases:
        plv = [abs(np.exp(1j * phases[f"r{i}"].astype(float)).mean()) for i in d.rid]
        np.testing.assert_allclose(plv, d.plv, atol=1e-12, rtol=0)
        np.testing.assert_allclose(mean_density(d, phases).mean(), 1.0, atol=1e-12)
    out = config.RESULTS_DIR / "figures"
    for prefix in ("figure", "figureS"):
        for i in range(1, 8):
            for ext, header in (("png", b"\x89PNG"), ("pdf", b"%PDF")):
                files = list(out.glob(f"{prefix}{i}_*.{ext}"))
                if len(files) != 1 or not files[0].read_bytes().startswith(header):
                    raise ValueError(f"Expected one {ext} for {prefix}{i}, found {files}")
    print("Verified data checksums, 1755 recordings and 14 PNG/PDF pairs.")


if __name__ == "__main__":
    main()
