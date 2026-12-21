"""Cross-language numerical frontend parity; run from repository root."""
import json
import subprocess
import numpy as np
from streaming_features import extract_raw

cases = json.loads(subprocess.check_output(["node", "tools/test_streaming_engine.cjs", "--dump-features"], text=True))
for case in cases:
    js = np.asarray(case["features"], dtype=np.float32).reshape(-1, 80)
    py = extract_raw(np.asarray(case["waveform"], dtype=np.float32), case["rate"])
    assert js.shape == py.shape, (case["rate"], len(case["waveform"]), js.shape, py.shape)
    np.testing.assert_allclose(js, py, atol=3e-4, rtol=1e-5)
print(f"Python/JavaScript frontend parity: {len(cases)} cases passed.")
