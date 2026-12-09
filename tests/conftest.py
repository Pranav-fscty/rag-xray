import pytest

from xray.config import AdapterConfig, HardwareConfig, Settings


@pytest.fixture
def settings(tmp_path):
    def make(**kw):
        base = dict(target_url="http://target", cache_path=tmp_path / "cache.sqlite", runs_dir=tmp_path / "runs",
                    rps=1000, concurrency=8, max_retries=2, backoff_base_s=0.01, timeout_s=5, adapter=AdapterConfig(),
                    hardware=HardwareConfig())  # never the operator's machine from a local xray.toml
        return Settings(**{**base, **kw})
    return make
