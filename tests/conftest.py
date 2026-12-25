import pytest

from agentvitals import Tracer


@pytest.fixture
def tracer(tmp_path):
    t = Tracer(tmp_path / "t.db")
    yield t
    t.store.close()


@pytest.fixture
def only_run(tracer):
    def get():
        runs = tracer.store.runs()
        assert len(runs) == 1
        return tracer.store.run(runs[0]["id"])
    return get
