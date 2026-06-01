import pytest
from starlette.testclient import TestClient

import app as app_module
from registry import EngineRegistry
from engines.echo_engine import EchoEngine


@pytest.fixture
def client():
    app_module.REGISTRY = EngineRegistry([EchoEngine()])
    return TestClient(app_module.app)


@pytest.fixture
def client_failing():
    app_module.REGISTRY = EngineRegistry([EchoEngine(fail=True)])
    return TestClient(app_module.app)


@pytest.fixture
def client_empty():
    app_module.REGISTRY = EngineRegistry([EchoEngine(empty=True)])
    return TestClient(app_module.app)
