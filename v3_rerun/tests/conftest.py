def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end CPU smoke test (about a minute)")
