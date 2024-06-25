import audiomux


def test_package_exposes_version() -> None:
    assert isinstance(audiomux.__version__, str)
    assert audiomux.__version__
