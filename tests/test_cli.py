import pytest

from audiomux.cli import build_parser, main


def test_info_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["info"]) == 0
    assert "audiomux" in capsys.readouterr().out


def test_tokenize_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["tokenize", "--duration", "0.1", "--codes", "16"]) == 0
    assert "tokens=" in capsys.readouterr().out


def test_generate_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["generate", "--tokens", "6", "--codes", "16"]) == 0
    assert "task=generate" in capsys.readouterr().out


def test_train_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["train", "--epochs", "3", "--codes", "16"]) == 0
    assert "loss_end=" in capsys.readouterr().out


def test_parser_builds() -> None:
    parser = build_parser()
    args = parser.parse_args(["tokenize", "--codes", "8"])
    assert args.command == "tokenize"
    assert args.codes == 8


def test_missing_command_returns_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 2
