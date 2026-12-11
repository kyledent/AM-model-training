from __future__ import annotations

import sys
import typing

import pytest

import am_model_training.main
from am_model_training.cli import infer, refine, train

if typing.TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, typing.Any]]:
    """Replace train() and infer() with recorders of their keyword arguments."""
    recorded: dict[str, dict[str, typing.Any]] = {}

    def recorder(name: str) -> typing.Callable[..., None]:
        def record(**kwargs: typing.Any) -> None:
            recorded[name] = kwargs

        return record

    monkeypatch.setattr(am_model_training.main, "train", recorder("train"))
    monkeypatch.setattr(am_model_training.main, "infer", recorder("infer"))
    return recorded


def _csv(path: Path) -> Path:
    path.write_text("image,label\n/a/image.tif,/a/label.tif\n")
    return path


def _run(monkeypatch: pytest.MonkeyPatch, module: typing.Any, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv])
    module.parse_arguments(module.create_parser())


def test_refine_cli(
    calls: dict[str, dict[str, typing.Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv = _csv(tmp_path / "train.csv")
    val = _csv(tmp_path / "val.csv")
    out = tmp_path / "out"
    _run(
        monkeypatch,
        refine,
        [
            "-p",
            str(csv),
            "-v",
            str(val),
            "-w",
            "model.pth",
            "-o",
            str(out),
            "-e",
            "3",
            "--save-all",
            "--cpu",
        ],
    )
    kwargs = calls["train"]
    assert out.is_dir()
    assert kwargs["output_path"] == out
    assert kwargs["csv"] == (csv, val)
    assert kwargs["max_epochs"] == 3
    assert kwargs["frozen_epochs"] == 0
    assert str(kwargs["weights_path"]) == "model.pth"
    assert kwargs["save_all_models"] is True
    assert kwargs["cpu_only"] is True


def test_train_cli_validation_split(
    calls: dict[str, dict[str, typing.Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv = _csv(tmp_path / "train.csv")
    out = tmp_path / "out"
    _run(monkeypatch, train, ["-p", str(csv), "-o", str(out), "-s", "0.3"])
    kwargs = calls["train"]
    assert kwargs["output_path"] == out
    assert kwargs["csv"] == csv
    assert kwargs["validation_split"] == 0.3
    assert kwargs["save_all_models"] is False


def test_infer_cli(
    calls: dict[str, dict[str, typing.Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    csv = _csv(tmp_path / "images.csv")
    out = tmp_path / "out"
    _run(monkeypatch, infer, ["-p", str(csv), "-w", "model.pth", "-o", str(out)])
    kwargs = calls["infer"]
    assert kwargs["output_path"] == out
    assert kwargs["csv"] == csv
