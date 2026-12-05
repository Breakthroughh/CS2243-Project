import torch

from src import checkpoint


def test_atomic_roundtrip(tmp_path):
    path = tmp_path / "latest.pt"
    checkpoint.save(path, model=torch.nn.Linear(2, 2).state_dict(), step=3)
    checkpoint.save(path, model=torch.nn.Linear(2, 2).state_dict(), step=4)
    assert checkpoint.load(path)["step"] == 4
    assert [p.name for p in tmp_path.iterdir()] == ["latest.pt"]


def test_save_commits_only_after_atomic_replace(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    commits = []
    monkeypatch.setattr(checkpoint, "on_save", [lambda: commits.append(checkpoint.load(path)["step"])])
    checkpoint.save(path, step=3)
    assert commits == [3]
    def fail(*args, **kwargs):
        raise OSError("write failed")
    monkeypatch.setattr(torch, "save", fail)
    import pytest
    with pytest.raises(OSError, match="write failed"):
        checkpoint.save(path, step=4)
    assert checkpoint.load(path)["step"] == 3
    assert commits == [3]
