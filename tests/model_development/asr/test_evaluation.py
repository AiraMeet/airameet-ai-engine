import json

from airameet_ai.model_development.asr.evaluation import read_manifest, run_evaluation


def test_manifest_duplicate_rejected(tmp_path):
    path = tmp_path / "test.jsonl"
    row = {"utterance_id": "x", "audio_path": "x.wav", "text": "x"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row))
    try:
        read_manifest(path)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate was accepted")


def test_resume_skips_successful_rows(tmp_path, monkeypatch):
    import numpy as np

    import airameet_ai.model_development.asr.evaluation as evaluation

    audio = tmp_path / "data" / "audio.wav"
    audio.parent.mkdir()
    audio.write_bytes(b"placeholder")
    manifest = tmp_path / "data" / "manifests" / "test.jsonl"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps({"utterance_id": "1", "audio_path": "audio.wav", "text": "Hi"})
        + "\n"
    )
    out = tmp_path / "out"
    out.mkdir()
    (out / "predictions.jsonl").write_text(
        json.dumps(
            {
                "utterance_id": "1",
                "prediction": "Hi",
                "reference": "Hi",
                "status": "success",
            }
        )
        + "\n"
    )
    calls = []
    monkeypatch.setattr(
        evaluation, "load_audio", lambda *_: (np.zeros(4, dtype=np.float32), 1.0)
    )
    score = run_evaluation(
        manifest,
        out,
        None,
        None,
        "cpu",
        resume=True,
        transcriber=lambda *_: calls.append(1),
    )
    assert calls == []
    assert score["dataset"]["successful"] == 1


def test_resume_processes_only_missing_and_failed_records(tmp_path, monkeypatch):
    import numpy as np

    import airameet_ai.model_development.asr.evaluation as evaluation

    data = tmp_path / "data"
    (data / "manifests").mkdir(parents=True)
    manifest = data / "manifests/test.jsonl"
    rows = [
        {"utterance_id": uid, "audio_path": f"{uid}.wav", "text": "hello"}
        for uid in ("done", "failed", "missing")
    ]
    manifest.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    output = tmp_path / "out"
    output.mkdir()
    existing = [
        {
            "utterance_id": "done",
            "prediction": "hello",
            "reference": "hello",
            "status": "success",
        },
        {
            "utterance_id": "failed",
            "prediction": "",
            "reference": "hello",
            "status": "failed",
        },
    ]
    (output / "predictions.jsonl").write_text(
        "\n".join(json.dumps(row) for row in existing) + "\n"
    )
    monkeypatch.setattr(
        evaluation, "load_audio", lambda *_: (np.zeros(16000, dtype=np.float32), 1.0)
    )
    calls = []
    result = run_evaluation(
        manifest,
        output,
        None,
        None,
        "cpu",
        resume=True,
        transcriber=lambda _a, _p, _m, _d, _c: calls.append(1) or "hello",
    )
    assert len(calls) == 2
    assert result["dataset"]["successful"] == 3
    assert (
        len(
            {
                json.loads(line)["utterance_id"]
                for line in (output / "predictions.jsonl").read_text().splitlines()
            }
        )
        == 3
    )


def test_eval_cli_keeps_complete_checkpoint_without_loading_model(
    tmp_path, monkeypatch
):
    import scripts.run_baseline_eval as cli

    manifest = tmp_path / "test.jsonl"
    prediction = {
        "utterance_id": "kept",
        "audio_path": "kept.wav",
        "prediction": "hello",
        "reference": "hello",
        "status": "success",
    }
    manifest.write_text(
        json.dumps({"utterance_id": "kept", "audio_path": "kept.wav", "text": "hello"})
        + "\n"
    )
    output = tmp_path / "checkpoints"
    output.mkdir()
    predictions_path = output / "predictions.jsonl"
    scorecard_path = output / "baseline_scorecard.json"
    predictions_path.write_text(json.dumps(prediction) + "\n")
    score = {
        "task": "AI-ASR-01",
        "model": "openai/whisper-medium",
        "decoding": {},
        "dataset": {"split": "test", "total_samples": 1, "successful": 1, "failed": 0},
        "metrics": {},
    }
    scorecard_path.write_text(json.dumps(score))
    metadata_path = output / "metadata.json"
    metadata_path.write_text(
        json.dumps({"task": "AI-ASR-01", "evaluation_source": "restored"})
    )
    before_predictions = predictions_path.read_bytes()
    before_scorecard = scorecard_path.read_bytes()
    before_metadata = metadata_path.read_bytes()
    monkeypatch.setattr(
        cli,
        "validate_model_directory",
        lambda *_: (_ for _ in ()).throw(AssertionError("model validation called")),
    )
    monkeypatch.setattr(
        cli,
        "load_whisper",
        lambda *_: (_ for _ in ()).throw(AssertionError("model loaded")),
    )
    assert (
        cli.main(["--manifest", str(manifest), "--output-dir", str(output), "--resume"])
        == 0
    )
    assert predictions_path.read_bytes() == before_predictions
    assert scorecard_path.read_bytes() == before_scorecard
    assert metadata_path.read_bytes() == before_metadata


def test_fresh_cli_runs_mocked_inference_and_writes_checkpoint(tmp_path, monkeypatch):
    import numpy as np

    import airameet_ai.model_development.asr.evaluation as evaluation
    import scripts.run_baseline_eval as cli
    from airameet_ai.model_development.asr.model_loader import REQUIRED_MODEL_FILES

    dataset = tmp_path / "dataset"
    (dataset / "manifests").mkdir(parents=True)
    (dataset / "audio.wav").write_bytes(b"mock audio path")
    manifest = dataset / "manifests" / "test.jsonl"
    manifest.write_text(
        json.dumps(
            {"utterance_id": "fresh", "audio_path": "audio.wav", "text": "hello"}
        )
        + "\n"
    )
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    for filename in REQUIRED_MODEL_FILES:
        (model_dir / filename).write_text("mock")
    output = tmp_path / "fresh-output"
    monkeypatch.setattr(cli, "load_whisper", lambda *_: (object(), object(), "cpu"))
    monkeypatch.setattr(
        evaluation,
        "load_audio",
        lambda *_: (np.zeros(16000, dtype=np.float32), 1.0),
    )
    real_run = evaluation.run_evaluation

    def mocked_run(*args, **kwargs):
        kwargs["transcriber"] = lambda *_: "hello"
        return real_run(*args, **kwargs)

    monkeypatch.setattr(cli, "run_evaluation", mocked_run)
    assert (
        cli.main(
            [
                "--manifest",
                str(manifest),
                "--output-dir",
                str(output),
                "--model-path",
                str(model_dir),
            ]
        )
        == 0
    )
    saved = json.loads((output / "predictions.jsonl").read_text().splitlines()[0])
    assert saved["utterance_id"] == "fresh" and saved["status"] == "success"
    assert (
        json.loads((output / "baseline_scorecard.json").read_text())["dataset"][
            "successful"
        ]
        == 1
    )
    assert (
        json.loads((output / "metadata.json").read_text())["evaluation_source"]
        == "recomputed"
    )


def test_corrupt_checkpoint_stops_without_loading_or_overwriting(tmp_path, monkeypatch):
    import scripts.run_baseline_eval as cli

    manifest = tmp_path / "test.jsonl"
    manifest.write_text(
        json.dumps({"utterance_id": "u", "audio_path": "u.wav", "text": "x"}) + "\n"
    )
    output = tmp_path / "corrupt"
    output.mkdir()
    predictions_path = output / "predictions.jsonl"
    predictions_path.write_text("not valid JSON\n")
    original = predictions_path.read_bytes()
    monkeypatch.setattr(
        cli,
        "load_whisper",
        lambda *_: (_ for _ in ()).throw(AssertionError("model loaded")),
    )
    assert cli.main(["--manifest", str(manifest), "--output-dir", str(output)]) == 2
    assert predictions_path.read_bytes() == original
