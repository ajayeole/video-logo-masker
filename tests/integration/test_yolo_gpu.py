import json
import os
import sys
from pathlib import Path

import pytest

from video_logo_masker.cli.commands import main


@pytest.mark.gpu
def test_yolo_fp16_cuda_publishes_validated_video(tmp_path, capsys):
    path = os.environ.get("VLM_TEST_CHECKPOINT")
    if not path or not Path(path).is_file():
        pytest.skip("Set VLM_TEST_CHECKPOINT to a real local logo checkpoint")
    if sys.platform != "linux":
        pytest.skip("Requires a Linux NVIDIA host")
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("av")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from video_logo_masker.video.synthetic import generate_synthetic

    source, output = tmp_path / "source.mp4", tmp_path / "masked.mp4"
    generate_synthetic(source, vfr=True, audio=True, audio_delay_ms=100)
    config = tmp_path / "gpu.yaml"
    config.write_text(json.dumps({
        "detection": {
            "backend": "yolo", "device": "cuda", "half": True,
            "checkpoint": str(Path(path).resolve()),
        },
        "video": {"validation_tolerance_ms": 0},
    }))
    assert main([
        "--config", str(config), "benchmark", "--input", str(source),
        "--output", str(output), "--tracking",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["validated"] and report["half"] and report["device"] == "cuda:0"
    assert 0 < report["detector_calls"] <= report["frames_processed"]
    assert report["peak_vram_bytes"] > 0
    assert output.is_file()


@pytest.mark.gpu
def test_sam2_cuda_processes_local_prompt_and_resets_between_videos(tmp_path):
    path = os.environ.get("VLM_TEST_SAM2_CHECKPOINT")
    if not path or not Path(path).is_file():
        pytest.skip("Set VLM_TEST_SAM2_CHECKPOINT to the official local SAM2.1 Tiny checkpoint")
    if sys.platform != "linux":
        pytest.skip("Requires a Linux NVIDIA host")
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    pytest.importorskip("av")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    from video_logo_masker.core.exceptions import ModelError
    from video_logo_masker.segmentation.sam2 import Sam2Segmenter
    from video_logo_masker.video.decoder import PyAVVideoReader
    from video_logo_masker.video.synthetic import generate_synthetic

    source = tmp_path / "fixture.mp4"
    annotations = generate_synthetic(source)
    reader = PyAVVideoReader()
    reader.open(source)
    try:
        metadata = reader.get_metadata()
        first, second = reader.read_next(), reader.read_next()
        assert first is not None and second is not None
    finally:
        reader.close()

    segmenter = Sam2Segmenter(Path(path).resolve(), "cuda:0")
    prompt = annotations[0].logos[0].bbox
    try:
        segmenter.initialize_video(metadata)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats()
        result = segmenter.refine_bbox(second, prompt)
        assert torch.cuda.max_memory_allocated() > 0
        if result is not None:
            assert result.clipped(second.width, second.height) == result
        with pytest.raises(ModelError, match="ordered source frames"):
            segmenter.refine_bbox(first, prompt)
        segmenter.initialize_video(metadata)
        segmenter.refine_bbox(first, prompt)
    finally:
        segmenter.close()
