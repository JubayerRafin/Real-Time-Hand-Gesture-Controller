from gesture_controller.evaluation.benchmark import _summary, markdown


def test_summary_statistics():
    s = _summary([10.0, 10.0, 10.0, 20.0])
    assert s["frames"] == 4
    assert s["mean_ms"] == 12.5
    assert s["p50_ms"] == 10.0
    assert s["max_ms"] == 20.0
    assert s["fps_mean"] == 80.0


def test_markdown_lists_every_core_count():
    stage = _summary([10.0, 12.0])
    run = {
        key: stage
        for key in (
            "preprocess",
            "landmarker_video_hand",
            "landmarker_video_no_hand",
            "landmarker_image_hand",
            "recognizer_video_hand",
            "classifier_rules",
            "stabiliser_engine",
            "overlay",
            "pipeline_hand",
        )
    }
    run["landmarker_video_hand"] = dict(stage, hand_found_rate=1.0)
    text = markdown({"runs": {"1": run, "4": run}})
    assert "1 core mean" in text and "4 cores mean" in text
    assert "| Pipeline throughput (FPS, mean) | 91 | 91 |" in text
    assert "100%" in text
