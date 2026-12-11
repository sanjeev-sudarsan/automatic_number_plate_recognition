from eval.ocr_metrics import (
    OCRExample,
    edit_distance,
    summarize_by_line_type,
    summarize_ocr_metrics,
)


def test_edit_distance_handles_basic_cases():
    # Arrange
    a = "KA01AB1234"
    b = "KA01AB1234"
    c = "KA01AB1235"

    # Act
    exact = edit_distance(a, b)
    one_off = edit_distance(a, c)

    # Assert
    assert exact == 0
    assert one_off == 1


def test_summarize_ocr_metrics_computes_expected_values():
    # Arrange
    examples = [
        OCRExample(gt_text="KA01AB1234", pred_text="KA01AB1234", line_type="1-line"),
        OCRExample(gt_text="MH12CD5678", pred_text="MH12CD567B", line_type="1-line"),
        OCRExample(gt_text="DL5SAA0001", pred_text="DL5SAA0211", line_type="2-line"),
    ]

    # Act
    summary = summarize_ocr_metrics(examples)

    # Assert
    assert summary.n_samples == 3
    assert summary.exact_match_accuracy == 1 / 3
    assert summary.off_by_1_rate == 1 / 3
    assert summary.off_by_2_rate == 1 / 3
    assert summary.cer > 0


def test_summarize_by_line_type_splits_metrics():
    # Arrange
    examples = [
        OCRExample(gt_text="A", pred_text="A", line_type="1-line"),
        OCRExample(gt_text="B", pred_text="C", line_type="2-line"),
    ]

    # Act
    summary = summarize_by_line_type(examples)

    # Assert
    assert set(summary.keys()) == {"1-line", "2-line"}
    assert summary["1-line"].exact_match_accuracy == 1.0
    assert summary["2-line"].exact_match_accuracy == 0.0
