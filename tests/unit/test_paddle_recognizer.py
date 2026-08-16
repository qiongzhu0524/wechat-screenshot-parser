import pytest

from chat_parser.recognition.paddle import parse_paddle_result


def test_parse_paddle_result_orders_lines_and_averages_confidence():
    result = {
        "rec_texts": ["第二行", "第一行", "右侧"],
        "rec_scores": [0.8, 0.9, 0.7],
        "rec_boxes": [
            [10, 40, 90, 60],
            [10, 10, 90, 30],
            [110, 10, 170, 30],
        ],
    }

    text, confidence, lines = parse_paddle_result([result])

    assert text == "第一行 右侧\n第二行"
    assert confidence == pytest.approx(0.8)
    assert [line["text"] for line in lines] == ["第一行", "右侧", "第二行"]


def test_parse_paddle_result_unwraps_real_result_envelope():
    text, confidence, lines = parse_paddle_result([
        {
            "res": {
                "rec_texts": ["我是测试用户"],
                "rec_scores": [0.9999],
                "rec_boxes": [[30, 28, 263, 80]],
            }
        }
    ])

    assert text == "我是测试用户"
    assert confidence == pytest.approx(0.9999)
    assert lines[0]["bbox"] == [30, 28, 263, 80]


def test_parse_paddle_result_handles_no_text():
    text, confidence, lines = parse_paddle_result([
        {"rec_texts": [], "rec_scores": [], "rec_boxes": []}
    ])

    assert text == ""
    assert confidence == 0.0
    assert lines == []
