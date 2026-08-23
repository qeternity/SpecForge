import json

from specforge.utils import safe_conversations_generator


def test_safe_conversations_generator_preserves_preformatted_text(tmp_path):
    data_path = tmp_path / "preformatted.jsonl"
    expected_text = "<|im_start|>user\nHello<|im_end|>"
    data_path.write_text(
        json.dumps({"id": "sample-1", "text": expected_text}) + "\n",
        encoding="utf-8",
    )

    rows = list(safe_conversations_generator(data_path))

    assert rows == [{"id": "sample-1", "text": expected_text}]


def test_safe_conversations_generator_keeps_conversation_behavior(tmp_path):
    data_path = tmp_path / "conversations.jsonl"
    data_path.write_text(
        json.dumps(
            {
                "conversations": [
                    {
                        "role": "assistant",
                        "content": "Hello",
                        "metadata": {"source": "test"},
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rows = list(safe_conversations_generator(data_path))

    assert rows == [
        {
            "conversations": [
                {
                    "role": "assistant",
                    "content": "Hello",
                    "metadata": json.dumps({"source": "test"}),
                }
            ]
        }
    ]
