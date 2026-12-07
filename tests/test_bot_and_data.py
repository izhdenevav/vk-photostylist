from unittest.mock import MagicMock, patch

from vk_photostylist.data.download import _infer_style_from_text
from vk_photostylist.infer.styles import Style
from vk_photostylist.serving import vk_bot


def test_infer_style_from_text_rules():
    assert _infer_style_from_text("make it black and white") is Style.MONOCHROME
    assert _infer_style_from_text("add a subtle vignette") is Style.VIGNETTE
    assert _infer_style_from_text("turn into 8-bit pixel art") is Style.PIXELATE
    assert _infer_style_from_text("remove the guy in the background") is Style.DEFAULT


def test_vk_bot_handle_message_without_photo():
    vk_session = MagicMock()
    classifier = MagicMock()
    message = {"from_id": 123, "text": "сделай чб", "attachments": []}

    with patch.object(vk_bot, "send_reply") as mock_reply:
        vk_bot.handle_message(vk_session, message, classifier)

    mock_reply.assert_called_once()
    assert "фотограф" in mock_reply.call_args.args[2].lower()
    classifier.classify.assert_not_called()


def test_vk_bot_handle_message_without_text():
    vk_session = MagicMock()
    classifier = MagicMock()
    message = {
        "from_id": 123,
        "text": "   ",
        "attachments": [
            {
                "type": "photo",
                "photo": {
                    "sizes": [{"width": 100, "height": 100, "url": "http://x/1.jpg"}]
                },
            }
        ],
    }

    with patch.object(vk_bot, "send_reply") as mock_reply:
        vk_bot.handle_message(vk_session, message, classifier)

    mock_reply.assert_called_once()
    assert "стиль" in mock_reply.call_args.args[2].lower()
    classifier.classify.assert_not_called()


def test_vk_bot_handle_message_default_style_shows_hint():
    vk_session = MagicMock()
    classifier = MagicMock()
    classifier.classify.return_value = Style.DEFAULT
    message = {
        "from_id": 123,
        "text": "убери человека",
        "attachments": [
            {
                "type": "photo",
                "photo": {
                    "sizes": [{"width": 100, "height": 100, "url": "http://x/1.jpg"}]
                },
            }
        ],
    }

    with (
        patch.object(vk_bot, "download_photo", return_value=b"fake_jpg"),
        patch.object(vk_bot, "apply_style", return_value=b"fake_jpg"),
        patch.object(vk_bot, "send_reply") as mock_reply,
    ):
        vk_bot.handle_message(vk_session, message, classifier)

    mock_reply.assert_called_once()
    reply_text = mock_reply.call_args.args[2]
    assert "не удалось подобрать стиль" in reply_text.lower()
    assert "monochrome" in reply_text
