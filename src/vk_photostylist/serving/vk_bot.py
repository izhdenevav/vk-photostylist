import logging
import os
import time

import requests
import vk_api
from dotenv import load_dotenv
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll
from vk_api.utils import get_random_id

from vk_photostylist.infer.local_classifier import LocalStyleClassifier
from vk_photostylist.infer.styles import Style
from vk_photostylist.serving.styles import apply_style

logger = logging.getLogger(__name__)

AVAILABLE_STYLES_TEXT = ", ".join(
    style.value for style in Style if style is not Style.DEFAULT
)


def _configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("vk_bot.log", encoding="utf-8"),
        ],
    )


def choose_max_size_url_photo(data: dict) -> str | None:
    sizes = data.get("sizes", [])
    if not sizes:
        return None
    max_size = max(sizes, key=lambda size: size.get("width", 0) * size.get("height", 0))
    return max_size.get("url")


def extract_photo_urls(message: dict) -> list[str]:
    photo_urls = []
    for attachment in message.get("attachments", []):
        if attachment.get("type") == "photo":
            url = choose_max_size_url_photo(attachment["photo"])
            if url:
                photo_urls.append(url)
    return photo_urls


def download_photo(url: str) -> bytes:
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.content


def process_image(
    image: bytes,
    user_text: str,
    classifier: LocalStyleClassifier,
) -> tuple[bytes, str]:
    style = classifier.classify(user_text).value
    logger.info("Selected style: %s", style)

    processed_image = apply_style(
        image=image,
        style=style,
    )
    return processed_image, style


def send_reply(vk_session, user_id, message, images=None):
    logger.info("[VK SEND] Отправляем ответ user_id=%s", user_id)

    vk = vk_session.get_api()
    attachments = []

    for i, image_bytes in enumerate(images or []):
        logger.info("[VK UPLOAD] Фото %d, размер=%d байт", i + 1, len(image_bytes))

        upload_info = vk.photos.getMessagesUploadServer(peer_id=user_id)
        upload_url = upload_info["upload_url"]

        response = requests.post(
            upload_url,
            files={"photo": (f"photo_{i}.jpg", image_bytes, "image/jpeg")},
            timeout=(15, 60),
        )
        response.raise_for_status()

        try:
            upload_data = response.json()
        except ValueError as err:
            raise RuntimeError(
                "Сервер загрузки VK вернул не JSON. "
                f"HTTP {response.status_code}; ответ: {response.text[:1000]}"
            ) from err

        if not upload_data.get("photo"):
            raise RuntimeError(f"VK не вернул поле photo: {upload_data}")

        saved_photos = vk.photos.saveMessagesPhoto(**upload_data)
        if not saved_photos:
            raise RuntimeError("VK не вернул сохранённую фотографию")

        photo = saved_photos[0]
        attachment = f"photo{photo['owner_id']}_{photo['id']}"
        attachments.append(attachment)
        logger.info("[VK UPLOAD SUCCESS] attachment=%s", attachment)

    send_params = {
        "user_id": user_id,
        "message": message,
        "random_id": get_random_id(),
    }
    if attachments:
        send_params["attachment"] = ",".join(attachments)

    result = vk.messages.send(**send_params)
    logger.info("[VK SEND SUCCESS] Ответ VK: %s", result)
    return result


def handle_message(
    vk_session,
    message: dict,
    classifier: LocalStyleClassifier,
) -> None:
    user_id = message["from_id"]
    user_text = message.get("text", "").strip()
    photo_urls = extract_photo_urls(message)

    if not photo_urls:
        send_reply(
            vk_session,
            user_id,
            "Пришлите фотографию с описанием обработки. "
            f"Доступные стили: {AVAILABLE_STYLES_TEXT}.",
        )
        return

    if not user_text:
        send_reply(
            vk_session,
            user_id,
            "Опишите желаемый стиль обработки. "
            f"Например: ч/б, сепия, теплее, резче. Доступные стили: {AVAILABLE_STYLES_TEXT}.",
        )
        return

    try:
        for url in photo_urls:
            image = download_photo(url)
            result, style = process_image(image, user_text, classifier)

            if style == Style.DEFAULT.value:
                reply_text = (
                    "Не удалось подобрать стиль под ваш запрос — вернул исходное фото. "
                    f"Доступные стили: {AVAILABLE_STYLES_TEXT}."
                )
            else:
                reply_text = f"Готово! Применён стиль: {style}"

            send_reply(vk_session, user_id, reply_text, [result])

    except Exception:
        logger.exception("Processing error")
        send_reply(
            vk_session,
            user_id,
            "Не удалось обработать фотографию. Попробуйте ещё раз.",
        )


def run_bot(
    vk_token: str,
    group_id: str,
    classifier: LocalStyleClassifier | None = None,
) -> None:
    if classifier is None:
        logger.info("Загружаем классификатор...")
        started_at = time.time()
        classifier = LocalStyleClassifier()
        logger.info("Классификатор загружен за %.2f сек.", time.time() - started_at)

    logger.info("Создаём VK-сессию...")
    vk_session = vk_api.VkApi(token=vk_token)
    longpoll = VkBotLongPoll(vk_session, int(group_id))
    logger.info("Бот запущен и ожидает сообщения")

    for event in longpoll.listen():
        if event.type != VkBotEventType.MESSAGE_NEW:
            continue

        message = event.object.message
        logger.info("Получено новое сообщение от user_id=%s", message["from_id"])

        try:
            handle_message(vk_session, message, classifier)
        except Exception:
            logger.exception("Не удалось обработать сообщение")
            try:
                send_reply(
                    vk_session,
                    message["from_id"],
                    "Что-то пошло не так, попробуйте ещё раз",
                )
            except Exception:
                logger.exception("Не удалось отправить сообщение об ошибке")


def main() -> None:
    load_dotenv()
    _configure_logging()

    vk_token = os.getenv("VK_TOKEN")
    group_id = os.getenv("GROUP_ID")
    if not vk_token:
        raise RuntimeError("VK_TOKEN не найден в .env")
    if not group_id:
        raise RuntimeError("GROUP_ID не найден в .env")

    run_bot(vk_token, group_id)


if __name__ == "__main__":
    main()
