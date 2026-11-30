from vk_photostylist.infer.styles import Style

__all__ = ["ClassificationResult", "OpenRouterClassifier", "Style"]


def __getattr__(name):
    if name in {"ClassificationResult", "OpenRouterClassifier"}:
        from vk_photostylist.infer import openrouter_classifier

        return getattr(openrouter_classifier, name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")