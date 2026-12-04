from vk_photostylist.infer.styles import Style

__all__ = [
    "ClassificationResult",
    "LocalStyleClassifier",
    "OpenRouterClassifier",
    "Style",
]


def __getattr__(name):
    if name in {"ClassificationResult", "OpenRouterClassifier"}:
        from vk_photostylist.infer import openrouter_classifier

        return getattr(openrouter_classifier, name)

    if name == "LocalStyleClassifier":
        from vk_photostylist.infer import local_classifier

        return local_classifier.LocalStyleClassifier

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
