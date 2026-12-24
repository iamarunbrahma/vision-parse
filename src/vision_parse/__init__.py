_EXPORTS = {
    "VisionParser": (".parser", "VisionParser"),
    "PDFPageConfig": (".parser", "PDFPageConfig"),
    "VisionParserError": (".parser", "VisionParserError"),
    "UnsupportedFileError": (".parser", "UnsupportedFileError"),
    "LLMError": (".llm", "LLMError"),
    "UnsupportedModelError": (".llm", "UnsupportedModelError"),
    "ImageExtractionError": (".utils", "ImageExtractionError"),
    "SUPPORTED_MODELS": (".constants", "SUPPORTED_MODELS"),
}

__all__ = [
    "VisionParser",
    "PDFPageConfig",
    "ImageExtractionError",
    "VisionParserError",
    "UnsupportedFileError",
    "UnsupportedModelError",
    "LLMError",
    "SUPPORTED_MODELS",
    "__version__",
]


def __getattr__(name):
    if name == "__version__":
        from importlib.metadata import PackageNotFoundError, version

        try:
            value = version("vision-parse")
        except PackageNotFoundError:
            # Use a development version when package is not installed
            value = "0.0.0.dev0"
        globals()[name] = value
        return value

    target = _EXPORTS.get(name)
    if target is not None:
        from importlib import import_module

        module_name, attr_name = target
        value = getattr(import_module(module_name, __name__), attr_name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
