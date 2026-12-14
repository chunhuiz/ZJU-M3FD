
import preprocess as _preprocess

globals().update(
    {name: getattr(_preprocess, name) for name in dir(_preprocess) if not name.startswith("__")}
)
