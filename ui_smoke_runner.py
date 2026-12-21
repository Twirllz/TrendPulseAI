from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

PAGE = os.environ.get("TP_PAGE", "⚡ Pulse Board")
SOURCE = os.environ.get("TP_SOURCE", "Competition Demo")


class Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def metric(self, *a, **k):
        return None

    def slider(self, label, *args, **kwargs):
        if "value" in kwargs:
            return kwargs["value"]
        return args[2] if len(args) >= 3 else (args[0] if args else 0)

    def toggle(self, label, *a, **k):
        return k.get("value", False)


class CacheDecorator:
    def __call__(self, func=None, **kwargs):
        if func is not None and callable(func):
            return func
        return lambda f: f


class StreamlitStub(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")
        self.cache_resource = CacheDecorator()
        self.cache_data = CacheDecorator()

    def set_page_config(self, *a, **k):
        pass

    def markdown(self, *a, **k):
        pass

    def divider(self, *a, **k):
        pass

    def caption(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass

    def success(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass

    def code(self, *a, **k):
        pass

    def metric(self, *a, **k):
        pass

    def dataframe(self, *a, **k):
        pass

    def plotly_chart(self, *a, **k):
        pass

    def download_button(self, *a, **k):
        return False

    def stop(self):
        raise RuntimeError("streamlit stop called")

    def radio(self, label, options, *a, **k):
        options = list(options)
        if label == "Navigation":
            return PAGE if PAGE in options else options[0]
        if label == "Data source":
            return SOURCE if SOURCE in options else options[0]
        return options[0]

    def toggle(self, label, *a, **k):
        return k.get("value", False)

    def slider(self, label, *args, **kwargs):
        if "value" in kwargs:
            return kwargs["value"]
        return args[2] if len(args) >= 3 else (args[0] if args else 0)

    def selectbox(self, label, options, *a, **k):
        return list(options)[0]

    def file_uploader(self, *a, **k):
        if SOURCE != "Custom temporal CSV":
            return None
        class Uploaded:
            def getvalue(self_inner):
                return b"timestamp,topic_id,topic_text,platform,mentions,posts,likes,comments,shares,views,unique_users,sentiment\n2026-08-19 10:00:00,T-900,custom topic,NetA,120,74,2100,230,410,18000,96,0.35\n2026-08-19 11:00:00,T-900,custom topic,NetA,150,82,2500,250,500,22000,110,0.4\n"
        return Uploaded()

    def columns(self, spec, *a, **k):
        n = spec if isinstance(spec, int) else len(spec)
        return [Ctx() for _ in range(n)]

    def spinner(self, *a, **k):
        return Ctx()

    def expander(self, *a, **k):
        return Ctx()


sys.modules["streamlit"] = StreamlitStub()
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
spec = importlib.util.spec_from_file_location("trendpulse_app_smoke", root / "app.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(f"PASS UI SMOKE: {PAGE}")
