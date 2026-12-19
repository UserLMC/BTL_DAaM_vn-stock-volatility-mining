"""Module xây dựng đặc trưng thị trường và đồ thị lan truyền biến động liên ngành (TV2)."""

from importlib import import_module

# Giữ API cấp gói, tránh chạy các module hai lần khi gọi python -m.
_MODULES = {
    "build_market_features": ("FEATURE_NAMES", "build_ticker_features", "compute_rsi"),
    "build_spillover_graph": ("build_static_graph", "compute_diebold_yilmaz_var1", "row_normalize"),
    "graph_refinement": (
        "blend_static_dynamic_graph", "build_refined_graph", "compute_raw_spillover_sequence",
        "extract_off_diagonal", "summarize_graph_properties", "threshold_sparsify", "topk_sparsify",
    ),
}
__all__ = [name for names in _MODULES.values() for name in names]


def __getattr__(name):
    for module, names in _MODULES.items():
        if name in names:
            return getattr(import_module(f".{module}", __name__), name)
    raise AttributeError(name)
