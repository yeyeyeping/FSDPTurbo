# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Small compatibility helpers for MiniMax modeling."""


def auto_docstring(*args, **kwargs):
    """Compatibility no-op for generated Transformers docstring decorators."""
    if args and len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]

    def decorator(obj):
        return obj

    return decorator


__all__ = ["auto_docstring"]
