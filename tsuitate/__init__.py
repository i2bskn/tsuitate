"""衝立: 日本語の文章から個人情報を検出・マスキングする。"""
from .detector import Detector, Entity
from .reversible import (
    Masked,
    PlaceholderCollisionError,
    mask_reversible_text,
    restore_text,
)
from .spans import mask_text

__all__ = [
    "Detector",
    "Entity",
    "mask_text",
    "Masked",
    "PlaceholderCollisionError",
    "mask_reversible_text",
    "restore_text",
]
