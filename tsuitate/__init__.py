"""衝立: 日本語の文章から個人情報を検出・マスキングする。"""
from .detector import Detector, Entity
from .spans import mask_text

__all__ = ["Detector", "Entity", "mask_text"]
