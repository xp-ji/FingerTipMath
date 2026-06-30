"""
==================================================
UI辅助工具 - 在画面上绘制中文文字和游戏界面元素
==================================================

说明：
    OpenCV默认不支持中文显示，需要借助PIL库来渲染中文字体。
    这个模块封装了中文文字绘制、进度条、动画效果等功能。
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# 字体缓存（避免重复加载）
_font_cache = {}
_chinese_font_path = None


def _find_chinese_font():
    """查找系统中可用的中文字体"""
    global _chinese_font_path
    if _chinese_font_path is not None:
        return _chinese_font_path

    font_paths = [
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            _chinese_font_path = path
            return path

    _chinese_font_path = ""
    return ""


def get_font(size):
    """获取指定大小的中文字体"""
    if size in _font_cache:
        return _font_cache[size]

    font_path = _find_chinese_font()
    try:
        if font_path:
            font = ImageFont.truetype(font_path, size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    _font_cache[size] = font
    return font


def put_chinese_text(img, text, position, font_size=32, color=(255, 255, 255)):
    """
    在OpenCV图片上绘制中文文字

    参数：
        img:       OpenCV BGR图片
        text:      要绘制的文字
        position:  (x, y) 文字左上角位置
        font_size: 字体大小
        color:     BGR颜色

    返回：
        绘制了文字的图片
    """
    # OpenCV BGR -> PIL RGB
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = get_font(font_size)

    # BGR -> RGB（PIL用RGB颜色）
    rgb_color = (color[2], color[1], color[0])
    draw.text(position, text, font=font, fill=rgb_color)

    # PIL RGB -> OpenCV BGR
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def scale_fs(base_size: int, img_h: int, ref_h: int = 480) -> int:
    """按图像高度等比例缩放字体大小，ref_h=480 为基准分辨率"""
    return max(10, int(base_size * img_h / ref_h))
