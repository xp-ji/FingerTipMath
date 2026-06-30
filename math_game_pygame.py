#!/usr/bin/env python3
# 指尖数学 - FingerTip Math
# 用手势回答口算题，比 OK 手势开始游戏
#
# 音效放在 assets/audio/ 目录，文件不存在时静默跳过
# 按键：Q/Esc 退出，V 切换骨架显示

import os
import sys
import time
import random
import threading
import math
import platform
from collections import Counter

import cv2
import numpy as np
import pygame
import argparse

# ── Windows 高 DPI 支持 ──────────────────────────────────────────
# 必须在 pygame.init() / 任何窗口操作之前调用，否则 OS 返回虚拟分辨率
# 效果：pygame.display.Info() 返回真实物理像素，渲染 1:1 不模糊
def _enable_dpi_awareness():
    """声明进程为 DPI 感知，防止 Windows 缩放导致 UI 模糊/放大。"""
    if platform.system() != 'Windows':
        return
    try:
        import ctypes
        # Per-Monitor DPI Aware v2 (Win10 1703+)
        awareness = ctypes.c_int(2)
        result = ctypes.windll.shcore.SetProcessDpiAwareness(awareness)
        if result == 0:
            print("[DPI] Per-Monitor DPI Aware v2")
            return
    except (AttributeError, OSError):
        pass
    try:
        import ctypes
        # 回退：System DPI Aware (Win8.1+)
        ctypes.windll.user32.SetProcessDPIAware()
        print("[DPI] System DPI Aware")
    except (AttributeError, OSError):
        pass

_enable_dpi_awareness()

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _parse_args():
    """命令行参数解析（仅在直接运行时调用）"""
    parser = argparse.ArgumentParser(description='指尖数学')
    parser.add_argument('--windowed', action='store_true', help='窗口模式（默认全屏）')
    return parser.parse_args()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    GESTURE_NAMES, GESTURE_OK, GESTURE_FIST, GESTURE_READY,
    MIN_CONFIDENCE, TOTAL_QUESTIONS,
    CAMERA_ID, CAMERA_WIDTH, CAMERA_HEIGHT,
    DETECT_FPS,
)
from utils.gesture_pipeline import GesturePipeline, PipelineResult
from game_logic import chu_ti, gei_pingjia, ENCOURAGE_RIGHT, ENCOURAGE_WRONG

# 游戏时序常量
VOTE_WINDOW             = 5.0
VOTE_DELAY              = 2.0
EARLY_CORRECT_THRESHOLD = 5
RESULT_HOLD             = 2.2
OK_HOLD_FRAMES          = 22
SCORE_BASE              = 10

# 默认逻辑分辨率（全屏时按屏幕宽高比动态调整 WIN_W）
WIN_W       = 1024
WIN_H       = 768
TOP_H       = 64
CARD_ZONE_H = 200      # 题目卡片 + 进度条区域高度（TOP_H 以下）
LEFT_W      = 744
RIGHT_W     = WIN_W - LEFT_W
UI_S        = 1.0      # 全屏时按 scr_h/768 等比缩放，窗口模式固定 1.0
# 摄像头区域：题目卡片区下方，两侧留黑 letterbox
CAM_W   = LEFT_W
CAM_H   = WIN_H - TOP_H - CARD_ZONE_H
CAM_X   = 0
CAM_Y   = TOP_H + CARD_ZONE_H

# 配色
C_BG      = (  8,  12,  28)
C_PANEL   = ( 12,  18,  42)
C_BORDER  = ( 28,  52,  90)
C_ACCENT  = (  0, 185, 255)   # 青蓝
C_GREEN   = ( 38, 218,  88)
C_RED     = (218,  52,  52)
C_GOLD    = (255, 210,  38)
C_TEXT    = (190, 215, 245)
C_DIM     = ( 92, 115, 155)
C_GRID    = ( 17,  26,  50)


class State:
    IDLE     = 'idle'
    QUESTION = 'question'
    RESULT   = 'result'
    END      = 'end'


class MathGame:
    def __init__(self, total: int = TOTAL_QUESTIONS):
        self.total = total
        self._reset()

    def _reset(self):
        self.state          = State.IDLE
        self.score          = 0
        self.correct_count  = 0
        self.q_idx          = 0
        self.question_id    = 0
        self.question       = None
        self.q_start        = 0.0
        self.votes          = Counter()
        self.total_votes    = 0
        self.last_correct   = None
        self.last_answer    = -1
        self.last_encourage = ""
        self.last_gained    = 0
        self.result_start      = 0.0
        self.anim_frame        = 0
        self.ok_counter        = 0
        self.correct_hit_count = 0   # 延迟期结束后正确手势累计次数

    def remaining(self) -> float:
        if self.state != State.QUESTION:
            return 0.0
        return max(0.0, self.q_start + VOTE_WINDOW - time.time())

    def leading_vote(self):
        if not self.votes:
            return -1, 0, 0
        d, c = self.votes.most_common(1)[0]
        return d, c, self.total_votes

    def update(self, digit: int, conf: float,
               func_digit: int = -1, func_conf: float = 0.0):
        """更新游戏状态。

        digit/conf     —— 答题专用，只包含 0-9，已屏蔽功能手势。
        func_digit/conf —— 全量检测结果，用于 OK开始 / 重玩判断。
        """
        now = time.time()
        # 功能手势：若无单独传入则回退到 digit
        fd = func_digit if func_digit >= 0 else digit
        fc = func_conf  if func_digit >= 0 else conf

        if self.state == State.IDLE:
            self.ok_counter = (self.ok_counter + 1) if fd == GESTURE_OK else 0
            if self.ok_counter >= OK_HOLD_FRAMES:
                self._start_question()

        elif self.state == State.QUESTION:
            _, _, _, ans = self.question
            if 0 <= digit <= 9 and conf >= MIN_CONFIDENCE:
                self.votes[digit] += 1
                self.total_votes  += 1
                # 延迟期结束后：累计正确手势达阈值则提前判对
                if now >= self.q_start + VOTE_DELAY and digit == ans:
                    self.correct_hit_count += 1
                    if self.correct_hit_count >= EARLY_CORRECT_THRESHOLD:
                        self._judge()
                        return
            if self.remaining() <= 0:
                self._judge()

        elif self.state == State.RESULT:
            self.anim_frame += 1
            if now - self.result_start >= RESULT_HOLD:
                self.q_idx += 1
                if self.q_idx >= self.total:
                    self.state      = State.END
                    self.ok_counter = 0
                    print(f"\n[游戏结束] 总分:{self.score}  "
                          f"答对:{self.correct_count}/{self.total}")
                else:
                    self._start_question()

        elif self.state == State.END:
            self.ok_counter = (self.ok_counter + 1) if fd == GESTURE_OK else 0
            if self.ok_counter >= OK_HOLD_FRAMES:
                self._reset()
                self._start_question()

    def _start_question(self):
        self.question          = chu_ti(self.q_idx, self.total)
        self.q_start           = time.time()
        self.votes             = Counter()
        self.total_votes       = 0
        self.correct_hit_count = 0
        self.state             = State.QUESTION
        self.ok_counter        = 0
        self.question_id      += 1
        a, op, b, ans          = self.question
        print(f"\n[题目 {self.q_idx+1}/{self.total}]  {a} {op} {b} = ?  (答:{ans})")

    def _judge(self):
        best, cnt, tot = self.leading_vote()
        _, _, _, ans   = self.question
        is_correct     = (best == ans)
        gained         = SCORE_BASE if is_correct else 0
        self.score    += gained
        if is_correct:
            self.correct_count += 1
        self.last_correct   = is_correct
        self.last_answer    = best
        self.last_encourage = random.choice(
            ENCOURAGE_RIGHT if is_correct else ENCOURAGE_WRONG)
        self.last_gained    = gained
        self.result_start   = time.time()
        self.anim_frame     = 0
        self.state          = State.RESULT
        mark = "✓" if is_correct else "✗"
        print(f"  -> 投票:{dict(self.votes)}  答:{best}  "
              f"{mark}  +{gained}  总:{self.score}")


#  音效
SOUND_DIR = os.path.join(_BASE_DIR, "assets", "audio")

SOUND_FILES = {
    'start':    'start.wav',
    'correct':  'correct.wav',
    'wrong':    'wrong.wav',
    'tick':     'tick.wav',
    'applause': 'applause.wav',
    'victory':  'victory.wav',
    'fail':     'fail.wav',
    'bye':      'bye.wav',
    'welcome':  'welcome.wav',
}

_sounds: dict = {}


def _load_sounds():
    """加载所有音效文件（文件不存在时静默跳过）"""
    os.makedirs(SOUND_DIR, exist_ok=True)
    for key, fname in SOUND_FILES.items():
        path = os.path.join(SOUND_DIR, fname)
        if os.path.exists(path):
            try:
                _sounds[key] = pygame.mixer.Sound(path)
                print(f"[音效] 已加载 {fname}")
            except Exception as e:
                print(f"[音效] {fname} 加载失败: {e}")
        else:
            print(f"[音效] 未找到 assets/audio/{fname}（放入文件后自动生效）")


def play_sound(key: str):
    """播放音效（key 不存在时静默忽略），返回 Channel 或 None"""
    snd = _sounds.get(key)
    if snd:
        return snd.play()
    return None


#  字体管理 —— 跨平台中文字体搜索
_FONT_SEARCH_PATHS = [
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode MS.ttf",
    "/Library/Fonts/Arial Unicode MS.ttf",
    # Windows（微软雅黑 / 黑体 / 宋体）
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    # Linux（文泉驿 / Noto CJK）
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]

_font_path: str | None = None
_font_cache: dict = {}


def _init_font():
    global _font_path
    for p in _FONT_SEARCH_PATHS:
        if os.path.exists(p):
            _font_path = p
            print(f"[字体] {p}")
            return
    print("[字体] 未找到中文字体，汉字可能无法正确显示")


def font(size: int, bold: bool = False) -> pygame.font.Font:
    key = (size, bold)
    if key not in _font_cache:
        try:
            if _font_path:
                _font_cache[key] = pygame.font.Font(_font_path, size)
            else:
                _font_cache[key] = pygame.font.SysFont("arial", size, bold=bold)
        except Exception:
            _font_cache[key] = pygame.font.SysFont("arial", size, bold=bold)
    return _font_cache[key]


def text(surf: pygame.Surface, txt: str, pos,
         size: int, color,
         shadow: tuple | None = None,
         center: bool = False,
         bold: bool = False):
    """在 surf 上绘制文字，支持阴影和居中对齐。"""
    size = max(8, round(size * UI_S))
    f = font(size, bold=bold)
    if shadow:
        s = f.render(txt, True, shadow)
        r = s.get_rect(center=pos) if center else s.get_rect(topleft=(pos[0]+2, pos[1]+2))
        surf.blit(s, (r.x + (0 if center else 0), r.y))
    rendered = f.render(txt, True, color)
    if center:
        surf.blit(rendered, rendered.get_rect(center=pos))
    else:
        surf.blit(rendered, pos)


def text_w(txt: str, size: int) -> int:
    """返回文字宽度（像素）"""
    return font(max(8, round(size * UI_S))).size(txt)[0]


def px(n: int | float) -> int:
    """将 768 基准像素值缩放到当前分辨率。"""
    return round(n * UI_S)


#  绘制基元

def card(surf, x1, y1, x2, y2, color=None, alpha=210, border=None, radius=12):
    if color is None: color = C_PANEL
    w, h = x2-x1, y2-y1
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(s, (*color, alpha), (0, 0, w, h), border_radius=radius)
    surf.blit(s, (x1, y1))
    if border:
        pygame.draw.rect(surf, border, (x1, y1, w, h), 1, border_radius=radius)


def draw_card(surf: pygame.Surface,
              x1: int, y1: int, x2: int, y2: int,
              color=(10, 12, 22),
              alpha: int = 185,
              border_color=None,
              radius: int = 14):
    """半透明圆角矩形卡片，直接 blit 到 surf。"""
    w = x2 - x1
    h = y2 - y1
    card = pygame.Surface((w, h), pygame.SRCALPHA)
    r, g, b = color
    pygame.draw.rect(card, (r, g, b, alpha), (0, 0, w, h), border_radius=radius)
    surf.blit(card, (x1, y1))
    if border_color:
        pygame.draw.rect(surf, border_color, (x1, y1, w, h), 1, border_radius=radius)


def draw_hbar(surf: pygame.Surface,
              x: int, y: int, w_max: int, h: int,
              ratio: float,
              color_full,
              color_bg=(35, 35, 35)):
    """带底色的水平进度条。"""
    rr = h // 2
    pygame.draw.rect(surf, color_bg, (x, y, w_max, h), border_radius=rr)
    filled = max(0, int(w_max * min(1.0, max(0.0, ratio))))
    if filled > 2:
        pygame.draw.rect(surf, color_full, (x, y, filled, h), border_radius=rr)


def draw_arc_progress(surf: pygame.Surface,
                      cx: int, cy: int, radius: int,
                      prog: float,
                      color,
                      line_w: int,
                      bg_color=(20, 40, 20),
                      ring_style: bool = False):
    """从 12 点方向顺时针绘制进度弧（prog: 0.0~1.0）。
    ring_style=True：Switch 风格——仅绘制轮廓暗环背景（不填充中心）。
    使用 3× 超采样（SSAA）消除 pygame.draw.arc 的锯齿。
    """
    SSAA   = 3
    pad    = line_w + 2
    tile   = (radius + pad) * 2         # 离屏 surface 逻辑尺寸
    ss_sz  = tile * SSAA                # 超采样尺寸
    ss     = pygame.Surface((ss_sz, ss_sz), pygame.SRCALPHA)
    scx = scy = ss_sz // 2
    sr  = radius * SSAA
    sw  = max(1, line_w * SSAA)
    bg  = (*bg_color[:3], 255)          # 确保不透明
    if ring_style:
        pygame.draw.circle(ss, bg, (scx, scy), sr, max(2, sw - SSAA * 2))
    else:
        pygame.draw.circle(ss, bg, (scx, scy), sr)
    if prog > 0.005:
        arc_rect = pygame.Rect(scx - sr, scy - sr, 2 * sr, 2 * sr)
        stop  = math.pi / 2
        start = stop - 2 * math.pi * min(1.0, prog)
        try:
            pygame.draw.arc(ss, (*color[:3], 255), arc_rect, start, stop, sw)
        except Exception:
            pass
    scaled = pygame.transform.smoothscale(ss, (tile, tile))
    surf.blit(scaled, (cx - tile // 2, cy - tile // 2))


def cvframe_to_surface(bgr: np.ndarray) -> pygame.Surface:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return pygame.surfarray.make_surface(rgb.swapaxes(0, 1))


#  背景

def draw_bg(surf):
    surf.fill(C_BG)
    for x in range(0, WIN_W, 48):
        pygame.draw.line(surf, C_GRID, (x, 0), (x, WIN_H))
    for y in range(0, WIN_H, 48):
        pygame.draw.line(surf, C_GRID, (0, y), (WIN_W, y))
    for i in range(5):
        a = max(0, 210 - i * 50)
        ls = pygame.Surface((WIN_W, 1), pygame.SRCALPHA)
        ls.fill((*C_ACCENT, a))
        surf.blit(ls, (0, TOP_H - 1 + i))
    for i in range(4):
        a = max(0, 160 - i * 44)
        ls = pygame.Surface((1, WIN_H - TOP_H), pygame.SRCALPHA)
        ls.fill((*C_ACCENT, a))
        surf.blit(ls, (LEFT_W - 1 + i, TOP_H))
    sz = px(14)
    pygame.draw.polygon(surf, C_ACCENT, [(0, 0), (sz, 0), (0, sz)])
    pygame.draw.polygon(surf, C_ACCENT, [(WIN_W, 0), (WIN_W-sz, 0), (WIN_W, sz)])
    pygame.draw.polygon(surf, C_ACCENT, [(0, WIN_H), (sz, WIN_H), (0, WIN_H-sz)])
    pygame.draw.polygon(surf, C_ACCENT, [(WIN_W, WIN_H), (WIN_W-sz, WIN_H), (WIN_W, WIN_H-sz)])


#  顶栏

def draw_topbar(surf, game, fps):
    card(surf, 0, 0, WIN_W, TOP_H, color=(9, 14, 32), alpha=250, radius=0)
    pygame.draw.line(surf, C_ACCENT, (0, TOP_H - 1), (WIN_W, TOP_H - 1))
    text(surf, "FINGERTIP  MATH", (px(16), px(7)), 11, C_ACCENT)
    q_no = min(game.q_idx + 1, game.total)
    text(surf, f"题目  {q_no} / {game.total}", (px(16), px(26)), 24, C_TEXT, shadow=(0, 0, 0))
    cx, cy = WIN_W // 2, TOP_H // 2
    if game.state == State.QUESTION:
        rem = game.remaining()
        prog = rem / VOTE_WINDOW
        col = C_GREEN if prog > 0.35 else C_RED
        draw_arc_progress(surf, cx, cy, px(24), prog, col, px(4), bg_color=(16, 26, 52))
        text(surf, f"{rem:.1f}s", (cx, cy), 15, C_TEXT, center=True)
    else:
        text(surf, "指尖数学", (cx, cy), 22, C_ACCENT,
             shadow=(0, 38, 75), center=True)
    # 右侧：得分 + 答对进度小条 + FPS
    rx = WIN_W - px(290)
    text(surf, f"得分  {game.score}", (rx, px(4)), 22, C_GOLD, shadow=(40, 28, 0))
    corr_ratio = game.correct_count / game.total if game.total > 0 else 0.0
    draw_hbar(surf, rx, px(32), px(168), px(8), corr_ratio, C_GREEN, color_bg=(17, 26, 50))
    text(surf, f"答对 {game.correct_count}/{game.total}",
         (rx + px(174), px(29)), 12, C_TEXT)
    text(surf, f"FPS {fps:.0f}", (rx, px(48)), 11, C_DIM)


#  右侧面板

def draw_right_panel(surf, game, result):
    rx, ry = LEFT_W, TOP_H
    rw, rh = RIGHT_W, WIN_H - TOP_H
    pad = px(14)
    card(surf, rx, ry, rx + rw, ry + rh, color=C_PANEL, alpha=238, radius=0)
    pygame.draw.line(surf, C_BORDER, (rx, ry), (rx, ry + rh))
    cx = rx + rw // 2
    y  = ry + pad

    text(surf, "GESTURE  RECOGNITION", (rx + pad, y), 10, C_ACCENT)
    text(surf, "手势识别", (rx + pad, y + px(13)), 15, C_DIM)
    pygame.draw.line(surf, C_BORDER, (rx + pad, y + px(32)), (rx + rw - pad, y + px(32)))
    y += px(38)

    digit = result.kp_digit
    conf  = result.kp_conf
    d_str = GESTURE_NAMES.get(digit, str(digit)) if digit >= 0 else "–"
    d_col = C_GREEN if digit >= 0 else C_DIM
    text(surf, d_str, (cx, y + px(48)), 80, d_col,
         shadow=(0, 48, 14) if digit >= 0 else None, center=True)
    draw_hbar(surf, rx + pad, y + px(100), rw - pad * 2, px(8), max(0.0, conf),
              C_GREEN if digit >= 0 else C_DIM, color_bg=(22, 32, 58))
    text(surf, f"置信度  {conf * 100:.0f}%", (cx, y + px(116)), 12, C_DIM, center=True)
    y += px(124)

    pygame.draw.line(surf, C_BORDER, (rx + pad, y), (rx + rw - pad, y))
    y += px(10)
    text(surf, "DIGIT  PROBS", (rx + pad, y), 10, C_ACCENT)
    text(surf, "实时概率分布", (rx + pad, y + px(13)), 14, C_DIM)
    y += px(28)

    probs = result.kp_probs_digit
    best_d = result.kp_digit_only
    sh, sg = px(17), px(3)
    blx = rx + pad + px(20)
    bw  = rw - pad * 2 - px(20)
    for d in range(10):
        by  = y + d * (sh + sg)
        if probs is not None:
            p   = float(probs[d])
            fw  = max(0, int(bw * p))
            col2 = C_GREEN if d == best_d and best_d >= 0 else (44, 68, 118)
            pygame.draw.rect(surf, (18, 26, 50), (blx, by, bw, sh), border_radius=3)
            if fw > 0:
                pygame.draw.rect(surf, col2, (blx, by, fw, sh), border_radius=3)
            pct_str = f"{p * 100:.0f}%" if p >= 0.005 else ""
        else:
            pygame.draw.rect(surf, (18, 26, 50), (blx, by, bw, sh), border_radius=3)
            pct_str = ""
        text(surf, str(d), (rx + pad, by + px(2)), 13, C_TEXT)
        if pct_str:
            text(surf, pct_str, (blx + px(4), by + px(2)), 11, C_DIM)
    y += 10 * (sh + sg) + 8


#  摄像头预览（左下角）
def draw_cam(surf, cam_surf):
    x0, y0 = CAM_X, CAM_Y
    pygame.draw.rect(surf, (0, 0, 0), (x0, y0, CAM_W, CAM_H))
    img_x, img_y = x0, y0   # 实际画面左上角（letterbox 后）
    if cam_surf:
        src_w, src_h = cam_surf.get_size()
        scale  = min(CAM_W / src_w, CAM_H / src_h)
        fit_w  = round(src_w * scale)
        fit_h  = round(src_h * scale)
        off_x  = (CAM_W - fit_w) // 2
        off_y  = (CAM_H - fit_h) // 2
        img_x  = x0 + off_x
        img_y  = y0 + off_y
        scaled = pygame.transform.smoothscale(cam_surf, (fit_w, fit_h))
        surf.blit(scaled, (img_x, img_y))
    else:
        text(surf, "摄像头", (x0 + CAM_W // 2, y0 + CAM_H // 2), 16, C_DIM, center=True)
    # CAMERA 标签覆在实际画面左上角
    lw, lh = px(72), px(18)
    card(surf, img_x, img_y, img_x + lw, img_y + lh, color=(0, 95, 175), alpha=185, radius=px(4))
    text(surf, "● CAMERA", (img_x + px(5), img_y + px(2)), 11, (200, 228, 255))


#  弹窗：IDLE

def draw_idle_dialog(surf, game):
    ov = pygame.Surface((LEFT_W, WIN_H - TOP_H), pygame.SRCALPHA)
    ov.fill((0, 4, 16, 172))
    surf.blit(ov, (0, TOP_H))
    dw, dh = px(490), px(320)
    dx = (LEFT_W - dw) // 2
    dy = TOP_H + (WIN_H - TOP_H - dh) // 2 - px(24)
    card(surf, dx, dy, dx + dw, dy + dh,
         color=(9, 16, 38), alpha=235, border=C_ACCENT, radius=px(20))
    card(surf, dx, dy, dx + dw, dy + px(42), color=(0, 72, 148), alpha=195, radius=px(20))
    card(surf, dx, dy + px(21), dx + dw, dy + px(42), color=(0, 72, 148), alpha=195, radius=0)
    text(surf, "FINGERTIP  MATH",
         (dx + dw // 2, dy + px(20)), 13, (175, 218, 255), center=True)
    text(surf, "指尖数学",
         (dx + dw // 2, dy + px(76)), 40, (0, 220, 255), shadow=(0, 38, 78), center=True)
    text(surf, "比  OK  手势  开始游戏",
         (dx + dw // 2, dy + px(132)), 26, C_TEXT, center=True)
    text(surf, f"共 {game.total} 道题，用手指数字 0 ~ 9 作答",
         (dx + dw // 2, dy + px(175)), 15, C_DIM, center=True)
    pygame.draw.line(surf, C_BORDER, (dx + px(24), dy + px(208)), (dx + dw - px(24), dy + px(208)))
    acx  = dx + dw // 2
    acy  = dy + dh - px(58)
    prog = min(1.0, game.ok_counter / OK_HOLD_FRAMES)
    arc_color = (255, 255, 255) if game.ok_counter > 0 else (55, 75, 110)
    draw_arc_progress(surf, acx, acy, px(36), prog, arc_color, px(7),
                      bg_color=(22, 36, 62), ring_style=True)
    idle_label       = "保持 OK..." if game.ok_counter > 0 else "请做 OK 手势"
    idle_label_color = (255, 255, 255) if game.ok_counter > 0 else (130, 160, 210)
    text(surf, idle_label, (acx, acy + px(47)), 15, idle_label_color, center=True)


#  题目卡片（QUESTION / RESULT 共用）

def draw_question_card(surf, game):
    if not game.question:
        return
    a, op, b, _ = game.question
    qpad = px(12)
    qw   = LEFT_W - qpad * 2
    qh   = CARD_ZONE_H - px(50)   # 题目卡片高度：上边距 top_h px(20)，下边累穌进度条
    qx   = qpad
    qy   = TOP_H + px(20)
    card(surf, qx, qy, qx + qw, qy + qh,
         color=(9, 18, 48), alpha=228, border=(55, 105, 195), radius=px(18))
    q_no = min(game.q_idx + 1, game.total)
    card(surf, qx + px(10), qy + px(10), qx + px(90), qy + px(36),
         color=(0, 65, 150), alpha=200, radius=px(6))
    text(surf, f"Q{q_no}", (qx + px(50), qy + px(23)), 15, (175, 218, 255), center=True)
    text(surf, f"{a}  {op}  {b}  =  ?",
         (qx + qw // 2, qy + qh // 2 + px(8)),
         72, (255, 232, 52), shadow=(58, 48, 0), center=True)
    rem  = game.remaining()
    prog = rem / VOTE_WINDOW
    bc   = C_GREEN if prog > 0.55 else C_ACCENT if prog > 0.28 else C_RED
    draw_hbar(surf, qpad, qy + qh + px(14), LEFT_W - qpad * 2, px(10), prog, bc,
              color_bg=(22, 30, 55))
    text(surf, f"{rem:.1f} s", (qpad + px(8), qy + qh + px(30)), 13, C_DIM)


#  弹窗：RESULT
def draw_result_dialog(surf, game):
    ov = pygame.Surface((LEFT_W, WIN_H - TOP_H), pygame.SRCALPHA)
    ov.fill((0, 4, 14, 162))
    surf.blit(ov, (0, TOP_H))
    a, op, b, ans = game.question
    ok = game.last_correct
    wa = game.last_answer
    af = game.anim_frame
    ac = C_GREEN if ok else C_RED
    for ring in range(4):
        rr = px(18 + ring * 28) + min(af * px(8), px(56))
        av = max(0, 130 - ring * 32 - af * 7)
        if rr > 0 and av > 0:
            rs = pygame.Surface((rr * 2 + 4, rr * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(rs, (*ac, av), (rr + 2, rr + 2), rr, px(4))
            surf.blit(rs, (LEFT_W // 2 - rr - 2,
                           TOP_H + (WIN_H - TOP_H) // 2 - rr - 2))
    dw, dh = px(510), px(248)
    dx = (LEFT_W - dw) // 2
    dy = TOP_H + (WIN_H - TOP_H - dh) // 2 - px(18)
    card(surf, dx, dy, dx + dw, dy + dh,
         color=(8, 26, 8) if ok else (26, 8, 8), alpha=232,
         border=C_GREEN if ok else C_RED, radius=px(20))
    text(surf, f"{a}  {op}  {b}  =  {ans}",
         (dx + dw // 2, dy + px(26)), 28, (158, 158, 158), center=True)
    if ok:
        text(surf, "答  对  啦！",
             (dx + dw // 2, dy + px(102)), 54, C_GREEN, shadow=(8, 52, 14), center=True)
    else:
        text(surf, "答错了…",
             (dx + dw // 2, dy + px(102)), 54, (108, 108, 255),
             shadow=(8, 8, 58), center=True)
        sa = str(wa) if wa >= 0 else "未检测"
        text(surf, f"你答：{sa}    正确答案：{ans}",
             (dx + dw // 2, dy + px(166)), 22, (255, 198, 98), center=True)
    if game.last_gained > 0:
        text(surf, f"+ {game.last_gained} 分",
             (dx + dw // 2, dy + dh - px(36)), 30, (0, 218, 255), center=True)
    text(surf, game.last_encourage,
         (dx + dw // 2, dy + dh + px(24)), 26, C_GOLD, shadow=(52, 42, 4), center=True)


#  弹窗：END
def draw_end_dialog(surf, game, ready_counter=0):
    ov = pygame.Surface((LEFT_W, WIN_H - TOP_H), pygame.SRCALPHA)
    ov.fill((0, 4, 16, 188))
    surf.blit(ov, (0, TOP_H))
    dw, dh = px(510), px(440)
    dx = (LEFT_W - dw) // 2
    dy = TOP_H + (WIN_H - TOP_H - dh) // 2 - px(18)
    card(surf, dx, dy, dx + dw, dy + dh,
         color=(7, 14, 34), alpha=242, border=C_ACCENT, radius=px(20))
    card(surf, dx, dy, dx + dw, dy + px(44), color=(0, 68, 138), alpha=198, radius=px(20))
    card(surf, dx, dy + px(22), dx + dw, dy + px(44), color=(0, 68, 138), alpha=198, radius=0)
    text(surf, "GAME  OVER", (dx + dw // 2, dy + px(21)), 14, (178, 218, 255), center=True)
    text(surf, "游  戏  结  束",
         (dx + dw // 2, dy + px(82)), 44, C_ACCENT, shadow=(0, 42, 72), center=True)
    pygame.draw.line(surf, C_BORDER, (dx + px(24), dy + px(126)), (dx + dw - px(24), dy + px(126)))
    text(surf, "最终得分", (dx + px(30), dy + px(138)), 16, C_DIM)
    text(surf, str(game.score),
         (dx + dw // 2 - px(18), dy + px(208)), 82, C_GOLD, shadow=(52, 42, 0), center=True)
    text(surf, "分", (dx + dw // 2 + px(64), dy + px(196)), 28, (198, 172, 48))
    # 分割：成绩区 / 评定区
    pygame.draw.line(surf, C_BORDER, (dx + px(40), dy + px(262)), (dx + dw - px(40), dy + px(262)))
    text(surf, f"答对 {game.correct_count} / {game.total} 道",
         (dx + dw // 2, dy + px(285)), 22, C_TEXT, center=True)
    text(surf, gei_pingjia(game.score, game.total),
         (dx + dw // 2, dy + px(325)), 20, C_GREEN, shadow=(12, 52, 12), center=True)
    pygame.draw.line(surf, C_BORDER, (dx + px(24), dy + px(352)), (dx + dw - px(24), dy + px(352)))
    arc_cy = dy + dh - px(52)
    arc_r  = px(22)
    # 左：OK 再玩
    ok_cx   = dx + dw // 4
    ok_prog = min(1.0, game.ok_counter / OK_HOLD_FRAMES)
    ok_col  = (255, 255, 255) if game.ok_counter > 0 else (55, 75, 110)
    draw_arc_progress(surf, ok_cx, arc_cy, arc_r, ok_prog, ok_col, px(5),
                      bg_color=(22, 36, 62), ring_style=True)
    ok_label = "保持 OK..." if game.ok_counter > 0 else "比 OK 再玩"
    text(surf, ok_label, (ok_cx, arc_cy + px(30)), 13,
         (255, 255, 255) if game.ok_counter > 0 else (130, 160, 210), center=True)
    pygame.draw.line(surf, C_BORDER,
                     (dx + dw // 2, dy + px(360)), (dx + dw // 2, dy + dh - px(12)))
    # 右：点赞退出
    ex_cx   = dx + dw * 3 // 4
    ex_prog = min(1.0, ready_counter / OK_HOLD_FRAMES)
    ex_col  = (255, 200, 80) if ready_counter > 0 else (55, 75, 110)
    draw_arc_progress(surf, ex_cx, arc_cy, arc_r, ex_prog, ex_col, px(5),
                      bg_color=(22, 36, 62), ring_style=True)
    ex_label = "保持退出..." if ready_counter > 0 else "点赞退出"
    text(surf, ex_label, (ex_cx, arc_cy + px(30)), 13,
         (255, 200, 80) if ready_counter > 0 else (130, 160, 210), center=True)


#  主绘制入口
def draw_ui(surf: pygame.Surface, game: MathGame,
            result: PipelineResult, fps: float,
            cam_surf: pygame.Surface | None,
            ready_counter: int = 0):
    draw_bg(surf)
    draw_topbar(surf, game, fps)
    draw_right_panel(surf, game, result)
    draw_cam(surf, cam_surf)
    s = game.state
    if s == State.QUESTION:
        draw_question_card(surf, game)
    elif s == State.IDLE:
        draw_idle_dialog(surf, game)
    elif s == State.RESULT:
        draw_question_card(surf, game)
        draw_result_dialog(surf, game)
    elif s == State.END:
        draw_end_dialog(surf, game, ready_counter)


def main():
    global WIN_W, WIN_H, TOP_H, CARD_ZONE_H, LEFT_W, RIGHT_W, CAM_W, CAM_H, CAM_X, CAM_Y, UI_S
    _ARGS = _parse_args()
    print("=" * 50)
    print("    指尖数学 FingerTipMath")
    print("=" * 50)

    # Pygame 初始化
    pygame.init()
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    _init_font()
    _load_sounds()

    # 获取屏幕真实物理分辨率（已声明 DPI 感知）
    info         = pygame.display.Info()
    scr_w, scr_h = info.current_w, info.current_h
    print(f"[屏幕] 物理分辨率 {scr_w}x{scr_h}")

    if _ARGS.windowed:
        # ── 窗口模式：自适应屏幕大小 ──
        # 基准逻辑尺寸 1024×768，按屏幕可用高度 80% 等比缩放
        # 保证至少 768 高度（低分屏不缩），最大不超过屏幕 85%
        target_h = max(768, min(int(scr_h * 0.80), scr_h - 80))
        S        = target_h / 768
        WIN_W    = round(1024 * S)
        WIN_H    = target_h
        # 避免窗口超过屏幕宽度
        if WIN_W > scr_w - 40:
            WIN_W = scr_w - 40
            S     = WIN_W / 1024
            WIN_H = round(768 * S)
        UI_S        = S
        TOP_H       = round(64  * S)
        RIGHT_W     = round(280 * S)
        LEFT_W      = WIN_W - RIGHT_W
        CARD_ZONE_H = round(200 * S)
        CAM_W       = LEFT_W
        CAM_H       = WIN_H - TOP_H - CARD_ZONE_H
        CAM_X       = 0
        CAM_Y       = TOP_H + CARD_ZONE_H
        screen = pygame.display.set_mode((WIN_W, WIN_H))
        canvas = screen
        print(f"[窗口] {WIN_W}x{WIN_H}  scale={S:.3f}  左:{LEFT_W} 右:{RIGHT_W}  CAM:{CAM_W}x{CAM_H}")
    else:
        # ── 全屏模式：1:1 原生分辨率 ──
        S           = scr_h / 768
        UI_S        = S
        WIN_W       = scr_w
        WIN_H       = scr_h
        TOP_H       = round(64  * S)
        RIGHT_W     = round(280 * S)
        LEFT_W      = WIN_W - RIGHT_W
        CARD_ZONE_H = round(200 * S)
        CAM_W       = LEFT_W
        CAM_H       = WIN_H - TOP_H - CARD_ZONE_H
        CAM_X       = 0
        CAM_Y       = TOP_H + CARD_ZONE_H
        screen      = pygame.display.set_mode((scr_w, scr_h), pygame.FULLSCREEN | pygame.NOFRAME)
        canvas      = screen   # 1:1，无需再 smoothscale
        print(f"[全屏] {scr_w}x{scr_h}  scale={S:.3f}  左:{LEFT_W} 右:{RIGHT_W}  CAM:{CAM_W}x{CAM_H}")
    pygame.display.set_caption("指尖数学 · FingerTip Math")
    # 窗口图标
    _icon_path = os.path.join(_BASE_DIR, "assets", "icon", "icon.png")
    if os.path.exists(_icon_path):
        try:
            pygame.display.set_icon(pygame.image.load(_icon_path))
        except Exception:
            pass

    # 加载背景图片（模型加载前显示）
    _bg_path = os.path.join(_BASE_DIR, "assets", "image", "background.png")
    _bg_img = None
    if os.path.exists(_bg_path):
        try:
            _bg_img = pygame.image.load(_bg_path).convert()
            _bg_img = pygame.transform.smoothscale(_bg_img, (WIN_W, WIN_H))
        except Exception:
            _bg_img = None
    if _bg_img:
        canvas.blit(_bg_img, (0, 0))
        pygame.display.flip()
    else:
        canvas.fill(C_BG)
        text(canvas, "正在加载模型，请稍候...",
             (WIN_W // 2, WIN_H // 2), 28, C_TEXT, center=True)
        pygame.display.flip()

    clock = pygame.time.Clock()

    # 摄像头
    cap = cv2.VideoCapture(CAMERA_ID)
    if not cap.isOpened():
        print("[错误] 无法打开摄像头")
        pygame.quit()
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    print(f"[摄像头] {int(cap.get(3))}x{int(cap.get(4))}")
    print("\n[提示] 比 OK 手势开始游戏，Q 退出\n")

    pipeline = GesturePipeline(device='cpu')
    game     = MathGame(total=TOTAL_QUESTIONS)

    _detect_interval = 1.0 / DETECT_FPS if DETECT_FPS > 0 else 0.0
    print(f"[推理] 后端=ONNX  异步推理  限速={DETECT_FPS}Hz")

    _lock   = threading.Lock()
    _tstate = {'frame': None, 'result': PipelineResult()}
    _stop   = threading.Event()

    def _infer_loop():
        last_t = 0.0
        while not _stop.is_set():
            with _lock:
                f = _tstate['frame']
            if f is None:
                time.sleep(0.005)
                continue
            now = time.time()
            if now - last_t < _detect_interval:
                time.sleep(0.005)
                continue
            last_t = now
            try:
                r = pipeline.process_frame(f)
            except Exception as e:
                print(f"[推理错误] {e}")
                r = PipelineResult()
            with _lock:
                _tstate['result'] = r
                _tstate['frame']  = None

    infer_thread = threading.Thread(target=_infer_loop, daemon=True)
    infer_thread.start()

    show_kps       = True
    fps            = 0.0
    prev_time      = time.time()
    _last_qid      = -1
    _guard_until   = 0.0
    _prev_state    = game.state
    _tick_played   = -1
    _ready_counter = 0
    _welcome_playing = False
    _end_snd_channel = None      # END 状态结束音效的播放通道
    cam_surf: pygame.Surface | None = None

    # 开始播放欢迎背景音乐（循环）
    _welcome_snd = _sounds.get('welcome')
    if _welcome_snd:
        _welcome_snd.play(loops=-1)
        _welcome_playing = True

    try:
        while True:
            # 事件处理
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise KeyboardInterrupt
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        raise KeyboardInterrupt
                    elif event.key == pygame.K_v:
                        show_kps = not show_kps
                        print(f"[骨架] {'开' if show_kps else '关'}")

            # 读摄像头帧
            ret, raw = cap.read()
            if not ret:
                continue
            raw = cv2.flip(raw, 1)

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - prev_time, 1e-4)
            prev_time = now

            with _lock:
                _tstate['frame'] = raw
                result = _tstate['result']

            func_digit = result.kp_digit
            func_conf  = result.kp_conf

            # 点赞手势（准备）持续一段时间退出，仅在 IDLE/END 状态有效
            if (game.state in (State.IDLE, State.END)
                    and func_digit == GESTURE_READY
                    and func_conf >= MIN_CONFIDENCE):
                _ready_counter += 1
                if _ready_counter >= OK_HOLD_FRAMES:
                    print("[点赞手势] 退出游戏")
                    pygame.mixer.stop()  # 停掉 welcome 等所有音效
                    _welcome_playing = False
                    snd = _sounds.get('bye')
                    if snd:
                        snd.play()
                        pygame.time.wait(int(snd.get_length() * 1000) + 300)
                    raise KeyboardInterrupt
            else:
                _ready_counter = 0

            # 新题保护：屏蔽旧答案污染
            if game.question_id != _last_qid:
                _last_qid    = game.question_id
                _guard_until = now + VOTE_DELAY
                _tick_played = -1

            # ── 答题专用手势（屏蔽功能手势）──────────────
            if now < _guard_until:
                digit, conf = -1, 0.0
            else:
                digit = result.kp_digit_only
                conf  = result.kp_conf_digit_only

            # 游戏逻辑更新
            game.update(digit, conf,
                        func_digit=func_digit, func_conf=func_conf)

            # 状态切换音效
            cur_state = game.state
            if cur_state != _prev_state:
                if cur_state == State.QUESTION:
                    # 停止欢迎背景音乐
                    if _welcome_playing:
                        if _welcome_snd:
                            _welcome_snd.stop()
                        _welcome_playing = False
                    play_sound('start')
                elif cur_state == State.RESULT:
                    pygame.mixer.stop()   # 停止倒计时 tick
                    if game.last_correct:
                        play_sound('correct')
                    else:
                        play_sound('wrong')
                elif cur_state == State.END:
                    pygame.mixer.stop()  # 停止仍在播放的倒计时音效
                    # 先播结束音效，等播完后再启动 welcome
                    _end_snd_channel = None
                    if game.score >= 90:
                        _end_snd_channel = play_sound('victory')
                    elif game.score >= 60:
                        _end_snd_channel = play_sound('applause')
                    else:
                        _end_snd_channel = play_sound('fail')
                _prev_state = cur_state

            # ── END 结束音效播完后再启动 welcome ──
            if (cur_state == State.END
                    and not _welcome_playing
                    and _welcome_snd):
                # 通道已结束 或 从未拿到通道
                if _end_snd_channel is None or not _end_snd_channel.get_busy():
                    _welcome_snd.play(loops=-1)
                    _welcome_playing = True

            # ── QUESTION 倒计时 tick（最后 2 秒）──
            if cur_state == State.QUESTION:
                rem = game.remaining()
                if rem <= 2.0:
                    cur_tick = int(rem)          # 0 or 1
                    if cur_tick != _tick_played:
                        play_sound('tick')
                        _tick_played = cur_tick

            display_frame = raw.copy()
            if show_kps:
                pipeline.draw_result(display_frame, result, show_keypoints=True)
            cam_surf = cvframe_to_surface(display_frame)

            draw_ui(canvas, game, result, fps, cam_surf, _ready_counter)
            pygame.display.flip()
            clock.tick(60)

    except KeyboardInterrupt:
        pass
    finally:
        _stop.set()
        cap.release()
        pygame.quit()
        print("[退出]")


if __name__ == "__main__":
    main()
