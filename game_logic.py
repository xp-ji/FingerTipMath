# 出题和打分部分
# 1. 出题（chu_ti）
# 2. 最后评价（gei_pingjia）
# 3. 答对答错说什么（ENCOURAGE_RIGHT 和 ENCOURAGE_WRONG）

import random


# 答对时随机选一句鼓励
ENCOURAGE_RIGHT = [
    "太棒了！",
    "完全正确！",
    "真厉害！",
    "答对啊！好样的！",
    "牛！继续保持！",
]

# 答错时随机选一句鼓励
ENCOURAGE_WRONG = [
    "没关系，下次继续！",
    "再想想，你能行！",
    "加油，差一点点！",
    "失误了，下题加把劲！",
]


def chu_ti(q_idx, total):
    # 出一道口算题，答案在 1-9（不出 0，因为 0 和握拳手势太像了）
    op = random.choice(['+', '-'])

    if op == '+':
        a = random.randint(1, 8)
        b = random.randint(1, 9 - a)
        ans = a + b
    else:
        a = random.randint(2, 9)
        b = random.randint(1, a - 1)
        ans = a - b

    return a, op, b, ans


def gei_pingjia(score, total):
    # 根据得分给评价（满分100分）
    if score == 100:
        return "满分！你是数学天才！"
    if score >= 90:
        return "非常棒，只差一点满分！"
    if score >= 70:
        return "答得不错，继续加油！"
    if score >= 50:
        return "还可以，多练练就更好啊！"
    return "下次一定能做得更好！"
