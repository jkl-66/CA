"""Group-meeting chart: necrosis design comparison (original P2C vs ours before/after)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_font = None
for fn in ['SimHei', 'Microsoft YaHei', 'Noto Sans SC']:
    try:
        font_manager.findfont(fn, fallback_to_default=False); _font = fn; break
    except: pass
if _font: matplotlib.rcParams['font.sans-serif'] = [_font, 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

OUT = "D:/code/JHU_CA/output_interaction_v2"
os.makedirs(OUT, exist_ok=True)

# ===== Panel 1: necrosis mechanism design comparison (table-style) =====
fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.3)

# --- Top: mechanism comparison table ---
ax = fig.add_subplot(gs[0])
ax.axis('off')
rows = [
    ["坏死机制", "原版 Pixel2Cancer", "我们（修复前 R3）", "我们（修复后，P2C式）"],
    ["触发方式", "生长后一次性阶段\n50% 概率 + steps>30", "每步对所有拥挤细胞\n10% 概率死亡", "生长后一次性阶段\n50% 概率 + steps>30"],
    ["死亡对象", "state=-1 核心感染\n相邻成熟细胞(==threshold)", "occupied>18/26 的\n致密内部细胞", "state=-1 核心感染\n相邻成熟细胞(==threshold)"],
    ["扩散控制", "int(steps/7+1) 步感染\n(核心坏死)", "200 步线性累积\n(无上限)", "death_steps=8 步感染\n(核心坏死)"],
    ["坏死比例", "核心坏死 5-15%", "29.3-31.8% (平均30.4%)", "0-17% (触发时)\n平均 ~8%"],
    ["坏死位置", "种子核心 → 向外", "随机致密内部", "种子核心 → 向外"],
]
tbl = ax.table(cellText=rows, loc='center', cellLoc='center')
tbl.auto_set_font_size(False)
tbl.set_fontsize(11)
tbl.scale(1, 2.2)
for j in range(4):
    tbl[0, j].set_facecolor('#4472C4')
    tbl[0, j].set_text_props(color='white', fontweight='bold')
    tbl[0, j].set_facecolor('#D9E2F3') if j > 0 else None
for i in range(1, len(rows)):
    tbl[i, 0].set_facecolor('#EDEDED')
    tbl[i, 0].set_text_props(fontweight='bold')
ax.set_title("坏死机制设计对比：对齐原版 Pixel2Cancer", fontsize=15, fontweight='bold', pad=15)

# --- Bottom: state transition diagram ---
ax2 = fig.add_subplot(gs[1])
ax2.axis('off')

# State transition: empty -> proliferating -> mature -> necrotic
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
states = [
    (0.08, "state=0\n空位", '#F2F2F2', '#666666'),
    (0.30, "state=1..9\n增殖中\n(5-9 前沿)", '#FFF2CC', '#B8860B'),
    (0.52, "state≥10\n成熟肿瘤", '#FCE4D6', '#C0504D'),
    (0.74, "state=-1\n坏死核心", '#4B4B4B', '#FFFFFF'),
    (0.90, "state≥160\n边界/不可侵入", '#D9D9D9', '#333333'),
]
for x, label, fc, tc in states:
    box = FancyBboxPatch((x-0.075, 0.35), 0.15, 0.4, boxstyle="round,pad=0.02",
                         fc=fc, ec='#999999', lw=1.5)
    ax2.add_patch(box)
    ax2.text(x, 0.55, label, ha='center', va='center', fontsize=10,
             color=tc, fontweight='bold')

# Arrows
arrow_specs = [
    (0.155, 0.38, "R1 增殖\n(CAS +1)"),
    (0.415, 0.38, "R2 场驱动侵入\n(softmax+压力)"),
    (0.63, 0.38, "坏死阶段\n(感染扩散)"),
    (0.82, 0.38, "管腔硬约束\n(excluded bit)"),
]
for x, y, label in arrow_specs:
    ar = FancyArrowPatch((x-0.07, 0.55), (x+0.07, 0.55),
                         arrowstyle='-|>', mutation_scale=18, lw=2, color='#2E75B6')
    ax2.add_patch(ar)
    ax2.text(x, y, label, ha='center', va='top', fontsize=9, color='#2E75B6')

ax2.text(0.5, 0.08, "状态转移（修复后）：增殖 → 侵入 → 成熟，坏死仅来自独立的 P2C 式坏死阶段（50% 触发，核心感染扩散 8 步）",
         ha='center', fontsize=11, style='italic')
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "group_meeting_necrosis_design.png"), dpi=170, bbox_inches='tight')
plt.close()
print("saved: group_meeting_necrosis_design.png")
