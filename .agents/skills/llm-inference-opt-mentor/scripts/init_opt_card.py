#!/usr/bin/env python3
"""
Helper CLI for the `llm-inference-opt-mentor` skill.

Features (Python 3 stdlib only, zero external dependencies):
  - create  : Initialize a numbered optimization principle card and refresh INDEX.md
  - list    : List cards (all or within the last N days) with wall/layer breakdown
  - reindex : Rebuild playbook/INDEX.md from all cards in playbook/cards/
  - weekly  : Generate a weekly meta-pattern consolidation draft in playbook/weekly/
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

SKILL_ROOT = Path(__file__).resolve().parent.parent
RESOURCES_DIR = SKILL_ROOT / "resources"

VALID_WALLS = ("compute", "memory_bw", "capacity", "overhead")
VALID_LAYERS = ("algorithm", "scheduler", "graph", "kernel", "comm")
VALID_LEVELS = ("L1", "L2", "L3")

WALL_LABELS = {
    "compute": "算力墙 (Compute)",
    "memory_bw": "显存带宽墙 (Memory BW)",
    "capacity": "显存容量墙 (Capacity)",
    "overhead": "气泡与开销墙 (Overhead/Comm)",
}


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug or "optimization"


def parse_frontmatter(path: Path) -> Dict[str, str]:
    """Parse flat YAML frontmatter key: value pairs without PyYAML."""
    meta: Dict[str, str] = {}
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return meta
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        val = val.strip().strip('"').strip("'")
        meta[key.strip()] = val
    return meta


def load_cards(cards_dir: Path) -> List[Dict[str, str]]:
    if not cards_dir.exists():
        return []
    cards: List[Dict[str, str]] = []
    for md in sorted(cards_dir.glob("*.md")):
        meta = parse_frontmatter(md)
        if not meta.get("id"):
            continue
        meta["_path"] = str(md)
        meta["_filename"] = md.name
        cards.append(meta)
    cards.sort(key=lambda c: (c.get("date", ""), c.get("id", "")), reverse=True)
    return cards


def next_card_id(cards: List[Dict[str, str]]) -> str:
    max_num = 0
    for c in cards:
        m = re.match(r"OPT-(\d+)", c.get("id", ""))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return f"OPT-{max_num + 1:03d}"


def rebuild_index(playbook_dir: Path) -> Path:
    cards_dir = playbook_dir / "cards"
    cards = load_cards(cards_dir)
    index_path = playbook_dir / "INDEX.md"

    wall_counts = Counter(c.get("wall", "unknown") for c in cards)
    now_str = dt.date.today().isoformat()

    lines = [
        "# 大模型推理优化原理卡片总索引",
        "",
        f"> 最后更新：`{now_str}` ｜ 累计沉淀卡片：**{len(cards)}** 张",
        "",
        "## 四大物理墙分布",
        "",
        "| 物理墙 | 累计卡片数 |",
        "| :--- | :---: |",
    ]
    for w in VALID_WALLS:
        lines.append(f"| {WALL_LABELS[w]} | {wall_counts.get(w, 0)} |")

    lines.extend(
        [
            "",
            "## 卡片列表（按时间倒序）",
            "",
            "| 编号 | 日期 | 标题 | 级别 | 层级 | 物理墙 | 元模式 |",
            "| :--- | :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
    )

    if not cards:
        lines.append("| - | - | *暂无卡片，可通过 Skill Mode C 或脚本创建第一张卡片* | - | - | - | - |")
    else:
        for c in cards:
            rel_link = f"./cards/{c['_filename']}"
            lines.append(
                f"| `{c.get('id', '-')}` | {c.get('date', '-')} | "
                f"[{c.get('title', c['_filename'])}]({rel_link}) | "
                f"{c.get('level', '-')} | `{c.get('layer', '-')}` | "
                f"`{c.get('wall', '-')}` | {c.get('pattern', '-')} |"
            )

    lines.append("")
    playbook_dir.mkdir(parents=True, exist_ok=True)
    index_path.write_text("\n".join(lines), encoding="utf-8")
    return index_path


def cmd_create(args: argparse.Namespace) -> int:
    playbook_dir = Path(args.playbook_dir).resolve()
    cards_dir = playbook_dir / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)

    cards = load_cards(cards_dir)
    card_id = next_card_id(cards)
    date_str = args.date or dt.date.today().isoformat()
    slug = slugify(args.slug or args.title)
    filename = f"{date_str}-{card_id.lower()}-{slug}.md"
    target = cards_dir / filename

    template_path = RESOURCES_DIR / "opt-card-template.md"
    if not template_path.exists():
        print(f"[ERROR] Template not found: {template_path}", file=sys.stderr)
        return 1

    content = template_path.read_text(encoding="utf-8")
    replacements = {
        "{{ID}}": card_id,
        "{{DATE}}": date_str,
        "{{TITLE}}": args.title,
        "{{LEVEL}}": args.level,
        "{{LAYER}}": args.layer,
        "{{WALL}}": args.wall,
        "{{PATTERN}}": args.pattern,
    }
    for k, v in replacements.items():
        content = content.replace(k, v)

    target.write_text(content, encoding="utf-8")
    index_path = rebuild_index(playbook_dir)
    print(f"Created card : {target}")
    print(f"Updated index: {index_path}")
    return 0


def filter_cards_by_days(cards: List[Dict[str, str]], days: Optional[int]) -> List[Dict[str, str]]:
    if days is None:
        return cards
    cutoff = dt.date.today() - dt.timedelta(days=days)
    filtered: List[Dict[str, str]] = []
    for c in cards:
        try:
            d = dt.date.fromisoformat(c.get("date", ""))
        except ValueError:
            continue
        if d >= cutoff:
            filtered.append(c)
    return filtered


def cmd_list(args: argparse.Namespace) -> int:
    playbook_dir = Path(args.playbook_dir).resolve()
    cards = filter_cards_by_days(load_cards(playbook_dir / "cards"), args.days)

    scope = f"last {args.days} days" if args.days is not None else "all time"
    print(f"Found {len(cards)} card(s) ({scope}) in {playbook_dir / 'cards'}:")
    for c in cards:
        print(
            f"  - [{c.get('id')}] ({c.get('date')}) {c.get('title')} "
            f"| {c.get('level')} | {c.get('layer')} × {c.get('wall')} | {c.get('pattern')}"
        )

    if cards:
        wall_counts = Counter(c.get("wall", "unknown") for c in cards)
        summary = ", ".join(f"{w}={wall_counts.get(w, 0)}" for w in VALID_WALLS)
        print(f"Wall distribution: {summary}")
    return 0


def cmd_reindex(args: argparse.Namespace) -> int:
    playbook_dir = Path(args.playbook_dir).resolve()
    index_path = rebuild_index(playbook_dir)
    print(f"Rebuilt index: {index_path}")
    return 0


def cmd_weekly(args: argparse.Namespace) -> int:
    playbook_dir = Path(args.playbook_dir).resolve()
    weekly_dir = playbook_dir / "weekly"
    weekly_dir.mkdir(parents=True, exist_ok=True)

    today = dt.date.today()
    iso_year, iso_week, _ = today.isocalendar()
    week_label = args.week or f"{iso_year}-W{iso_week:02d}"
    start_date = (today - dt.timedelta(days=args.days)).isoformat()
    date_range = f"{start_date} ~ {today.isoformat()}"

    cards = filter_cards_by_days(load_cards(playbook_dir / "cards"), args.days)
    if cards:
        table_rows = [
            f"| `{c.get('id', '-')}` | [{c.get('title', '-')}](../cards/{c['_filename']}) | "
            f"`{c.get('layer', '-')}` | `{c.get('wall', '-')}` | {c.get('pattern', '-')} | {c.get('level', '-')} |"
            for c in cards
        ]
        cards_table = "\n".join(table_rows)
    else:
        cards_table = "| - | *本周期内暂无新增卡片* | - | - | - | - |"

    template_path = RESOURCES_DIR / "weekly-digest-template.md"
    if not template_path.exists():
        print(f"[ERROR] Template not found: {template_path}", file=sys.stderr)
        return 1

    wall_counts = Counter(c.get("wall", "unknown") for c in cards)
    content = template_path.read_text(encoding="utf-8")
    content = (
        content.replace("{{WEEK}}", week_label)
        .replace("{{DATE_RANGE}}", date_range)
        .replace("{{CARDS_COUNT}}", str(len(cards)))
        .replace("{{CARDS_TABLE}}", cards_table)
        .replace("{{COUNT_COMPUTE}}", str(wall_counts.get("compute", 0)))
        .replace("{{COUNT_MEMORY_BW}}", str(wall_counts.get("memory_bw", 0)))
        .replace("{{COUNT_CAPACITY}}", str(wall_counts.get("capacity", 0)))
        .replace("{{COUNT_OVERHEAD}}", str(wall_counts.get("overhead", 0)))
    )

    target = weekly_dir / f"{week_label}.md"
    target.write_text(content, encoding="utf-8")
    print(f"Created weekly digest: {target} (cards included: {len(cards)})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage LLM inference optimization principle cards and weekly digests."
    )
    parser.add_argument(
        "--playbook-dir",
        default="./playbook",
        help="Path to the playbook directory (default: ./playbook)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create", help="Create a new optimization principle card")
    p_create.add_argument("--title", required=True, help="Short descriptive title")
    p_create.add_argument("--slug", default="", help="ASCII kebab-case filename slug")
    p_create.add_argument("--wall", required=True, choices=VALID_WALLS, help="Target physical wall")
    p_create.add_argument("--layer", required=True, choices=VALID_LAYERS, help="System layer")
    p_create.add_argument("--level", default="L3", choices=VALID_LEVELS, help="Optimization tier")
    p_create.add_argument("--pattern", required=True, help="Meta-pattern label (e.g., M1 算子融合)")
    p_create.add_argument("--date", default="", help="Override date (YYYY-MM-DD)")
    p_create.set_defaults(func=cmd_create)

    p_list = sub.add_parser("list", help="List existing optimization cards")
    p_list.add_argument("--days", type=int, default=None, help="Only include cards from last N days")
    p_list.set_defaults(func=cmd_list)

    p_reindex = sub.add_parser("reindex", help="Rebuild playbook/INDEX.md")
    p_reindex.set_defaults(func=cmd_reindex)

    p_weekly = sub.add_parser("weekly", help="Generate a weekly consolidation digest")
    p_weekly.add_argument("--days", type=int, default=7, help="Lookback window in days (default: 7)")
    p_weekly.add_argument("--week", default="", help="Override ISO week label (e.g., 2026-W49)")
    p_weekly.set_defaults(func=cmd_weekly)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
