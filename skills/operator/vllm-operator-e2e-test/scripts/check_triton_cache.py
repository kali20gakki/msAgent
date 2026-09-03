#!/usr/bin/env python3
"""探测和清理 Triton-Ascend JIT 编译缓存。

回灌修改后的 Triton kernel 前必须清理 cache，否则旧 CCE 二进制会污染重编译导致改动不生效。
默认 --probe 只探测不清理；--clean 才实际删除。

用法:
  # 探测 cache 位置和大小
  python3 scripts/check_triton_cache.py --probe

  # 清理 cache（清理前会列清单并要求确认）
  python3 scripts/check_triton_cache.py --clean
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path


def find_cache_dirs() -> list[Path]:
    candidates: list[Path] = []
    env = os.environ.get("TRITON_CACHE_DIR")
    if env:
        p = Path(env).expanduser()
        if p.exists():
            candidates.append(p)
    home_cache = Path.home() / ".triton" / "cache"
    if home_cache.exists():
        candidates.append(home_cache)
    # triton-ascend 可能的额外路径
    ascend_cache = Path.home() / ".cache" / "triton-ascend"
    if ascend_cache.exists():
        candidates.append(ascend_cache)
    return candidates


def dir_size(p: Path) -> str:
    total = 0
    count = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
                count += 1
            except OSError:
                pass
    if total >= 1 << 30:
        return f"{total / (1 << 30):.2f} GB ({count} files)"
    if total >= 1 << 20:
        return f"{total / (1 << 20):.2f} MB ({count} files)"
    return f"{total / (1 << 10):.2f} KB ({count} files)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe/clean Triton-Ascend JIT cache")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--probe", action="store_true", default=True, help="探测 cache 位置和大小（默认）")
    g.add_argument("--clean", action="store_true", help="清理 cache")
    parser.add_argument("--yes", action="store_true", help="清理时跳过确认")
    args = parser.parse_args()

    caches = find_cache_dirs()

    if not caches:
        print("[probe] 未找到 Triton cache 目录（可能服务未跑过，或 cache 在容器内）")
        print("        若改动不生效，检查 $TRITON_CACHE_DIR 或容器内 ~/.triton/cache")
        return 0

    print(f"[probe] 发现 {len(caches)} 个 cache 目录：")
    for c in caches:
        print(f"  {c}  [{dir_size(c)}]")

    if not args.clean:
        print("\n[clean] 如需清理以让 kernel 改动生效，加 --clean（清理后首轮请求会重新 JIT 编译）")
        return 0

    for c in caches:
        if not args.yes:
            ans = input(f"清理 {c}？[y/N] ").strip().lower()
            if ans != "y":
                print(f"  跳过 {c}")
                continue
        try:
            shutil.rmtree(c)
            print(f"  已清理 {c}")
        except OSError as e:
            print(f"  [ERROR] 清理 {c} 失败：{e}", file=sys.stderr)
            return 1
    print("\n[clean] 完成。重启 vLLM 服务后，首轮请求会重新 JIT 编译新 kernel。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
