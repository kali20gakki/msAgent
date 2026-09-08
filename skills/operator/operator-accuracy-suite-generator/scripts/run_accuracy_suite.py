#!/usr/bin/env python3
"""运行精度测试套：对每个用例构造输入、比对 CPU 参考 vs NPU 优化算子。

复用 compare-result-analyzer 的 _verify_core.py 容差表（dtype 自适应 atol/rtol），
比对口径与 verify_op.py 一致。--dry-run 只生成执行计划不实际跑（默认）；--exec 实际执行。

用法:
  # 只生成执行计划
  python3 scripts/run_accuracy_suite.py \\
      --suite test_suite.json \\
      --op-name "triton_flash_attn" \\
      --ref "torch.nn.functional.scaled_dot_product_attention" \\
      --compare-analyzer-dir /path/to/compare-result-analyzer \\
      --output results/

  # 实际执行（需 torch + torch_npu）：op/ref 可为 dotted 路径或 file.py:attr
  python3 scripts/run_accuracy_suite.py \\
      --suite test_suite.json \\
      --op-name /path/to/kernel.py:flash_attn \\
      --ref "torch.nn.functional.scaled_dot_product_attention" \\
      --exec --device npu \\
      --compare-analyzer-dir /path/to/compare-result-analyzer \\
      --output results/

  # 非标准签名：用自定义输入构造器（定义 build_inputs(case) ->
  # {"ref": (args, kwargs), "npu": (args, kwargs)}）
  python3 scripts/run_accuracy_suite.py --suite test_suite.json \\
      --op-name my_op --ref "torch.matmul" \\
      --input-builder /path/to/builder.py --exec --output results/
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import traceback
import zlib
from pathlib import Path

# 与 compare-result-analyzer/_verify_core.py 的 _DTYPE_TOLERANCE 一致（兜底表）
FALLBACK_DTYPE_TOLERANCE = {
    "torch.float64": (1e-9, 1e-7),
    "torch.float32": (1e-4, 1e-3),
    "torch.float16": (1e-3, 1e-3),
    "torch.bfloat16": (5e-3, 5e-3),
}

DEFAULT_REF = {
    "matmul": "torch.matmul",
    "flash_attention": "torch.nn.functional.scaled_dot_product_attention",
    "rms_norm": "torch.nn.functional.rms_norm",
}


def try_import_verify_core(compare_dir: str):
    """尝试加载 compare-result-analyzer 的 _verify_core 比对引擎（取容差表）。"""
    core_path = Path(compare_dir) / "scripts" / "_verify_core.py"
    if not core_path.exists():
        return None
    spec = importlib.util.spec_from_file_location("_verify_core", core_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resolve_callable(spec: str, default_attr: str | None = None):
    """解析 callable：dotted 导入路径（torch.matmul）或 file.py[:attr]。

    file.py 不带 :attr 时用 default_attr（--input-builder 传 build_inputs）。
    """
    if ":" in spec:
        path_str, attr = spec.rsplit(":", 1)
    elif spec.endswith(".py"):
        path_str, attr = spec, default_attr or ""
    else:
        path_str, attr = None, None
    if path_str and path_str.endswith(".py"):
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {path}")
        if not attr:
            raise ValueError(f"{spec} 缺少 :attr（或未提供 default_attr）")
        mod_spec = importlib.util.spec_from_file_location(
            path.stem + "_loaded", path)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
        return getattr(mod, attr)
    module_path, _, attr = spec.rpartition(".")
    if not module_path:
        raise ValueError(f"无法解析 callable: {spec}")
    mod = importlib.import_module(module_path)
    return getattr(mod, attr)


def dtype_of(name: str):
    import torch
    return {
        "fp16": torch.float16, "float16": torch.float16,
        "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        "fp32": torch.float32, "float32": torch.float32,
        "fp64": torch.float64, "float64": torch.float64,
    }[str(name).lower()]


def effective_tolerance(dtype, verify_core):
    key = str(dtype)
    table = None
    if verify_core is not None:
        table = getattr(verify_core, "_DTYPE_TOLERANCE", None)
    if table is None:
        table = FALLBACK_DTYPE_TOLERANCE
    for k, (atol, rtol) in table.items():
        if k in key or key in k:
            return atol, rtol
    return 1e-4, 1e-3


def build_inputs(op_type: str, case: dict):
    """按算子语义构造输入，返回 {"ref": (args, kwargs), "npu": (args, kwargs)}。

    内置构造面向标准 torch 风格签名；非标准签名的算子用 --input-builder 覆盖。
    CPU/NPU 用同一份数据（先 CPU 构造，NPU 侧 .to(device)），确保 diff 只反映计算差异。
    """
    import torch
    dtype = dtype_of(case.get("dtypes", case.get("dtype", "fp16")))

    if op_type == "matmul":
        M, N, K = case.get("M", 128), case.get("N", 128), case.get("K", 128)
        a = torch.randn(M, K, dtype=torch.float32).to(dtype)
        b = torch.randn(K, N, dtype=torch.float32).to(dtype)
        return {"ref": ((a, b), {}), "npu": ((a, b), {})}

    if op_type == "flash_attention":
        B = case.get("batch", 1)
        H = case.get("heads", 8)
        S = case.get("seq_len", 128)
        D = case.get("head_dim", 64)
        G = max(1, int(case.get("groups", 1)))
        H_kv = max(1, H // G)
        q = torch.randn(B, H, S, D, dtype=torch.float32).to(dtype)
        k = torch.randn(B, H_kv, S, D, dtype=torch.float32).to(dtype)
        v = torch.randn(B, H_kv, S, D, dtype=torch.float32).to(dtype)
        ref_kwargs = {}
        if case.get("causal"):
            ref_kwargs["is_causal"] = True
        if case.get("mask"):
            ref_kwargs["attn_mask"] = torch.zeros(
                B, H, S, S, dtype=torch.bool)
        if H_kv != H:
            ref_kwargs["enable_gqa"] = True
        return {"ref": ((q, k, v), dict(ref_kwargs)), "npu": ((q, k, v), dict(ref_kwargs))}

    if op_type == "rms_norm":
        B, S = case.get("batch", 1), case.get("seq", 128)
        D = case.get("D", 1024)
        x = torch.randn(B, S, D, dtype=torch.float32).to(dtype)
        w = torch.randn(D, dtype=torch.float32).to(dtype)
        eps = float(case.get("epsilon", 1e-5))
        zero = bool(case.get("zero_input", False))
        if zero:
            x = torch.zeros_like(x)
        # F.rms_norm(x, normalized_shape, weight, eps=)
        return {"ref": ((x, (D,), w), {"eps": eps}), "npu": ((x, w, eps), {})}

    raise ValueError(
        f"op_type={op_type} 无内置输入构造（rope/moe 等签名差异大），"
        f"请用 --input-builder 提供自定义构造器")


def to_device(obj, device, torch):
    if hasattr(obj, "to"):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device, torch) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return type(obj)(to_device(o, device, torch) for o in obj)
    return obj


def flatten_outputs(out):
    if isinstance(out, (tuple, list)):
        return list(out)
    return [out]


def inject_abnormal(tensors, bittype: str, torch):
    """对第一组浮点输入注入异常位型（返回新 tensor，不改原值）。"""
    for i, t in enumerate(tensors):
        if torch.is_floating_point(t):
            if bittype == "nan":
                t = t.clone()
                t.view(-1)[:: max(1, t.numel() // 8)] = float("nan")
            elif bittype == "inf":
                t = t.clone()
                t.view(-1)[:: max(1, t.numel() // 8)] = float("inf")
                t.view(-1)[1:: max(1, t.numel() // 4)] = float("-inf")
            elif bittype == "zero":
                t = torch.zeros_like(t)
            elif bittype == "maxval":
                t = torch.full_like(t, torch.finfo(t.dtype).max)
            else:
                raise ValueError(f"未知异常位型: {bittype}")
            tensors = list(tensors)
            tensors[i] = t
            return tensors
    raise ValueError("输入中没有浮点 tensor，无法注入异常位型")


def compare_outputs(ref_outs, npu_outs, atol: float, rtol: float, torch):
    """比对输出列表：返回 (passed, metrics)。

    两级判定口径均落盘：
    - strict（compare-result-analyzer `_verify_engine.py` 口径）：
      shape_match AND (max_diff < atol) AND (max_rel_err < rtol × 100)
    - similarity（ascend-fusion-op-replace / vllm E2E 单算子门禁口径）：
      cosine_similarity > 0.999 OR max_diff < atol
    最终 passed = shape 一致 AND NaN/Inf 位置一致 AND (strict OR similarity)。
    max_rel_err 为百分比（|NPU - CPU| / |CPU| × 100）。
    """
    if len(ref_outs) != len(npu_outs):
        return False, {"reason": f"输出个数不一致: {len(ref_outs)} vs {len(npu_outs)}"}
    metrics = {"max_diff": 0.0, "max_rel_err": 0.0, "cosine_similarity": None,
               "strict_pass": True, "similarity_pass": False,
               "nan_inf_pos_match": True}
    passed = True
    for r, n in zip(ref_outs, npu_outs):
        r = r.detach().float().cpu()
        n = n.detach().float().cpu()
        if r.shape != n.shape:
            return False, {"reason": f"shape 不一致: {tuple(r.shape)} vs {tuple(n.shape)}",
                           "max_diff": 0.0, "max_rel_err": 0.0,
                           "cosine_similarity": None, "strict_pass": False,
                           "similarity_pass": False, "nan_inf_pos_match": False}
        # NaN/Inf 位置一致性（不一致即 fail，避免"全 NaN 一致即 pass"之外的退化）
        pos_match = bool(
            torch.equal(torch.isnan(r), torch.isnan(n))
            and torch.equal(torch.isinf(r), torch.isinf(n)))
        metrics["nan_inf_pos_match"] = metrics["nan_inf_pos_match"] and pos_match
        valid = ~(torch.isnan(r) | torch.isinf(r) | torch.isnan(n) | torch.isinf(n))
        if valid.any():
            rv = r[valid]
            nv = n[valid]
            diff = (nv - rv).abs()
            max_diff = diff.max().item()
            # 相对误差（百分比），与 _verify_engine.py 同口径
            max_rel = (diff / rv.abs().clamp(min=1e-12)).max().item() * 100
            metrics["max_diff"] = max(metrics["max_diff"], max_diff)
            metrics["max_rel_err"] = max(metrics["max_rel_err"], max_rel)
            cos = None
            if rv.numel():
                cos = torch.nn.functional.cosine_similarity(
                    nv.flatten().unsqueeze(0), rv.flatten().unsqueeze(0)).item()
                metrics["cosine_similarity"] = cos
            strict = (max_diff < atol) and (max_rel < rtol * 100)
            similar = (cos is not None and cos > 0.999) or (max_diff < atol)
        else:
            # 双方全 NaN/Inf：只要位置一致即视为一致（数值无意义）
            strict = similar = True
        metrics["strict_pass"] = metrics["strict_pass"] and strict
        metrics["similarity_pass"] = metrics["similarity_pass"] or similar
        if not (pos_match and (strict or similar)):
            if not pos_match:
                metrics["reason"] = "NaN/Inf 位置不一致（校验链退化风险）"
            passed = False
    return passed, metrics


def run_case(case_id, params, op_type, ref_fn, npu_fn, device, verify_core,
             input_builder, torch, abnormal=None):
    result = {"case_id": case_id, "params": params, "status": "error",
              "passed": None}
    try:
        # 用 crc32 做 case 级稳定种子（hash() 跨进程随机化，不可用）
        torch.manual_seed(zlib.crc32(case_id.encode()) % (2 ** 31))
        if input_builder is not None:
            built = input_builder(params)
        else:
            built = build_inputs(op_type, params)
        ref_args, ref_kwargs = built["ref"]
        npu_args, npu_kwargs = built["npu"]
        if abnormal:
            ref_args = inject_abnormal(list(ref_args), abnormal, torch)
            npu_args = inject_abnormal(list(npu_args), abnormal, torch)
        ref_out = ref_fn(*ref_args, **ref_kwargs)
        npu_args_d = to_device(npu_args, device, torch)
        npu_kwargs_d = to_device(npu_kwargs, device, torch)
        npu_out = npu_fn(*npu_args_d, **npu_kwargs_d)
        if device != "cpu" and hasattr(torch, "npu"):
            torch.npu.synchronize()
        dtype = npu_args_d[0].dtype if getattr(npu_args_d, "__len__", 0) else torch.float32
        atol, rtol = effective_tolerance(dtype, verify_core)
        ref_outs = flatten_outputs(ref_out)
        npu_outs = flatten_outputs(npu_out)
        # 输出搬回 CPU 再比对
        npu_outs = [o.detach().cpu() if hasattr(o, "detach") else o for o in npu_outs]
        passed, metrics = compare_outputs(ref_outs, npu_outs, atol, rtol, torch)
        result.update({
            "status": "pass" if passed else "fail",
            "passed": passed,
            "atol": atol, "rtol": rtol,
            "abnormal": abnormal,
            **metrics,
        })
    except Exception as e:  # noqa: BLE001 单用例失败不阻断整套
        result["status"] = "error"
        result["passed"] = False
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc(limit=4)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run accuracy test suite")
    parser.add_argument("--suite", required=True, help="gen_test_suite.py 生成的 test_suite.json")
    parser.add_argument("--op-name", required=True,
                        help="NPU 算子（exec 模式下为 dotted 路径或 file.py:attr，"
                             "如 /path/to/kernel.py:flash_attn）")
    parser.add_argument("--ref", default=None,
                        help="CPU 参考实现（dotted 路径或 file.py:attr；"
                             "matmul/flash_attention/rms_norm 有默认）")
    parser.add_argument("--compare-analyzer-dir", default=None,
                        help="compare-result-analyzer skill 根目录（取容差表，可选）")
    parser.add_argument("--output", required=True, help="结果输出目录")
    parser.add_argument("--input-builder", default=None,
                        help="自定义输入构造器 file.py（定义 build_inputs(case)），"
                             "非标准签名的算子必填")
    parser.add_argument("--device", default="npu", help="NPU 设备（默认 npu 即 npu:0，受 ASCEND_RT_VISIBLE_DEVICES 控制）")
    parser.add_argument("--dry-run", action="store_true", default=True, help="只生成执行计划不实际跑（默认开）")
    parser.add_argument("--exec", dest="dry_run", action="store_false", help="实际执行（需 torch + torch_npu）")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    cases = suite.get("cases", [])
    op_type = suite.get("op_type", "matmul")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    verify_core = None
    torch = None
    npu_fn = ref_fn = input_builder = None
    if not args.dry_run:
        try:
            import torch as _torch
            torch = _torch
        except ImportError as e:
            print(f"[ERROR] 执行模式需要 torch：{e}", file=sys.stderr)
            return 1
        if args.device != "cpu":
            try:
                import torch_npu  # noqa: F401
            except ImportError as e:
                print(f"[ERROR] NPU 执行模式需要 torch_npu：{e}（或 --device cpu）",
                      file=sys.stderr)
                return 1
        if args.compare_analyzer_dir:
            verify_core = try_import_verify_core(args.compare_analyzer_dir)
            if verify_core is None:
                print(f"[WARN] 未找到 {args.compare_analyzer_dir}/scripts/_verify_core.py，"
                      f"用内置容差表", file=sys.stderr)
        ref_spec = args.ref or DEFAULT_REF.get(op_type)
        if not ref_spec:
            print(f"[ERROR] op_type={op_type} 无默认 CPU 参考，请传 --ref", file=sys.stderr)
            return 1
        try:
            ref_fn = resolve_callable(ref_spec)
            npu_fn = resolve_callable(args.op_name)
        except Exception as e:  # noqa: BLE001
            print(f"[ERROR] 解析 op/ref callable 失败：{e}\n"
                  f"        --op-name/--ref 需为 dotted 路径（torch.matmul）或 file.py:attr",
                  file=sys.stderr)
            return 1
        if args.input_builder:
            try:
                input_builder = resolve_callable(args.input_builder,
                                                 default_attr="build_inputs")
            except Exception as e:  # noqa: BLE001
                print(f"[ERROR] 加载 --input-builder 失败：{e}", file=sys.stderr)
                return 1
        print(f"[exec] op={args.op_name} ref={ref_spec} device={args.device} "
              f"cases={len(cases)}")

    plan = []
    failed = errored = 0
    for i, case in enumerate(cases, 1):
        case_id = f"case_{i:03d}"
        if args.dry_run:
            plan.append({
                "case_id": case_id, "params": case,
                "npu_op": args.op_name, "ref": args.ref or DEFAULT_REF.get(op_type),
                "dtype": case.get("dtypes", case.get("dtype", "fp16")),
                "status": "planned",
                "note": "dry-run：实际执行加 --exec（需 torch + torch_npu）",
            })
            continue
        result = run_case(case_id, case, op_type, ref_fn, npu_fn, args.device,
                          verify_core, input_builder, torch)
        (out_dir / f"{case_id}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        if result["status"] == "fail":
            failed += 1
        elif result["status"] == "error":
            errored += 1
        plan.append(result)

    for ab in suite.get("abnormal_cases", []):
        case_id = f"abnormal_{ab['name']}"
        if args.dry_run:
            plan.append({
                "case_id": case_id, "params": {"bittype": ab["name"]},
                "npu_op": args.op_name, "ref": args.ref,
                "audit": ab.get("audit", ""), "status": "planned",
            })
            continue
        base_case = cases[0] if cases else {}
        result = run_case(case_id, base_case, op_type, ref_fn, npu_fn,
                          args.device, verify_core, input_builder, torch,
                          abnormal=ab["name"])
        (out_dir / f"{case_id}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
            encoding="utf-8")
        if result["status"] == "fail":
            failed += 1
        elif result["status"] == "error":
            errored += 1
        plan.append(result)

    plan_path = out_dir / "execution_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False, default=str) + "\n",
                         encoding="utf-8")
    print(f"Execution plan saved: {plan_path} ({len(plan)} cases)")
    if args.dry_run:
        print("  --dry-run：只生成计划。实际执行加 --exec（需 torch + torch_npu 环境）")
    else:
        passed = sum(1 for r in plan if r.get("status") == "pass")
        print(f"  --exec 完成：pass={passed} fail={failed} error={errored}")
        print(f"  逐用例结果见 {out_dir}/case_*.json，汇总报告用 accuracy_report.py 生成")
        return 0 if (failed == 0 and errored == 0) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
