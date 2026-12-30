"""Run one staged skill in a private Isaac Sim and SkyRUA session."""
import argparse
import json
import os
import re
import signal
import sys
import time
from uuid import uuid4

from .mining_segments import learning_trace
from .program import ARMS, IDENTIFIER, validate
from .store import Store, occupancy, program_hash
from .validation import check_sources, evaluate, evaluate_direct


def _write_validation(path, evidence):
    data = json.dumps(evidence, ensure_ascii=False, allow_nan=False, indent=2)
    temp = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(data + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _paired(store, skill, library, folder, progress, transfer_task):
    ids = {example["episode"] for example in skill.get("examples", [])}
    if not ids.issubset(skill["sources"]):
        raise ValueError("配对示范与来源实验 ID 不一致")
    try:
        episodes = {eid: learning_trace(store.episode(eid)) for eid in ids}
    except KeyError as exc:
        raise ValueError(f"缺少原始示范实验 {exc}，无法完成配对验证") from None
    check_sources(store, skill, episodes, {s["id"]: s for s in library["skills"]})
    tested = {pair["baseline"]["layout"] for old in store.runs() for candidate in old["candidates"]
              if candidate["id"] == skill["id"]
              for entry in candidate.get("validation", {}).get("robots", {}).values()
              for pair in entry.get("pairs", [])}
    evaluate(skill, episodes, library, folder, progress, transfer_task, tested)


def validate_run(store, run_id, skill_id, *, task=None, robot=None, variant="standard", eval_seed=2,
                 seed=0, params=None, paired=False, transfer_task=None):
    """Serialize trials against experiments and library changes. Only a pass enters review."""
    if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not IDENTIFIER.fullmatch(skill_id):
        raise ValueError("无效的验证批次或技能 ID")
    with occupancy(True, root=store.root), store.library_lock(automatic=True):
        run = store.run(run_id)
        candidates = run["candidates"]
        if (run.get("source") not in ("bundle", "revalidation") or len(candidates) != 1
                or candidates[0]["id"] != skill_id or candidates[0].get("published")
                or candidates[0].get("rejected") or run["status"] not in ("draft", "running", "review", "failed")):
            raise ValueError("请先建立单技能的待验证候选")
        skill = candidates[0]
        library = store.library()
        if run["base"] != library["version"]:
            raise ValueError("技能库已更新，请重新导入技能后验证")
        root = store.root / "validation" / run_id / skill_id
        if root.resolve() != root:
            raise ValueError("验证结果目录不能使用符号链接")
        attempt = root / uuid4().hex
        attempt.mkdir(mode=0o700, parents=True)
        mode = "paired" if paired else "direct"
        skill.update(stats={}, validation={"passed": False, "reasons": ["正在验证"]})
        store.update_run(run, status="running", progress="正在检查候选", error="", ended=None,
                         validation_started=time.time())

        def progress(message):
            store.update_run(run, progress=message)
            print(message, flush=True)

        try:
            validate(skill)
            model, = skill["robots"]
            if robot is not None and model != robot:
                raise ValueError("机型与技能声明不匹配")
            existing = {item["id"]: item for item in library["skills"]}
            for sid in skill["dependencies"]:
                if (sid not in existing or model not in existing[sid]["robots"]
                        or skill.get("requires", {}).get(sid) != program_hash(existing[sid])):
                    raise ValueError(f"技能依赖 {sid} 缺失或已变更，请重新导入")
            if paired:
                _paired(store, skill, library, attempt, progress, transfer_task)
            else:
                case = dict(task=task or skill["tasks"][0], robot=model, variant=variant, eval_seed=eval_seed, seed=seed)
                if params is None:
                    params = skill.get("example_kwargs")
                    if params is None:
                        params = skill["examples"][0]["kwargs"] if skill.get("examples") else {}
                evaluate_direct(skill, case, params, library, attempt / "trial", progress)
        except (Exception, KeyboardInterrupt) as exc:
            reason = "验证已取消" if isinstance(exc, KeyboardInterrupt) else str(exc) or type(exc).__name__
            skill["validation"] = dict(passed=False, reasons=[reason], robots={}, hash=program_hash(skill))
        evidence = skill["validation"]
        evidence.update(mode=mode, evidence_path=str(root / "validation.json"), folder=str(attempt),
                        started=run["validation_started"], ended=time.time(), library_version=run["base"])
        try:
            _write_validation(attempt / "validation.json", evidence)
            _write_validation(root / "validation.json", evidence)
        except OSError as exc:
            evidence.update(passed=False, reasons=[f"保存验证报告失败，{exc}"])
        passed = evidence["passed"]
        message = "仿真验证通过，等待审核" if passed else "仿真验证未通过"
        error = "\n".join(evidence["reasons"])
        store.update_run(run, status="review" if passed else "failed", progress=message, error=error, ended=time.time())
        print(error or message, flush=True)
        return run


def _parameters(value):
    params = json.loads(value)
    if not isinstance(params, dict):
        raise argparse.ArgumentTypeError("--params 需要 JSON 对象")
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--task")
    parser.add_argument("--robot", choices=ARMS)
    parser.add_argument("--variant", choices=("standard", "random"), default="standard")
    parser.add_argument("--eval-seed", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--params", type=_parameters)
    parser.add_argument("--paired", action="store_true")
    parser.add_argument("--transfer-task")
    args = vars(parser.parse_args())
    if args["transfer_task"] and not args["paired"]:
        parser.error("--transfer-task 需要 --paired")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        run = validate_run(Store(), args.pop("run"), args.pop("skill"), **args)
    except (KeyError, ValueError, RuntimeError, OSError) as exc:
        print(f"无法启动验证，{exc}", file=sys.stderr, flush=True)
        return 2
    return 0 if run["status"] == "review" else 1


if __name__ == "__main__":
    sys.exit(main())
