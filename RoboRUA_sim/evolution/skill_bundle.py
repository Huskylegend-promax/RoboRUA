"""Read eight-file skills as data. Only the existing SkyRUA interpreter runs actions."""

import ast
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import TemporaryDirectory

from . import ROOT
from .program import ARMS, CAMERAS, IDENTIFIER, _value_ok, validate


FILES = ("SKILL.md", "skill.py", "manifest.json", "examples.py", "experience.md",
         "sources.json", "validation.json", "CHANGELOG.md")
FIELDS = ("id", "version", "name", "description", "robots", "tasks", "parameters",
          "dependencies", "preconditions", "limits", "effects", "perception", "recovery")
OPTIONAL = ("start_width_mm", "requires", "transfer_from", "failure_modes", "outputs",
            "objects", "operations")
DOCS = {"SKILL.md": "skill_md", "experience.md": "experience", "CHANGELOG.md": "changelog"}
METHODS = ("goto", "gripper", "both", "sense", "wait", "skill")
TASKS = {s["id"] for s in json.loads((ROOT / "scene_manifest.json").read_text())["scenes"]}


def _require(valid, message):
    if not valid:
        raise ValueError(message)


def _read(folder, filename):
    """Open relative to one directory descriptor. Never follow a file link or block on a pipe."""
    limit = 2 * 1024 * 1024 if filename in ("sources.json", "validation.json") else 128 * 1024
    try:
        fd = os.open(filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
        try:
            _require(stat.S_ISREG(os.fstat(fd).st_mode), f"{filename} 必须是普通文件")
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(limit + 1)
        finally:
            os.close(fd)
        _require(len(data) <= limit, f"{filename} 超过 {limit} 字节")
        content = data.decode("utf-8")
        _require(content.strip() and "\x00" not in content, f"{filename} 内容为空或含空字符")
        return content
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"无法读取 {filename}，请选择包含八个 UTF-8 普通文件的技能目录。{exc}") from None


def _files(path, names):
    try:
        folder = os.open(Path(path), os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise ValueError(f"无法打开技能目录 {path}。{exc}") from None
    try:
        return {name: _read(folder, name) for name in names}
    finally:
        os.close(folder)


def _mapping(pairs):
    result = {}
    for key, value in pairs:
        _require(isinstance(key, str) and key not in result, f"字段重复或键不是字符串 {key!r}")
        result[key] = value
    return result


def _json(files, name):
    try:
        data = json.loads(files[name], object_pairs_hook=_mapping)
        _require(isinstance(data, dict), "顶层必须是 JSON 对象")
        json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
        return data
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"{name} 格式有误。{exc}") from None


def _identifier(value):
    return isinstance(value, str) and IDENTIFIER.fullmatch(value)


def _manifest(files):
    item = _json(files, "manifest.json")
    _require(type(item.get("format_version")) is int and item.pop("format_version") == 1,
             "manifest.json 需要 format_version 为 1")
    missing = set(FIELDS) - item.keys()
    extra = item.keys() - set(FIELDS + OPTIONAL)
    _require(not missing, f"manifest.json 缺少字段 {sorted(missing)}")
    _require(not extra, f"manifest.json 含未知字段 {sorted(extra)}")
    _require(_identifier(item["id"]), "技能 ID 应以英文字母开头，限 96 位字母、数字、下划线或连字符")
    _require(type(item["version"]) is int and item["version"] > 0, "技能版本须为正整数")
    for name in ("name", "description"):
        _require(isinstance(item[name], str) and item[name].strip(), f"{name} 应为非空字符串")
    for name in ("robots", "tasks", "dependencies", "preconditions", "limits", "effects",
                 "recovery", "perception", "failure_modes", "outputs", "operations"):
        values = item.get(name, [])
        _require(isinstance(values, list) and all(isinstance(v, str) and v.strip() for v in values),
                 f"{name} 应为字符串列表")
    robots = item["robots"]
    _require(len(robots) == 1 and robots[0] in ARMS, "每个技能指定一种机型 fr3 或 piper_x")
    _require(item["tasks"] and set(item["tasks"]) <= TASKS, "tasks 应包含平台支持的场景 ID")
    _require(set(item["perception"]) <= set(CAMERAS[robots[0]]), "perception 含机型不支持的相机")
    _require(isinstance(item["parameters"], dict), "parameters 须为对象")
    _require(not item["parameters"].keys() & {"self", "skill_id"}, "参数名与 robot.skills 接口冲突")
    _require(isinstance(item.get("objects", []), list), "objects 须为列表")
    _require("transfer_from" not in item or _identifier(item["transfer_from"]), "transfer_from 技能 ID 无效")
    deps = item["dependencies"]
    _require(all(_identifier(k) for k in deps) and len(set(deps)) == len(deps), "依赖 ID 无效或重复")
    requires = item.get("requires", {})
    _require(isinstance(requires, dict) and set(requires) <= set(deps) and all(
        isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in requires.values()),
        "requires 须为依赖 ID 和对应的程序指纹")
    return item


def read_manifest(path):
    """Read metadata for discovery, without opening source, observations or results."""
    return {"format_version": 1, **_manifest(_files(path, ("manifest.json",)))}


def _parse(source, filename):
    try:
        _require(len(source.encode()) <= 128 * 1024, f"{filename} 过大")
        return ast.parse(source, filename=filename).body
    except (SyntaxError, RecursionError, OverflowError) as exc:
        raise ValueError(f"{filename} 语法错误。{exc}") from None


def _literal(node, depth=0):
    _require(depth <= 12, "参数嵌套超过 12 层")
    if isinstance(node, ast.Constant):
        value = node.value
        if type(value) is int:
            _require(value.bit_length() <= 1023, "整数超出动作数值范围")
        if type(value) is str:
            value.encode("utf-8")
        if type(value) in (str, bool, int) or (type(value) is float and math.isfinite(value)):
            return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _literal(node.operand, depth + 1)
        _require(type(value) in (int, float), "正负号仅适用于数值")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.List):
        return [_literal(x, depth + 1) for x in node.elts]
    if isinstance(node, ast.Dict):
        return _mapping((_literal(k, depth + 1), _literal(v, depth + 1))
                        for k, v in zip(node.keys, node.values))
    raise ValueError("只接受有限数值、字符串、布尔值、列表和字符串键字典字面量")


def parse_program(source):
    """Translate a closed Python syntax subset to the existing bounded instruction set."""
    body = _parse(source, "skill.py")
    _require(len(body) == 1 and isinstance(body[0], ast.FunctionDef), "skill.py 只允许 def run(ctx)")
    func = body[0]
    args = func.args
    _require(func.name == "run" and len(args.args) == 1 and args.args[0].arg == "ctx"
             and not (func.decorator_list or func.returns or getattr(func, "type_params", None)
                      or args.args[0].annotation or args.posonlyargs or args.vararg or args.kwarg
                      or args.kwonlyargs or args.defaults), "只允许无装饰器、无注解的 def run(ctx)")
    _require(1 <= len(func.body) <= 48, "run 需要 1 至 48 条动作")
    commands = []
    for line in func.body:
        _require(isinstance(line, ast.Expr) and isinstance(line.value, ast.Call),
                 f"skill.py 第 {line.lineno} 行仅允许 ctx 动作")
        call = line.value
        method = call.func
        _require(isinstance(method, ast.Attribute) and isinstance(method.value, ast.Name)
                 and method.value.id == "ctx" and method.attr in METHODS and not call.args,
                 f"skill.py 第 {line.lineno} 行应使用 ctx 支持的动作和具名参数")
        values = _mapping((kw.arg, _literal(kw.value)) for kw in call.keywords)
        _require("op" not in values, "禁止覆盖动作名称")
        commands.append({"op": method.attr, **values})
    return commands


def _example(source, skill):
    body = _parse(source, "examples.py")
    _require(len(body) == 1 and isinstance(body[0], ast.Assign) and len(body[0].targets) == 1
             and isinstance(body[0].targets[0], ast.Name) and body[0].targets[0].id == "result",
             "examples.py 须为一条 result = robot.skills.run(...) 语句")
    call = body[0].value
    _require(isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
             and call.func.attr == "run" and isinstance(call.func.value, ast.Attribute)
             and call.func.value.attr == "skills" and isinstance(call.func.value.value, ast.Name)
             and call.func.value.value.id == "robot" and len(call.args) == 1
             and _literal(call.args[0]) == skill["id"], "示例必须调用当前 ID 的 robot.skills.run")
    if len(call.keywords) == 1 and call.keywords[0].arg is None:
        kwargs = _literal(call.keywords[0].value)
    else:
        kwargs = _mapping((kw.arg, _literal(kw.value)) for kw in call.keywords)
    params = skill["parameters"]
    _require(isinstance(kwargs, dict) and kwargs.keys() == params.keys(), "示例参数与 parameters 不匹配")
    for key, spec in params.items():
        _require(_value_ok(kwargs[key], spec), f"示例参数 {key} 超出约束")
    return kwargs


def load_bundle(path):
    """Load a fresh candidate. Imported test claims cannot grant publication rights."""
    files = _files(path, FILES)
    skill = _manifest(files)
    skill["program"] = parse_program(files["skill.py"])
    validate(skill)
    cameras = {step["camera"] for step in skill["program"] if step["op"] == "sense"}
    _require(cameras <= set(skill["perception"]), "perception 未声明技能使用的相机")
    skill["operations"] = list(dict.fromkeys(step["op"] for step in skill["program"]))
    skill["example_kwargs"] = _example(files["examples.py"], skill)
    provenance = _json(files, "sources.json")
    sources = provenance.get("sources")
    _require(isinstance(sources, list) and all(isinstance(eid, str) and
             re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", eid) for eid in sources), "sources 应为实验 ID 列表")
    examples = provenance.get("examples", [])
    _require(isinstance(examples, list), "sources.json 的 examples 应为片段列表")
    for ex in examples:
        _require(isinstance(ex, dict) and ex.get("episode") in sources and type(ex.get("start")) is int
                 and type(ex.get("end")) is int and 0 <= ex["start"] < ex["end"]
                 and isinstance(ex.get("kwargs"), dict) and isinstance(ex.get("meta"), dict),
                 "来源片段须包含有效的 episode、start、end、kwargs 和 meta")
    evidence = _json(files, "validation.json")
    _require(type(evidence.get("passed")) is bool, "validation.json 的 passed 须为布尔值")
    skill.update({field: files[name] for name, field in DOCS.items()})
    skill.update(source_code=files["skill.py"], example=files["examples.py"].strip(),
                 sources=sources, examples=examples, origin="imported", stats={},
                 validation={"passed": False, "reasons": ["待本机仿真验证"]})
    return skill


def render_program(skill):
    """Keep author comments only while they describe the exact stored program."""
    if skill.get("source_code"):
        parsed = parse_program(skill["source_code"])
        if json.dumps(parsed, sort_keys=True) == json.dumps(skill["program"], sort_keys=True):
            return skill["source_code"]
    lines = ["def run(ctx):"]
    for step in skill["program"]:
        args = ", ".join(f"{k}={v!r}" for k, v in step.items() if k != "op")
        lines.append(f"    ctx.{step['op']}({args})")
    return "\n".join(lines) + "\n"


def _dump(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _bullets(items):
    return "\n".join("- " + item for item in items) or "暂无记录。"


def _documents(skill, example):
    sid = skill["id"]
    summary = json.dumps(skill["description"], ensure_ascii=False)
    manual = f"""---
name: {sid}
description: {summary}
---

# {skill['name']}

{skill['description']}

## 适用条件

机型 {skill['robots'][0]}，来源任务 {', '.join(skill['tasks'])}。

{_bullets(skill['preconditions'] + skill['limits'])}

## 使用方法

根据 manifest.json 检查输入范围。先用 robot.skills.check 检查相同参数，通过后运行示例。

```python
{example.strip()}
```

## 失败恢复

{_bullets(skill.get('recovery', []))}
"""
    experience = f"""# 经验记录

## 示范中的动作效果

{_bullets(skill['effects'])}

## 已知失败模式

{_bullets(skill.get('failure_modes', []))}

## 恢复方法

{_bullets(skill.get('recovery', []))}
"""
    changelog = f"# 迭代记录\n\n## v{skill['version']}\n\n"
    changelog += _bullets([f"历史审核记录 `{rid}`" for rid in skill.get("history", [])]) + "\n"
    return {"SKILL.md": skill.get("skill_md", manual), "experience.md": skill.get("experience", experience),
            "CHANGELOG.md": skill.get("changelog", changelog)}


def write_bundle(skill, path):
    """Stage a complete, re-importable directory beside its destination before publishing it."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    validate(skill)
    manifest = {"format_version": 1, **{k: skill[k] for k in FIELDS + OPTIONAL if k in skill}}
    manifest.setdefault("version", 1)
    manifest.setdefault("recovery", [])
    kwargs = skill.get("example_kwargs")
    if kwargs is None:
        kwargs = skill["examples"][0]["kwargs"] if skill.get("examples") else {}
    example = skill.get("example") or f"result = robot.skills.run({skill['id']!r}, **{kwargs!r})"
    # Early records also used examples for argument-only samples without replay metadata.
    segments = [ex for ex in skill.get("examples", []) if set(ex) != {"kwargs"}]
    provenance = {"sources": skill.get("sources", []), "examples": segments}
    contents = _documents({**skill, **manifest}, example)
    contents.update({"skill.py": render_program(skill), "manifest.json": _dump(manifest),
                     "examples.py": example.rstrip() + "\n", "sources.json": _dump(provenance),
                     "validation.json": _dump(skill.get("validation", {"passed": False}))})
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".bundle-", dir=path.parent) as directory:
        staged = Path(directory)
        for name, body in contents.items():
            (staged / name).write_text(body, encoding="utf-8")
        load_bundle(staged)
        staged.rename(path)
    return path
