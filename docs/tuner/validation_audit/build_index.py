"""Build a local source-level index of explicit guards in the checked-out code."""
from pathlib import Path
import ast
import json
import re
import subprocess

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]

import collections
import base64
import gzip

def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).decode("utf-8")

revision = git("rev-parse", "HEAD").strip()
paths = sorted(p for p in git("ls-files", "-z", "--", "src", "bridge", "hooks", "skills").split("\0") if p)
rows = []
counts = collections.Counter()
errors = []
def group(p):
    if p.startswith(("hooks/", "bridge/")):
        return "插件与观测"
    if "resolve_e2e_config" in p:
        return "配置解析"
    if "/skills/" in p or p.startswith("skills/"):
        return "技能脚本"
    if p.startswith("src/domain_agents/"):
        return p.split("/")[2]
    if "aisbench" in p:
        return "AISBench 调用"
    if "domain" in p:
        return "域交接"
    if "budget" in p or "token" in p:
        return "预算"
    if "/state/" in p or "/resources/" in p:
        return "状态与资源"
    return "编排器"

def emit(n,kind,code,func="",cond="",catch=""):
    rows.append([group(p),kind,p,n,func,cond,code,catch])

def short(node):
    return ast.unparse(node) if node else ""

def inspect_tree(tree):
    parents = {c:a for a in ast.walk(tree) for c in ast.iter_child_nodes(a)}
    for x in ast.walk(tree):
        kind = ""
        code = ""
        if isinstance(x, ast.Raise):
            kind = "抛出异常" if x.exc else "重抛异常"
        elif isinstance(x, ast.Assert):
            kind = "断言"
        elif isinstance(x, ast.ExceptHandler):
            kind,code = "异常处理", "except " + (short(x.type) or "*")
        elif isinstance(x,ast.Call):
            fn = short(x.func)
            base = fn.rsplit(".",1)[-1]
            if base in ("failed","fail","_fail","_err","_error","_blocked","reject","abort","exit","_exit","_record_stop","parser_error","add_error","die","_die","FieldError","_reject","_abort","_fatal","fatal"):
                kind = "拒绝或停止"
            elif base in ("append","extend","add","update") and re.search("error|issue|invalid|violation|reject|missing|problem|warning|block|failure|conflict|mismatch|hard|soft",fn,re.I):
                kind = "累积问题"
            elif base in ("warning","warn","_warn","error","exception","critical"):
                kind = "告警或诊断"
            elif base=="add_argument" and any(k.arg in ("required","type","choices") for k in x.keywords):
                kind = "命令参数"
            elif re.match(r"^_*(?:check|validat|verify|assert|require|ensure|guard|inspect|enforce|reject|strict|match|gate|expect|confirm|must|is_valid|is_allowed|safe|positive|need|allow|validate_usage|contained|refuse|forbid|validate|parse|check)[a-zA-Z0-9_]*$",base):
                kind = "校验调用"
            elif base in ("Decision","DomainDecision","TaskResult","_decision","RunOutcome","_apply_task_failure") or "human_required" in [k.arg for k in x.keywords]:
                kind = "判定或结果"
            elif p.endswith(("domain_contract.py","schemas.py")) and base.startswith("_"):
                kind = "字段约束"
        elif isinstance(x,(ast.Assign,ast.AnnAssign)):
            if re.search("stop_reason|blocked_reason|human_required|validation_errors",short(x).split("=",1)[0]):
                kind="停止或拒绝标记"
        elif isinstance(x,ast.Return) and x.value:
            v = short(x.value)
            if re.match(r"^(False|None|[1-9]\d*|['\"](?:failed|blocked|rejected|crashed))\b",v):
                kind="返回分支"
        elif isinstance(x,ast.Dict):
            for k,v in zip(x.keys,x.values):
                if isinstance(k,ast.Constant) and isinstance(k.value,str) and (k.value=="human_required" or re.match(r"^(IN|PF|BL)-\d+$",k.value)):
                    emit(k.lineno,"门禁键",k.value+" = "+short(v),getattr(parents.get(parents.get(x)),"name",""))
        if not kind:
            continue
        name,tests,catches=[],[],[]
        prev=x
        while prev in parents:
            a=parents[prev]
            if isinstance(a,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                name.insert(0,a.name)
            if not name:
                if isinstance(a,ast.If) and len(tests)<2:
                    tests.insert(0,short(a.test) if prev in a.body else "not ("+short(a.test)+")")
                if isinstance(a,(ast.Try,ast.TryStar)) and prev in a.body:
                    catches.extend(short(h.type) or "*" for h in a.handlers)
            prev=a
        emit(x.lineno,kind,code or short(x),".".join(name)," and ".join(tests),", ".join(catches))

def schema(node,loc="$"):
    if isinstance(node,list):
        for i,v in enumerate(node):
            schema(v,f"{loc}[{i}]")
    if not isinstance(node,dict):
        return
    keys="type required additionalProperties const enum pattern minimum maximum minItems maxItems minLength maxLength uniqueItems minProperties maxProperties exclusiveMinimum exclusiveMaximum format $ref oneOf anyOf allOf if then else not dependentRequired patternProperties multipleOf".split()
    for k,v in node.items():
        if k in keys:
            emit(1,"JSON Schema",k+" = "+(json.dumps(v,ensure_ascii=False) if not isinstance(v,dict) and k not in ("oneOf","anyOf","allOf") else "见子规则"),loc)
        schema(v,loc+"."+k)

for p in paths:
    if not p.endswith((".py",".sh",".ts",".tsx",".schema.json")):
        continue
    file=ROOT/p
    s=file.read_text(encoding="utf-8-sig",errors="replace")
    counts[".schema.json" if p.endswith(".schema.json") else file.suffix]+=1
    if p.endswith(".py"):
        try:
            tree=ast.parse(s,filename=p)
        except SyntaxError as exc:
            errors.append((p,exc.lineno))
            continue
        inspect_tree(tree)
    elif p.endswith(".schema.json"):
        schema(json.loads(s))
    else:
        for n,line in enumerate(s.splitlines(),1):
            if re.search(r"\b(throw|exit|die|assert|fatal|return [1-9]|set -e|catch|process\.exit|validate\w*)\b",line) and not line.strip().startswith(("#","//")):
                emit(n,"脚本或插件",line.strip())
    if p.endswith(("/runtime_install.py","/probe.py")):
        for n,line in enumerate(s.splitlines(),1):
            if re.search(r"\braise \w+",line) and not any(r[2]==p and r[3]==n for r in rows):
                emit(n,"内嵌脚本",line.strip())
rows.sort(key=lambda row:(row[2],row[3],row[1]))
print(revision,counts,errors,len(rows),len({r[2] for r in rows}))
print(collections.Counter(r[1] for r in rows))
if errors:
    raise SystemExit("Some sources could not be parsed")
raw = json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()
payload = base64.b64encode(gzip.compress(raw,mtime=0)).decode()
html = (OUT / "index.template.html").read_text(encoding="utf-8")
for key, value in {"REV":revision[:8],"SHA":revision,"COUNT":sum(counts.values()),
                   "ROWS":len(rows),"DATA":payload}.items():
    html=html.replace("@"+key+"@",str(value))
(OUT / "index.html").write_text(html,encoding="utf-8",newline="\n")
saved = (OUT / "index.html").read_text(encoding="utf-8").split("atob('")[1].split("'")[0]
assert json.loads(gzip.decompress(base64.b64decode(saved))) == rows
assert all(0 < row[3] and (ROOT / row[2]).is_file() for row in rows)
