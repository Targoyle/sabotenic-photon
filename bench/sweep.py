#!/usr/bin/env python3
import argparse
import base64
import ctypes
import hashlib
import http.client
import json
import os
import random
import re
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

CTX = 524288
TAGS = {"stock": "ix-512-q4_0-512-base", "photon": "ix-512-q4_0-512-expert3x2"}
SIZES = "1,16,64,128,256,384,508"
SEED = 83
DEPTHS = (0.1, 0.5, 0.9)
NAMES = ("ORCHID", "MAPLE", "CEDAR")
KEYS = ["715392", "268451", "934827"]
DEPOTS = ["East", "West", "South", "North"]
MSG = "Archive audit. Remember the special verification numbers for ORCHID, MAPLE and CEDAR.\n@@@\nReport the six-digit verification numbers for ORCHID, MAPLE and CEDAR in that order. Output only the three numbers separated by spaces."
ESSAY = "Thank you. Now set the records aside and write a detailed essay of at least 3,000 words about the four seasons of Japan. Cover the climate, the festivals and the food of each season. Do not use any tools."
FULL = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}

DROPPED = ("LLAMA_", "GGML_", "PHOTON_", "OMP_", "KMP_")
MARKS = {"photon_l1": "photon_l1:", "hopfield_cuda": "hopfield_cuda:", "photon_l2": "photon_l2:"}
POOL = re.compile(r"hopfield: \d+(?:\.\d+)? MiB, \d+ groups per head")
SHOWN = {"pool": "'hopfield: <size> MiB, <n> groups per head'", **{k: repr(v) for k, v in MARKS.items()}}

LAUNCH = {
    "stock": {},
    "photon": {
        "LLAMA_INKLING_DENSE_NMAX": "1",
        "LLAMA_INKLING_Q4_VEC": "1",
        "GGML_CUDA_PHOTON_L1": "2",
        "GGML_CUDA_BANDED_WAVES": "8",
        "GGML_CUDA_PHOTON_L2": "3",
        "GGML_PHOTON_HOP_VARIANT": "2",
        "GGML_PHOTON_HOP_CTX": str(CTX),
        "LLAMA_PHOTON_MASK": "1",
        "GGML_PHOTON_EXPERTS": "1",
        "GGML_CUDA_PHOTON_ADAPTIVE": "1",
    },
}

EXTRA = {
    "stock": {},
    "photon": {
        "LLAMA_PHOTON_SPAN": "1",
        "GGML_PHOTON_PROJ": "1",
        "GGML_PHOTON_MIX1": "2",
        "GGML_PHOTON_PREP": "1",
        "GGML_PHOTON_CTRL": "2",
        "LLAMA_PHOTON_DIST": "1",
        "LLAMA_PHOTON_SIMD": "1",
        "LLAMA_PHOTON_PARTS": "18",
        "GGML_PHOTON_REFINE": "0",
        "OMP_NUM_THREADS": "1",
        "LLAMA_PHOTON_GPU_DIST": "1",
        "LLAMA_PHOTON_HISTORY": "1",
        "LLAMA_PHOTON_BPE_CACHE": "0",
        "LLAMA_PHOTON_TOOL_GREEDY": "1",
        "LLAMA_PHOTON_GPU_STATS": "1",
    },
}

FILES = ("llama.dll", "ggml-cuda.dll", "libllama.so", "libggml-cuda.so")
PARTS = (
    "llama-common.dll",
    "llama-server-impl.dll",
    "llama-server.exe",
    "mtmd.dll",
    "libllama-common.so",
    "libllama-server-impl.so",
    "llama-server",
    "libmtmd.so",
)

TEMPLATE_SHA256 = "6bd2c70543d01604ac3bb1f892f1815ab9a9c3c02abe861cb48cea0f7bb1b633"
TEMPLATE_OLD = "reasoning_effort is not none else 0.9 -%}"
TEMPLATE_NEW = 'reasoning_effort is not none else ("none" if (enable_thinking is defined and enable_thinking is sameas false) else 0.9) -%}'
TEMPLATE_TAIL = (
    "{%- if add_generation_prompt is defined and add_generation_prompt and enable_thinking is defined"
    " and enable_thinking is sameas false and not tools -%}\n"
    '    {{- "<|message_model|><|content_text|>" -}}\n'
    "{%- endif -%}\n"
)
GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class Client:
    def __init__(self, url, auth=None, query=""):
        self.url = url.rstrip("/") + "/"
        self.headers = {"Content-Type": "application/json"}
        if auth:
            self.headers["Authorization"] = auth
        self.query = "?" + query if query else ""

    def request(self, path, data):
        return Request(self.url + path + self.query, data, self.headers)

    def call(self, path, **data):
        big = isinstance(data.get("prompt"), list) and len(data["prompt"]) >= 1000000
        with urlopen(self.request(path, json.dumps(data).encode() if data else None), timeout=7200 if big else 3600) as r:
            return json.load(r)

    def tokens(self, text):
        return self.call("tokenize", content=text, parse_special=True, add_special=False)["tokens"]

    def complete(self, **data):
        if data.get("n_predict", 0) <= 8:
            res = self.call("completion", **data)
            res["timings"]["token_ms"] = None
            return res
        data["stream"] = True
        text, marks, last = [], [], {}
        with urlopen(self.request("completion", json.dumps(data).encode()), timeout=7200) as r:
            for line in r:
                if not line.startswith(b"data: "):
                    continue
                last = json.loads(line[6:])
                if last.get("content"):
                    marks.append(time.perf_counter())
                text.append(last.get("content", ""))
        last["content"] = "".join(text)
        last["timings"]["token_ms"] = spread(sorted((b - a) * 1000 for a, b in zip(marks, marks[1:])))
        return last


def spread(gaps):
    if not gaps:
        return None
    return {
        "median": round(median(gaps), 3),
        "p10": round(gaps[len(gaps) // 10], 3),
        "p90": round(gaps[len(gaps) * 9 // 10], 3),
        "min": round(gaps[0], 3),
    }


def in_order(text):
    spots = [text[:80].find(k) for k in KEYS]
    return min(spots) >= 0 and spots == sorted(spots)


def probe(api, n, reuse, predict):
    a, b = api.call("apply-template", messages=[{"role": "user", "content": MSG}])["prompt"].split("@@@")
    head, tail = api.tokens(a), api.tokens(b)
    rnd = random.Random(SEED)
    block = api.tokens(
        "".join(
            f"Record {j}: shipment {rnd.randrange(1000, 9999)} was received at depot {rnd.choice(DEPOTS)}.\n"
            for j in range(max(4096, n // 12))
        )
    )
    ids = (block * (n // len(block) + 1))[: n - len(tail) - len(head)]
    for name, key, depth in zip(NAMES, KEYS, DEPTHS):
        p = int(len(ids) * depth)
        line = api.tokens(f"\nSpecial verification number for {name} is {key}.\n")
        ids[p : p + len(line)] = line
    prompt = head + ids + tail
    res = api.complete(prompt=prompt, n_predict=predict, ignore_eos=True, temperature=0, seed=SEED, cache_prompt=reuse, stream=False)
    t = res["timings"]
    text = res["content"]
    if t["prompt_n"] + t.get("cache_n", 0) != n or t["predicted_n"] != predict or (not reuse and t.get("cache_n", 0)):
        raise RuntimeError(t)
    return prompt, {
        "n": n,
        "pp": round(t["prompt_per_second"], 2),
        "tg": round(t["predicted_per_second"], 2),
        "expected": " ".join(KEYS),
        "hits": sum(k in text[:80] for k in KEYS),
        "ordered": in_order(text),
        "text": text,
        "timings": t,
    }


def later(api, prompt, answer):
    one = api.call("apply-template", messages=[{"role": "user", "content": MSG}])["prompt"]
    turns = [{"role": "user", "content": MSG}, {"role": "assistant", "content": answer}, {"role": "user", "content": ESSAY}]
    two = api.call("apply-template", messages=turns)["prompt"]
    a1, b1 = one.split("@@@")
    a2, b2 = two.split("@@@")
    head, tail = api.tokens(a1), api.tokens(b1)
    return api.tokens(a2) + prompt[len(head) : len(prompt) - len(tail)] + api.tokens(b2)


def measure(api, n, a, env, launch, label):
    prompt, first = probe(api, n, False, a.cold)
    print("cold", n, first["tg"], first["hits"], first["timings"]["token_ms"], flush=True)
    first.update(warm=[], essay=[], env=env, launch=launch, bin=label)
    for _ in range(a.trials):
        r = probe(api, n, True, a.predict)[1]
        first["warm"].append(r)
        print("warm", r["tg"], r["hits"], r["timings"]["token_ms"], r["timings"].get("cache_n", 0), flush=True)
    for s in (83, 84)[: a.essays]:
        try:
            r = api.complete(prompt=later(api, prompt, first["expected"]), n_predict=a.essay, cache_prompt=True, seed=s, stream=False, **FULL)
            t = r["timings"]
            row = {
                "seed": s,
                "tg": round(t["predicted_per_second"], 2),
                "n": t["predicted_n"],
                "prompt_n": t["prompt_n"],
                "cache_n": t.get("cache_n", 0),
                "prompt_ms": round(t["prompt_ms"], 1),
                "token_ms": t.get("token_ms"),
                "head": r["content"][:80],
            }
        except Exception as e:
            row = {"seed": s, "error": repr(e)}
        first["essay"].append(row)
        print("essay", row, flush=True)
    return first


class Memory(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint)] + [(k, ctypes.c_uint64) for k in ("total", "reserved", "free", "used")]


class MemoryV1(ctypes.Structure):
    _fields_ = [(k, ctypes.c_uint64) for k in ("total", "free", "used")]


class Gpu:
    def __init__(self, index):
        self.lib = None
        self.handle = ctypes.c_void_p()
        try:
            if os.name == "nt":
                lib = ctypes.WinDLL(str(Path(os.environ.get("SystemRoot", "")) / "System32" / "nvml.dll"))
            else:
                lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0:
                if lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(self.handle)) == 0:
                    self.lib = lib
                else:
                    lib.nvmlShutdown()
        except (OSError, AttributeError):
            self.lib = None

    def used(self):
        try:
            buf = Memory(version=ctypes.sizeof(Memory) | (2 << 24))
            code = self.lib.nvmlDeviceGetMemoryInfo_v2(self.handle, ctypes.byref(buf))
        except AttributeError:
            buf = MemoryV1()
            code = self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(buf))
        if code:
            raise RuntimeError(f"NVML memory query failed ({code})")
        return round(buf.used / 2**20, 1)

    def limit(self):
        mw = ctypes.c_uint()
        if self.lib.nvmlDeviceGetPowerManagementLimit(self.handle, ctypes.byref(mw)):
            return None
        watts = mw.value / 1000
        return int(watts) if watts == int(watts) else watts

    def close(self):
        self.lib.nvmlShutdown()


def gguf_template(path):
    with open(path, "rb") as f:
        def num(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))[0]

        def skip(kind):
            if kind == 8:
                f.seek(num("Q"), 1)
            elif kind == 9:
                inner, count = num("I"), num("Q")
                if inner in GGUF_FIXED:
                    f.seek(GGUF_FIXED[inner] * count, 1)
                else:
                    for _ in range(count):
                        skip(inner)
            else:
                f.seek(GGUF_FIXED[kind], 1)

        if f.read(4) != b"GGUF" or num("I") < 2:
            raise SystemExit(f"{path} is not a GGUF (v2 or later) file")
        num("Q")
        for _ in range(num("Q")):
            key = f.read(num("Q")).decode("utf-8")
            kind = num("I")
            if key == "tokenizer.chat_template" and kind == 8:
                return f.read(num("Q")).decode("utf-8")
            skip(kind)
    raise SystemExit(f"{path} has no tokenizer.chat_template; pass --chat-template")


def derive_template(model):
    text = gguf_template(model)
    if TEMPLATE_OLD not in text or TEMPLATE_TAIL in text:
        raise SystemExit("the GGUF chat template is not the expected Inkling-2-Mini template; pass --chat-template")
    text = text.replace(TEMPLATE_OLD, TEMPLATE_NEW, 1) + TEMPLATE_TAIL
    data = text.encode("utf-8")
    found = hashlib.sha256(data).hexdigest()
    if found != TEMPLATE_SHA256:
        print(f"warning: chat template sha256 {found} differs from the measured one {TEMPLATE_SHA256}", flush=True)
    return data


def write_template(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashes(folder, names):
    return {x: digest(folder / x) for x in names if folder is not None and (folder / x).is_file()}


def model_identity(path):
    path = Path(path)
    size = path.stat().st_size
    print(f"hashing {path.name} ({size / 2**30:.2f} GiB) for the identity check", flush=True)
    return {"name": path.name, "bytes": size, "sha256": digest(path)}


def split_url(url):
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise SystemExit("--url must be an http:// or https:// URL with a host")
    try:
        port = p.port
    except ValueError:
        raise SystemExit("--url has an invalid port") from None
    host = f"[{p.hostname}]" if ":" in p.hostname else p.hostname
    base = urlunsplit((p.scheme, host + (f":{port}" if port is not None else ""), p.path.rstrip("/") + "/", "", ""))
    auth = None
    if p.username is not None:
        pair = f"{unquote(p.username)}:{unquote(p.password or '')}"
        auth = "Basic " + base64.b64encode(pair.encode("utf-8")).decode("ascii")
    return base, auth, p.query


def describe(api):
    try:
        props = api.call("props")
    except (OSError, ValueError, http.client.HTTPException):
        return None
    if not isinstance(props, dict) or not props.get("build_info") or not props.get("model_path"):
        return None
    template = props.get("chat_template")
    general = props.get("default_generation_settings")
    return {
        "build_info": str(props["build_info"]),
        "model": str(props["model_path"]).replace("\\", "/").rsplit("/", 1)[-1],
        "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if isinstance(template, str) else None,
        "total_slots": props.get("total_slots"),
        "n_ctx": general.get("n_ctx") if isinstance(general, dict) else None,
    }


def executable(server):
    path = Path(server)
    if path.is_file():
        return path
    for name in ("llama-server.exe", "llama-server"):
        if (path / name).is_file():
            return path / name
    return path / ("llama-server.exe" if os.name == "nt" else "llama-server")


def command(exe, model, template, port, engine):
    cmd = [str(exe), "-m", str(model), "--load-mode", "none", "--chat-template-file", str(template)]
    if engine == "photon":
        cmd += ["-ot", ".*=CUDA0"]
    return cmd + [
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "99",
        "--fit", "off",
        "--no-mmproj",
        "-np", "1",
        "-c", str(CTX),
        "-ub", "512",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "--jinja",
        "--reasoning", "off",
        "--no-context-shift",
        "-fa", "on",
        "-lv", "4",
        "--cors-origins", "localhost",
    ]


def dropped(name):
    return name.upper().startswith(DROPPED)


def inherited():
    return sorted(k for k in os.environ if dropped(k))


def environment(engine):
    env = {k: v for k, v in os.environ.items() if not dropped(k)}
    env.update(LAUNCH[engine])
    env.update(EXTRA[engine])
    return env


def scan(path, start):
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read().decode("utf-8", "replace")
    return {"pool": bool(POOL.search(text)), **{k: v in text for k, v in MARKS.items()}}


def confirm(engine, n, seen, path):
    if engine == "photon":
        need = ["pool"] + (["photon_l1", "hopfield_cuda"] if n >= 8192 else []) + (["photon_l2"] if n >= 262144 else [])
        missing = [SHOWN[k] for k in need if not seen[k]]
        if missing:
            raise SystemExit(
                f"n={n}: {path} has no {' / '.join(missing)} line since the server started, so the Sabotenic-PHOTON"
                " search did not run as required; the row was not written (is this the patched build?)"
            )
    else:
        found = [SHOWN[k] for k in MARKS if seen[k]]
        if found:
            raise SystemExit(
                f"n={n}: {path} has {' / '.join(found)} lines, so this server ran the Sabotenic-PHOTON search;"
                " it is not a stock build; the row was not written"
            )


def siblings(text):
    found = set()
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        found.update(range(int(lo), int(hi or lo) + 1))
    return found


def cores():
    if os.name == "nt":
        class Info(ctypes.Structure):
            _fields_ = [("mask", ctypes.c_size_t), ("kind", ctypes.c_int), ("rest", ctypes.c_ulonglong * 2)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        size = ctypes.c_ulong(0)
        kernel.GetLogicalProcessorInformation(None, ctypes.byref(size))
        buf = (Info * (size.value // ctypes.sizeof(Info)))()
        if not kernel.GetLogicalProcessorInformation(buf, ctypes.byref(size)):
            raise OSError(ctypes.get_last_error())
        return sorted((x.mask & -x.mask).bit_length() - 1 for x in buf if x.kind == 0)
    if not hasattr(os, "sched_getaffinity"):
        raise SystemExit("--cpus core is not supported here; pass --cpus all or a list")
    allowed = os.sched_getaffinity(0)
    picked = set()
    for cpu in sorted(allowed):
        text = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
        picked.add(min(siblings(text) & allowed))
    return sorted(picked)


def choose_cpus(spec, engine):
    spec = spec or ("core" if engine == "photon" else "all")
    if spec == "all":
        return []
    if spec == "core":
        return cores()
    return sorted({int(x) for x in spec.split(",")})


def pin(cpus):
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << c for c in cpus)):
            raise OSError(ctypes.get_last_error())
    elif hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cpus)
    else:
        raise SystemExit("CPU pinning is not supported here; pass --cpus all")


def busy(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def cmdline(cmd):
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def ready(api, proc, wait):
    end = time.monotonic() + wait
    while time.monotonic() < end:
        if proc is not None and proc.poll() is not None:
            raise SystemExit(f"llama-server exited with code {proc.returncode}; see the log")
        try:
            if api.call("health").get("status") == "ok":
                return
        except OSError:
            pass
        time.sleep(0.5)
    raise SystemExit("the server did not become ready")


def identity_for(engine, mode, settings, **known):
    found = dict(
        format=2,
        engine=engine,
        mode=mode,
        endpoint=None,
        server=None,
        files={},
        parts={},
        model=None,
        template=None,
        args=None,
        launch=None,
        env=None,
        env_dropped=None,
        settings=settings,
    )
    found.update(known)
    return found


def claim(path, out, now):
    now = json.loads(json.dumps(now))
    if path.exists():
        try:
            before = json.loads(path.read_text(encoding="utf8"))
        except ValueError:
            before = None
        if before != now:
            if isinstance(before, dict):
                keys = [k for k in dict.fromkeys([*now, *before]) if before.get(k) != now.get(k)]
            else:
                keys = ["(not a JSON object)"]
            raise SystemExit(
                f"{path} was written under other conditions (differs in: {', '.join(keys)});"
                f" {out.name} was left untouched; use another --out"
            )
    elif out.exists():
        raise SystemExit(f"{out} exists without {path.name}; use another --out")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(now, indent=1) + "\n", encoding="utf8", newline="\n")


def summary(out):
    rows = [json.loads(x) for x in out.read_text(encoding="utf8").splitlines() if x.strip()]
    for r in sorted(rows, key=lambda r: r["n"]):
        warm = [w["tg"] for w in r["warm"]]
        long = [e["tg"] for e in r["essay"] if "tg" in e]
        order = [in_order(x["text"]) for x in [r, *r["warm"]]]
        print(
            f"n={r['n']:7d} read={r['pp']:8.2f} cold={r['tg']:6.2f} hits={r['hits']} order={sum(order)}/{len(order)}"
            f" warm={median(warm) if warm else None} essay={round(median(long), 2) if long else None}"
        )


def count(low):
    def number(text):
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"invalid integer: {text!r}") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be {low} or more, got {value}")
        return value

    return number


def main():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10 or later is required")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    ap = argparse.ArgumentParser(description="Generation speed after a long prompt: llama.cpp (upstream or Unsloth fork) vs Sabotenic-PHOTON.")
    ap.add_argument("--engine", choices=("photon", "stock"), required=True, help="photon: Sabotenic-PHOTON build, stock: llama.cpp without the patch (the Unsloth fork tree or an upstream build)")
    ap.add_argument("--server", help="folder that holds llama-server (or the executable itself); with --url it only names and hashes the build")
    ap.add_argument("--model", help="Inkling-2-Mini-UD-IQ4_XS.gguf")
    ap.add_argument("--chat-template", help="chat template file; default: the GGUF template with the two changes used in the measurement")
    ap.add_argument("--out", required=True, help="results .jsonl (an .identity.json and a .log are written next to it)")
    ap.add_argument("--sizes", default=SIZES, help="input lengths in units of 1,024 tokens")
    ap.add_argument("--url", help="measure an already running server instead of starting one; GET /props identifies it (GPU readings still come from this machine)")
    ap.add_argument("--port", type=int, help="default: the first free of 8080 and 8081")
    ap.add_argument("--cpus", help="core (one logical CPU per physical core), all, or a list such as 0,2,4; default: core for photon, all for stock")
    ap.add_argument("--cold", type=count(1), default=64, help="tokens generated right after reading the prompt")
    ap.add_argument("--predict", type=count(1), default=256, help="tokens generated in each prompt-cache reuse trial")
    ap.add_argument("--trials", type=count(0), default=3, help="prompt-cache reuse trials per size")
    ap.add_argument("--essay", type=count(1), default=600, help="tokens generated in each long-answer request")
    ap.add_argument("--essays", type=int, default=2, choices=(0, 1, 2), help="long-answer requests per size")
    ap.add_argument("--gpu-index", type=int, default=0, help="NVML index of the GPU for the memory and power readings")
    ap.add_argument("--no-gpu-stats", action="store_true", help="skip the NVML readings (request_peak, peak and power_limit become null)")
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for the server to load")
    ap.add_argument("--dry-run", action="store_true", help="print the command line and environment and exit")
    a = ap.parse_args()

    engine, tag = a.engine, TAGS[a.engine]
    units = [int(x) for x in a.sizes.split(",") if x.strip()]
    if not units or any(not 0 < s < CTX // 1024 for s in units):
        raise SystemExit(f"--sizes must be between 1 and {CTX // 1024 - 1}")
    sizes = [s * 1024 for s in units]
    out = Path(a.out)
    identity = out.with_suffix(".identity.json")
    logpath = out.with_suffix(".log")
    extra = EXTRA[engine]
    launching = not a.url
    if launching and not (a.server and a.model):
        raise SystemExit("--server and --model are required unless --url is given")
    exe = executable(a.server) if a.server else None
    cpus = choose_cpus(a.cpus, engine) if launching else []

    if launching:
        ports = [a.port] if a.port else [8080, 8081]
        port = next((p for p in ports if not busy(p)), None)
        if port is None:
            raise SystemExit(f"port {' and '.join(map(str, ports))} already in use")
        template = Path(a.chat_template) if a.chat_template else out.with_suffix(".chat_template.jinja")
        cmd = command(exe, a.model, template, port, engine)
        url, auth, query = f"http://127.0.0.1:{port}/", None, ""
    else:
        url, auth, query = split_url(a.url)
    label = exe.parent.name if exe else url

    if a.dry_run:
        print("engine   ", engine, f"(tag {tag})")
        if launching:
            print("command  ", cmdline(cmd))
            print("env drop ", " ".join(p + "*" for p in DROPPED), "(inherited names, any case)")
            print("dropped  ", " ".join(inherited()) or "(none inherited now)")
            print("env set  ", " ".join(f"{k}={v}" for k, v in {**LAUNCH[engine], **extra}.items()) or "(nothing)")
            print("cpus     ", ",".join(map(str, cpus)) or "all", "(the script pins itself; llama-server inherits it)")
            print("priority ", "below normal" if os.name == "nt" else "unchanged")
            print("template ", template, "" if a.chat_template else "(written at launch from the GGUF template plus the two changes)")
            print("log      ", logpath)
        print("url      ", url)
        print("sizes    ", ",".join(map(str, sizes)))
        print("requests ", f"cold {a.cold}, reuse {a.trials} x {a.predict}, long {a.essays} x {a.essay}")
        print("out      ", out, "+", identity.name)
        return

    if a.model and not Path(a.model).is_file():
        raise SystemExit(f"--model {a.model} is not a file")
    api = Client(url, auth, query)
    server_dir = exe.parent if exe else None
    settings = dict(tag=tag, sizes=units, seed=SEED, cold=a.cold, predict=a.predict, trials=a.trials, essay=a.essay, essays=a.essays, cpus=cpus)
    if launching:
        if not exe.is_file():
            raise SystemExit(f"{exe} not found; --server is the folder that holds llama-server or the executable itself")
        if a.chat_template and not template.is_file():
            raise SystemExit(f"--chat-template {template} is not a file")
        template_data = template.read_bytes() if a.chat_template else derive_template(a.model)
        wanted = identity_for(
            engine,
            "launch",
            settings,
            files=hashes(server_dir, FILES),
            parts=hashes(server_dir, PARTS),
            model=model_identity(a.model),
            template=hashlib.sha256(template_data).hexdigest(),
            args=command("{server}", "{model}", "{template}", "{port}", engine),
            launch=dict(sorted(LAUNCH[engine].items())),
            env=dict(sorted(EXTRA[engine].items())),
            env_dropped=list(DROPPED),
        )
    else:
        ready(api, None, a.wait)
        server = describe(api)
        if server is None and (out.exists() or identity.exists()):
            raise SystemExit("cannot identify the server behind --url (GET /props gave no build_info or model_path); use another --out")
        wanted = identity_for(
            engine,
            "url",
            settings,
            endpoint=url,
            server=server,
            files=hashes(server_dir, FILES),
            parts=hashes(server_dir, PARTS),
            model=model_identity(a.model) if a.model else None,
        )
    claim(identity, out, wanted)
    done = {json.loads(x)["n"] for x in out.read_text(encoding="utf8").splitlines() if x.strip()} if out.exists() else set()
    todo = [n for n in sizes if n not in done]
    if not todo:
        summary(out)
        return

    gpu = None if a.no_gpu_stats else Gpu(a.gpu_index)
    if gpu is not None and gpu.lib is None:
        print("warning: NVML is not available; request_peak, peak and power_limit will be null", flush=True)
        gpu = None
    if gpu is not None:
        print("power limit", gpu.limit(), "W (the published run used 280 W)", flush=True)
    mem, stop, proc, log, start = [], threading.Event(), None, None, 0

    def watch():
        while not stop.wait(0.05):
            try:
                mem.append(gpu.used())
            except Exception:
                return

    sampler = threading.Thread(target=watch, daemon=True)
    try:
        if launching:
            if not a.chat_template:
                write_template(template_data, template)
            if cpus:
                pin(cpus)
            out.parent.mkdir(parents=True, exist_ok=True)
            log = open(logpath, "ab")
            start = os.fstat(log.fileno()).st_size
            flags = 0x00004000 | 0x08000000 if os.name == "nt" else 0
            proc = subprocess.Popen(cmd, env=environment(engine), stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
            print("started llama-server, pid", proc.pid, url, flush=True)
        if gpu is not None:
            sampler.start()
        ready(api, proc, a.wait)
        print("ready", flush=True)
        api.complete(prompt="Count to ten", n_predict=8, temperature=0, cache_prompt=False)
        for n in todo:
            offset = len(mem)
            r = measure(api, n, a, extra if launching else None, LAUNCH[engine] if launching else None, label)
            r.update(seed=SEED, depths=list(DEPTHS))
            now = gpu.used() if gpu is not None else None
            r["request_peak"] = max(mem[offset:] + [now]) if gpu is not None else None
            r.update(peak=max(mem + [now]) if gpu is not None else None, tag=tag, power_limit=gpu.limit() if gpu is not None else None)
            r["checked"] = scan(logpath, start) if launching else None
            if launching:
                confirm(engine, n, r["checked"], logpath)
            print(n, r["pp"], r["tg"], r["peak"], r["hits"], repr(r["text"][:50]), flush=True)
            with out.open("a", encoding="utf8", newline="\n") as f:
                print(json.dumps(r), file=f)
    finally:
        stop.set()
        if sampler.is_alive():
            sampler.join()
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            print("stopped llama-server, pid", proc.pid, flush=True)
        if log is not None:
            log.close()
        if gpu is not None:
            gpu.close()
    summary(out)


if __name__ == "__main__":
    main()
