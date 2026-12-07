#!/usr/bin/env python3
"""Watchdog das baterias: objective → blind.

Supervisiona a bateria em `results/lab-*` (iniciada por este processo ou pelo
usuário) e, a cada CHECK_INTERVAL segundos:

1. Detecta processos `python3 main.py` com cwd neste repositório.
2. Se a bateria da fase atual está completa (N runs em logs/) e não há processo
   vivo: transiciona objective → blind (inicia a blind SEM --resume, para
   arquivar a sessão objective) ou encerra após a blind.
3. Se não há processo e a fase está incompleta: reinicia com --resume.
4. Se há processo mas nenhum log novo há STALL_MINUTES: mata e reinicia com
   --resume (recuperação de travamento).

Uso:
    python3 harness/watchdog.py                 # roda em foreground
    python3 harness/watchdog.py --once          # um tick (debug)
    python3 harness/watchdog.py --status        # mostra estado e sair
    setsid nohup python3 harness/watchdog.py >/dev/null 2>&1 &   # background

Arquivos de controle (fora de results/, que é arquivado):
    .watchdog/state.json    estado da máquina de fases
    .watchdog/watchdog.log  log do watchdog
    .watchdog/battery.log   stdout/stderr das baterias iniciadas por ele
    .watchdog/lock          lock para impedir dois watchdogs
"""

from __future__ import annotations

import argparse
import fcntl
import glob
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CTRL = REPO / ".watchdog"
STATE = CTRL / "state.json"
WD_LOG = CTRL / "watchdog.log"
BATTERY_LOG = CTRL / "battery.log"
LOCK = CTRL / "lock"

DEFAULT_MODELS = [
    "google/gemma-3-4b-it",
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/ministral-3b-2512",
]
DEFAULT_LABS = "1,2,3"


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    line = f"[{iso(now())}] {msg}"
    print(line, flush=True)
    CTRL.mkdir(exist_ok=True)
    with open(WD_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- processos
def _battery_processes() -> list[dict]:
    """main.py rodando com cwd == REPO. Retorna [{pid, prompt, started}]."""
    out = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            raw = open(f"/proc/{pid}/cmdline", "rb").read()
            argv = [a for a in raw.decode("utf-8", "replace").split("\0") if a]
            if not any(a.endswith("main.py") for a in argv):
                continue
            if os.readlink(f"/proc/{pid}/cwd") != str(REPO):
                continue
            prompt = "objective"
            if "--prompt" in argv:
                i = argv.index("--prompt")
                if i + 1 < len(argv):
                    prompt = argv[i + 1]
            out.append({"pid": pid, "prompt": prompt,
                        "started": _proc_start(pid)})
        except (OSError, ValueError):
            continue
    return out


def _proc_start(pid: int) -> float:
    """/proc/<pid>/stat starttime → epoch."""
    try:
        fields = open(f"/proc/{pid}/stat").read().split()
        start_ticks = int(fields[21])
        hz = os.sysconf("SC_CLK_TCK")
        btime = next(int(line.split()[1]) for line in open("/proc/stat")
                     if line.startswith("btime"))
        return btime + start_ticks / hz
    except (OSError, ValueError, StopIteration):
        return time.time()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _terminate(pid: int) -> None:
    log(f"   ⚠️  enviando SIGTERM para pid {pid}")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(15):
        time.sleep(1)
        if not _alive(pid):
            log(f"   ✓ pid {pid} encerrou")
            return
    log(f"   ⚠️  pid {pid} não respondeu ao SIGTERM — SIGKILL")
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


# ---------------------------------------------------------------- progresso
def _newest_mtime() -> float:
    newest = 0.0
    for pattern in ("logs/*.json", "results/lab-*/*__*/run-*/transcript.json"):
        for path in glob.glob(str(REPO / pattern)):
            try:
                newest = max(newest, os.path.getmtime(path))
            except OSError:
                continue
    return newest


def _count_runs(phase: str) -> int:
    """Runs concluídas da fase corrente (logs/ gravam sucesso E falha)."""
    n = 0
    for path in glob.glob(str(REPO / "logs" / "*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                if json.load(f).get("prompt_mode") == phase:
                    n += 1
        except (OSError, json.JSONDecodeError):
            continue
    return n


# ---------------------------------------------------------------- estado
def _load_state() -> dict | None:
    try:
        with open(STATE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _save_state(state: dict) -> None:
    CTRL.mkdir(exist_ok=True)
    with open(STATE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def _init_state(procs: list[dict]) -> dict:
    phase = "objective"
    blind_started = False
    if procs:
        running = procs[0]["prompt"]
        if running in ("objective", "blind"):
            phase = running
            blind_started = running == "blind"
    state = {
        "phase": phase,
        "blind_started": blind_started,
        "restarts": 0,
        "created_at": iso(now()),
        "last_activity": iso(now()),
        "last_spawn": None,
    }
    log(f"   estado inicial: fase={phase} blind_started={blind_started}")
    return state


def _touch(state: dict, activity: float) -> None:
    current = state.get("last_activity")
    cur_ts = 0.0
    if current:
        try:
            cur_ts = datetime.strptime(current, "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc).timestamp()
        except ValueError:
            cur_ts = 0.0
    if activity > cur_ts:
        state["last_activity"] = iso(datetime.fromtimestamp(activity, timezone.utc))


# ---------------------------------------------------------------- execução
def _spawn(args, phase: str, resume: bool) -> None:
    cmd = [sys.executable, "main.py",
           "--models", ",".join(m.strip() for m in args.models.split(",")),
           "--lab", args.labs,
           "--runs", str(args.runs),
           "--prompt", phase,
           "--no-judge"]
    if resume:
        cmd.append("--resume")
    CTRL.mkdir(exist_ok=True)
    out = open(BATTERY_LOG, "a", encoding="utf-8")
    out.write(f"\n=== {iso(now())} spawn: {' '.join(cmd)} ===\n")
    out.flush()
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        out.close()  # o filho herdou o fd; o pai não precisa manter aberto
    log(f"   ▶️  iniciado {phase}{' (--resume)' if resume else ''} pid={proc.pid}")
    _reap.append(proc)


_reap: list[subprocess.Popen] = []


def tick(args) -> str:
    CTRL.mkdir(exist_ok=True)
    procs = _battery_processes()
    procs = [p for p in procs if p["pid"] not in (os.getpid(),)]
    state = _load_state()
    if state is None:
        state = _init_state(procs)

    # processo do usuário rodando blind com estado objective → adota a fase
    if procs and procs[0]["prompt"] in ("objective", "blind") \
            and procs[0]["prompt"] != state["phase"] and state["phase"] == "objective":
        state["phase"] = procs[0]["prompt"]
        state["blind_started"] = state["phase"] == "blind"
        log(f"   ⚠️  processo com prompt={procs[0]['prompt']} detectado — "
            f"adotando fase {state['phase']}")

    phase = state["phase"]
    if phase == "done":
        return "done"

    activity = _newest_mtime()
    _touch(state, activity)
    runs = _count_runs(phase)
    expected = args.runs * len(args.models.split(",")) * len(args.labs.split(","))

    action = "monitor"
    if runs >= expected:
        if procs:
            action = f"fase {phase} completa ({runs}/{expected}) — aguardando processo encerrar"
        elif phase == "objective":
            log(f"   ✅ objective completa ({runs}/{expected}) — iniciando blind")
            state["phase"] = "blind"
            state["blind_started"] = True
            state["last_activity"] = iso(now())
            _save_state(state)
            if args.no_blind:
                log("   ⏹️  --no-blind: encerrando em vez de iniciar a blind")
                return "done"
            _spawn(args, "blind", resume=False)
            return "spawned-blind"
        else:
            log(f"   🏁 blind completa ({runs}/{expected}) — watchdog encerrado")
            state["phase"] = "done"
            _save_state(state)
            return "done"
    elif not procs:
        if phase == "blind":
            resume = bool(state.get("blind_started"))
        else:
            # objective sem runs ainda: começa do zero (arquiva sessão antiga);
            # com runs já feitas: retoma
            resume = runs > 0
        log(f"   ⚠️  nenhum main.py rodando ({phase} {runs}/{expected}) — "
            f"reiniciando{' com --resume' if resume else ' do zero'}")
        state["restarts"] = state.get("restarts", 0) + 1
        state["last_spawn"] = iso(now())
        state["last_activity"] = iso(now())
        _save_state(state)
        _spawn(args, phase, resume=resume)
        action = "spawned"
    else:
        # processo vivo: verifica travamento por falta de progresso
        last = 0.0
        try:
            last = datetime.strptime(state["last_activity"],
                                     "%Y-%m-%dT%H:%M:%SZ").replace(
                tzinfo=timezone.utc).timestamp()
        except (KeyError, ValueError):
            last = time.time()
        started = max([p["started"] for p in procs] + [last])
        stale_min = (time.time() - max(last, started)) / 60
        if stale_min >= args.stall_minutes:
            log(f"   ⏰ sem progresso há {stale_min:.0f} min — "
                f"reiniciando {phase} com --resume")
            for p in procs:
                _terminate(p["pid"])
            state["restarts"] = state.get("restarts", 0) + 1
            state["last_spawn"] = iso(now())
            state["last_activity"] = iso(now())
            _save_state(state)
            _spawn(args, phase, resume=True)
            action = "stalled-restart"
        else:
            action = f"monitor ({phase} {runs}/{expected}, proc={[p['pid'] for p in procs]})"

    if state.get("restarts", 0) > args.max_restarts:
        log(f"   🛑 limite de {args.max_restarts} reinícios atingido — abortando")
        return "aborted"

    _save_state(state)
    log(action)
    return action


def status(args) -> None:
    state = _load_state() or {}
    procs = _battery_processes()
    phase = state.get("phase", "?")
    runs = _count_runs(phase) if phase in ("objective", "blind") else 0
    expected = args.runs * len(args.models.split(",")) * len(args.labs.split(","))
    print(json.dumps({
        "phase": phase,
        "runs": runs,
        "expected": expected,
        "processes": [{"pid": p["pid"], "prompt": p["prompt"]} for p in procs],
        "state": state,
    }, ensure_ascii=False, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description="Watchdog objective → blind")
    ap.add_argument("--interval", type=int, default=300,
                    help="segundos entre checagens (default 300 = 5 min)")
    ap.add_argument("--stall-minutes", type=float, default=45,
                    help="sem progresso por N min → reinicia (default 45)")
    ap.add_argument("--runs", type=int, default=5, help="runs por célula (default 5)")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--labs", default=DEFAULT_LABS)
    ap.add_argument("--max-restarts", type=int, default=20)
    ap.add_argument("--no-blind", action="store_true",
                    help="não inicia a blind após o objective")
    ap.add_argument("--once", action="store_true", help="um tick e sai")
    ap.add_argument("--status", action="store_true", help="mostra estado e sai")
    args = ap.parse_args()

    CTRL.mkdir(exist_ok=True)
    if args.status:
        status(args)
        return 0

    # lock exclusivo: um watchdog só
    lock_fh = open(LOCK, "w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        log("outro watchdog já está rodando (lock) — saindo")
        return 1

    log(f"watchdog iniciado | interval={args.interval}s stall={args.stall_minutes}min "
        f"runs={args.runs} models={args.models} labs={args.labs}")
    try:
        while True:
            if not _reap:
                pass
            _reap[:] = [p for p in _reap if p.poll() is None]
            action = tick(args)
            if action in ("done", "aborted"):
                return 0
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        log("interrompido (Ctrl-C)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
