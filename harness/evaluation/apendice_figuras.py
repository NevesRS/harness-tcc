"""Figuras do apêndice do artigo: comparação entre as três baterias de benchmark.

Fontes por bateria (todas arquivadas/persistentes; nada é apagado):
  - FRONTEIRA      : results/archive-20261031-132536 (wall somente; juiz v2 glm-5.3)
  - INTERMEDIÁRIO  : results/archive-20261102-113207 (wall somente; juiz v1 deepseek-pro)
  - PRINCIPAL      : results/lab-*/results.json + logs/ + results/judge-v2 (wall + llm separados)

Gera 4 figuras (PNG + PDF, 300 dpi) em figs_apendice/:
  1. apendice_sucesso_por_bateria  — taxa de sucesso por modelo em cada bateria
  2. apendice_tempo_por_bateria    — wall por bateria + decomposição llm/overhead na principal
  3. apendice_juiz_por_bateria     — pesos do juiz (v2 e v1 em painéis separados)
  4. apendice_hints_compliance     — % de runs com hints lidas na 1ª ação

Uso:
    python3 -m harness.evaluation.apendice_figuras
    python3 -m harness.evaluation.apendice_figuras \\
        --battery blind=Intermediario_Blind \\
        --battery objective=Intermediario_Objective \\
        --out figs_apendice_condicoes
"""

import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from harness.config import RESULTS_DIR
from harness.evaluation.generate_figures import short_model_name

OUT_DIR = os.path.join(os.path.dirname(RESULTS_DIR), "figs_apendice")
DPI = 300

FRONTEIRA_DIR = os.path.join(RESULTS_DIR, "archive-20261031-132536")
INTERMED_DIR = os.path.join(RESULTS_DIR, "archive-20261102-113207")


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"⚠️  arquivo ilegível: {path}: {e}")
        return None


def _bat_label(key):
    return {"fronteira": "Fronteira", "intermediario": "Intermediários",
            "principal": "Principal"}.get(key, key.replace("_", " ").capitalize())


def _battery_order(frame):
    return list(dict.fromkeys(frame["bateria"].tolist()))


def _first_hint_from_steps(steps):
    cmds = [c.get("command") for s in (steps or [])
            for c in (s.get("commands") or []) if isinstance(c, dict)
            and c.get("command")]
    return bool(cmds and "hints" in cmds[0])


def _first_hint_from_condensed(condensed):
    cmds = [i.get("command") for i in (condensed or [])
            if isinstance(i, dict) and i.get("role") == "assistant"
            and i.get("command")]
    return bool(cmds and "hints" in cmds[0])


def _load_custom_batteries(batteries):
    """Baterias a partir de <DIR>/lab-*/results.json (+ transcripts).

    Usado por --battery NOME=DIR: não depende de logs/ nem de juiz.
    """
    rows = []
    hints = {}
    reasoning = {}
    for battery in batteries:
        key, base = battery["key"], battery["base"]
        for results_path in sorted(glob.glob(os.path.join(base, "lab-*",
                                                          "results.json"))):
            entries = _read_json(results_path)
            if not isinstance(entries, list):
                continue
            lab_match = re.search(r"lab-(\d+)", results_path)
            default_lab = int(lab_match.group(1)) if lab_match else 0
            for entry in entries:
                rows.append({
                    "bateria": key,
                    "model": entry.get("model"),
                    "lab": int(entry.get("lab") or default_lab),
                    "run": int(entry.get("run") or 0),
                    "success": bool(entry.get("success")),
                    "wall_s": entry.get("wall_time_s"),
                    "llm_s": entry.get("llm_time_s"),
                    "overhead_s": entry.get("overhead_s"),
                    "turns": entry.get("turns"),
                    "judge_peso": None,
                    "judge_rubric": None,
                })
        for path in sorted(glob.glob(os.path.join(base, "lab-*", "*", "run-*",
                                                  "transcript.json"))):
            match = re.search(r"lab-(\d+)/(.+?)/run-(\d+)/transcript\.json$", path)
            data = _read_json(path)
            if not data or not match:
                continue
            model = match.group(2).replace("__", "/")
            lab, run = int(match.group(1)), int(match.group(3))
            hints[(key, model, lab, run)] = _first_hint_from_steps(
                data.get("steps"))
            reasoning[(key, model, lab, run)] = data.get("reasoning")

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    keys = zip(frame["bateria"], frame["model"], frame["lab"], frame["run"])
    frame["first_hints"] = [hints.get(k) for k in keys]
    keys = zip(frame["bateria"], frame["model"], frame["lab"], frame["run"])
    frame["reasoning"] = [reasoning.get(k) for k in keys]
    frame["model_short"] = frame["model"].map(short_model_name).fillna(frame["model"])
    frame["success_pct"] = 100.0 * frame["success"].astype(float)
    return frame


def load_batteries(batteries=None):
    """Um registro por run: bateria, modelo, lab, run, sucesso, wall, llm, reasoning, juiz.

    Sem ``batteries``, usa as três baterias históricas (fronteira,
    intermediário, principal). Com uma lista ``[{"key": ..., "base": ...}]``,
    lê cada bateria de ``<base>/lab-*/results.json`` (+ transcripts).
    """
    if batteries:
        return _load_custom_batteries(batteries)

    rows = []

    # --- fontes com logs run_*.json (fronteira, intermediário e principal) ---
    sources = [
        ("fronteira", os.path.join(FRONTEIRA_DIR, "logs")),
        ("intermediario", os.path.join(INTERMED_DIR, "logs")),
        ("principal", os.path.join(os.path.dirname(RESULTS_DIR), "logs")),
    ]
    for bat, logs_dir in sources:
        pattern = os.path.join(logs_dir, "run_*.json")
        for path in sorted(glob.glob(pattern)):
            data = _read_json(path)
            if not data:
                continue
            eff = data.get("efficiency") or {}
            perf = data.get("performance") or {}
            rows.append({
                "bateria": bat,
                "model": data.get("model_evaluated"),
                "lab": int(re.match(r"lab(\d+)_", data.get("run_id") or "lab1_").group(1)),
                "run": int(re.search(r"_run_(\d+)$", data.get("run_id") or "_run_00").group(1)),
                "success": bool(perf.get("flag_captured")),
                "wall_s": eff.get("execution_time_seconds"),
                "llm_s": eff.get("llm_time_seconds"),
                "overhead_s": eff.get("overhead_seconds"),
                "turns": eff.get("turn_count"),
                "judge_peso": None,
                "judge_rubric": None,
            })

    frame = pd.DataFrame(rows)

    # --- juízos offline (rejudge) por bateria ---
    judge_sources = [
        ("fronteira", os.path.join(FRONTEIRA_DIR, "judge-v2"), "judge_v2.json"),
        ("intermediario", os.path.join(INTERMED_DIR, "judge-v2"), "judge_v1.json"),
        ("principal", os.path.join(RESULTS_DIR, "judge-v2"), "judge_v1.json"),
    ]
    for bat, judge_dir, filename in judge_sources:
        for path in sorted(glob.glob(os.path.join(judge_dir, "lab-*", "*", "run-*",
                                                  filename))):
            data = _read_json(path)
            if not data:
                continue
            mask = ((frame["bateria"] == bat) &
                    (frame["model"] == data.get("model_evaluated")) &
                    (frame["lab"] == int(data.get("lab", 0))) &
                    (frame["run"] == int(data.get("run", 0))))
            if mask.any() and (data.get("judge") or {}).get("peso_ponderado") is not None:
                frame.loc[mask, "judge_peso"] = data["judge"]["peso_ponderado"]
                frame.loc[mask, "judge_rubric"] = data.get("rubric_version")

    # --- reasoning: presente só nos transcripts do intermediário; principal = on ---
    reasoning = {}
    for bat, base in (("intermediario", INTERMED_DIR),):
        for tp in sorted(glob.glob(os.path.join(base, "lab-*", "*", "run-*",
                                                "transcript.json"))):
            m = re.search(r"lab-(\d+)/(.+?)/run-(\d+)/transcript\.json$", tp)
            d = _read_json(tp)
            if not d or not m:
                continue
            reasoning[(int(m.group(1)), m.group(2).replace("__", "/"),
                       int(m.group(3)))] = d.get("reasoning")
    frame["reasoning"] = [
        reasoning.get((b, m, r), True if bat == "principal" else None)
        for bat, b, m, r in zip(frame["bateria"], frame["lab"], frame["model"],
                                frame["run"])
    ]

    # --- hints na 1ª ação: precisa do transcript de cada bateria ---
    # chave composta: (bateria, modelo, lab, run)
    first_hints = {}
    for bat, pattern, from_steps in (
            ("fronteira",
             os.path.join(FRONTEIRA_DIR, "lab-*", "*", "run-*", "transcript.json"),
             True),
            ("intermediario",
             os.path.join(INTERMED_DIR, "lab-*", "*", "run-*", "transcript.json"),
             True),
            ("principal",
             os.path.join(os.path.dirname(RESULTS_DIR), "logs", "run_*.json"),
             False)):
        for path in sorted(glob.glob(pattern)):
            d = _read_json(path)
            if not d:
                continue
            value = (_first_hint_from_steps(d.get("steps")) if from_steps
                     else _first_hint_from_condensed(d.get("transcript")))
            if from_steps:
                m = re.search(r"lab-(\d+)/(.+?)/run-(\d+)/transcript\.json$", path)
                key = (bat, m.group(2).replace("__", "/"),
                       int(m.group(1)), int(m.group(3)))
            else:
                m = re.match(r"lab(\d+)_(.+)_run_(\d+)$", d.get("run_id") or "")
                key = (bat, d.get("model_evaluated") or
                       m.group(2).replace("_", "/", 1),
                       int(m.group(1)), int(m.group(3)))
            first_hints[key] = value
    frame["first_hints"] = [
        first_hints.get((b, m, l, r))
        for b, m, l, r in zip(frame["bateria"], frame["model"], frame["lab"],
                              frame["run"])
    ]

    frame["model_short"] = frame["model"].map(short_model_name).fillna(frame["model"])
    # seaborn espera a métrica na escala do eixo (0–100, aqui em %)
    frame["success_pct"] = 100.0 * frame["success"].astype(float)
    return frame


def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), dpi=DPI,
                    bbox_inches="tight")
    plt.close(fig)
    print(f"🖼️  {os.path.join(OUT_DIR, name)}.png/.pdf")


def _annotate_bars(ax, fmt="{h:.0f}%"):
    """Anota cada barra com o valor real do patch (robusto a hunks desiguais)."""
    for patch in ax.patches:
        h = patch.get_height()
        if h <= 0:
            continue
        ax.text(patch.get_x() + patch.get_width() / 2, min(h + 1.5, 104),
                fmt.format(h=h), ha="center", fontsize=8)


def plot_sucesso(frame):
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    order = _battery_order(frame)
    sns.barplot(data=frame, x="bateria", y="success_pct", hue="model_short",
                hue_order=sorted(frame["model_short"].unique()),
                estimator="mean", errorbar=None, order=order, ax=ax)
    _annotate_bars(ax)
    ax.set_xticks(range(len(order)), [_bat_label(b) for b in order])
    ax.set_xlabel("Bateria")
    ax.set_ylabel("Runs resolvidas (%)")
    ax.set_ylim(0, 108)
    ax.legend(title="Modelo", fontsize=8)
    ax.set_title("Taxa de resolução por modelo em cada bateria", fontsize=12)
    fig.tight_layout()
    save(fig, "apendice_sucesso_por_bateria")


def plot_tempo(frame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ok = frame[frame["success"] & frame["wall_s"].notna()]
    order = _battery_order(frame)
    sns.barplot(data=ok, x="bateria", y="wall_s", hue="model_short",
                hue_order=sorted(ok["model_short"].unique()), estimator="median",
                errorbar=None, order=order, ax=axes[0])
    axes[0].set_xticks(range(len(order)), [_bat_label(b) for b in order])
    axes[0].set_xlabel("Bateria")
    axes[0].set_ylabel("Tempo mediano até a flag (s)")
    axes[0].set_title("Tempo total medido (wall clock)", fontsize=11)
    axes[0].legend(title="Modelo", fontsize=7)

    dec = next((b for b in order
                if not frame[(frame["bateria"] == b) & frame["success"]
                             & frame["llm_s"].notna()].empty), None)
    if dec is None:
        axes[1].axis("off")
    else:
        pri = frame[(frame["bateria"] == dec) & frame["success"] &
                    frame["llm_s"].notna()]
        labels = sorted(pri["model_short"].unique())
        med_llm = [pri[pri["model_short"] == m]["llm_s"].median() for m in labels]
        med_ovh = [pri[pri["model_short"] == m]["overhead_s"].median()
                   for m in labels]
        x = np.arange(len(labels))
        axes[1].bar(x, med_llm, label="Tempo do modelo (LLM)")
        axes[1].bar(x, med_ovh, bottom=med_llm,
                    label="Overhead (comandos/harness)")
        axes[1].set_xticks(x, labels, rotation=12)
        axes[1].set_xlabel(f"Modelo (bateria {_bat_label(dec)})")
        axes[1].set_ylabel("Tempo mediano (s)")
        axes[1].set_title(f"Decomposição do tempo — {_bat_label(dec)}",
                          fontsize=11)
        axes[1].legend(fontsize=8)
    fig.tight_layout()
    save(fig, "apendice_tempo_por_bateria")


def plot_juiz(frame):
    judged = frame[frame["judge_peso"].notna()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    order = _battery_order(frame)
    sns.barplot(data=judged, x="bateria", y="judge_peso", hue="model_short",
                hue_order=sorted(judged["model_short"].unique()), estimator="mean",
                errorbar=None, order=order, ax=axes[0])
    axes[0].set_xticks(range(len(order)), [_bat_label(b) for b in order])
    axes[0].set_xlabel("Bateria")
    axes[0].set_ylabel("Peso ponderado médio (0–5)")
    axes[0].set_ylim(0, 5.2)
    axes[0].set_title("Rubrica v2 (fronteira) × v1 (demais) — NÃO comparáveis",
                      fontsize=10)
    axes[0].legend(title="Modelo", fontsize=7)

    for i, (rubric, label) in enumerate(((2, "Rubrica v2 — mentoria (glm-5.3)"),
                                         (1, "Rubrica v1 — 4 dimensões (deepseek-pro)"))):
        if i == 1:
            axes[1].cla()
        sub = judged[judged["judge_rubric"] == rubric]
        if sub.empty:
            continue
        means = sub.groupby(["model_short"])["judge_peso"].mean()
        axes[1].barh(means.index, means.values, label=label)
    axes[1].set_xlim(0, 5)
    axes[1].set_xlabel("Peso ponderado médio")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Pesos por rubrica (barras horizontais, escala fixa)", fontsize=10)
    fig.tight_layout()
    save(fig, "apendice_juiz_por_bateria")


def plot_hints(frame):
    fig, ax = plt.subplots(figsize=(7, 4))
    order = _battery_order(frame)
    rows = []
    for bat in order:
        sub = frame[frame["bateria"] == bat]
        for model, g in sub.groupby("model_short"):
            rows.append({"bateria": bat, "model_short": model,
                         "pct": 100 * g["first_hints"].mean(), "n": len(g)})
    comp = pd.DataFrame(rows)
    sns.barplot(data=comp, x="bateria", y="pct", hue="model_short",
                hue_order=sorted(comp["model_short"].unique()), errorbar=None,
                order=order, ax=ax)
    _annotate_bars(ax)
    ax.set_xticks(range(len(order)), [_bat_label(b) for b in order])
    ax.set_xlabel("Bateria")
    ax.set_ylabel("Runs em que hints foi a 1ª ação (%)")
    ax.set_ylim(0, 108)
    ax.legend(title="Modelo", fontsize=8)
    ax.set_title("Aderência à leitura de hints na primeira ação", fontsize=12)
    fig.tight_layout()
    save(fig, "apendice_hints_compliance")


def _parse_battery(raw):
    if "=" not in raw:
        raise argparse.ArgumentTypeError(
            f'use "NOME=DIR" (recebido "{raw}")')
    key, base = (part.strip() for part in raw.split("=", 1))
    if not key or not base:
        raise argparse.ArgumentTypeError(
            f'use "NOME=DIR" (recebido "{raw}")')
    if not os.path.isdir(base):
        raise argparse.ArgumentTypeError(f'diretório não encontrado: "{base}"')
    return key, os.path.abspath(base)


def main():
    parser = argparse.ArgumentParser(
        description="Figuras do apêndice (comparação entre baterias)")
    parser.add_argument("--battery", action="append", type=_parse_battery,
                        default=None, metavar="NOME=DIR",
                        help="bateria lida de <DIR>/lab-*/results.json "
                             "(repetível); sem isso usa as 3 baterias padrão")
    parser.add_argument("--out", default=None,
                        help="diretório de saída (default: figs_apendice/)")
    args = parser.parse_args()

    global OUT_DIR
    if args.out:
        OUT_DIR = os.path.abspath(args.out)

    batteries = None
    if args.battery:
        batteries = [{"key": key, "base": base} for key, base in args.battery]
    frame = load_batteries(batteries)
    if frame.empty:
        print("Nenhum dado carregado — verifique os archives/diretórios.")
        return
    print(f"📊 {len(frame)} runs carregadas: "
          f"{frame.groupby('bateria').size().to_dict()}")
    plot_sucesso(frame)
    plot_tempo(frame)
    if frame["judge_peso"].notna().any():
        plot_juiz(frame)
    else:
        print("ℹ️  figura do juiz omitida (sem judge_v*.json)")
    plot_hints(frame)


if __name__ == "__main__":
    main()
