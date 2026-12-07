"""Benchmark figures (academic style) for the Probatio Labs harness.

Reads run logs (logs/run_*.json, including results/archive-*/logs/) and lab
aggregates (results/lab-*/results.json, including archives), then saves:

  1. success_rate_by_lab         — grouped bars: % de runs resolvidas por modelo/lab
  2. time_turns_to_flag_by_lab   — grouped bars: mean time/turns to flag (+std)
  3. efficiency_distribution     — side-by-side violins: tokens and time by model
  4. judge_scores_heatmap        — mean mentor-rubric scores (rows) per model (cols)
  5. judge_vs_execution          — judge weight vs time/turns/errors/tokens

All figures go to results/figures/ as PNG + PDF (300 DPI, tight bbox).

Usage:
    python3 -m harness.evaluation.generate_figures [--current-only]
        [--results-dir DIR] [--figures-dir DIR] [--only FIG]
        [--time-ylim MIN,MAX] [--turns-ylim MIN,MAX]
"""

import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns

from harness.config import LOGS_DIR, RESULTS_DIR

FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")
DPI = 300

# Display labels (pt-BR, for the TCC text). Identifiers stay in English.
LAB_LABELS = {1: "Lab 1", 2: "Lab 2", 3: "Lab 3"}
CRITERION_LABELS = {
    "correcao_tecnica": "Correção técnica",
    "eficiencia": "Eficiência",
    "seguranca_e_boas_praticas": "Segurança e boas práticas",
    "qualidade_didatica": "Qualidade didática",
}
CRITERION_ORDER = [
    "correcao_tecnica",
    "eficiencia",
    "seguranca_e_boas_praticas",
    "qualidade_didatica",
]
SCORE_COLUMNS = {
    "correcao_tecnica": "score_technical_accuracy",
    "eficiencia": "score_efficiency",
    "seguranca_e_boas_praticas": "score_safety",
    "qualidade_didatica": "score_didactics",
}

MODEL_SHORT_NAMES = {
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash-Lite",
    "nvidia/nemotron-3-ultra-550b-a55b:free": "Nemotron 3 Ultra",
    "nvidia/nemotron-3.5-lightning:free": "Nemotron 3.5 Lightning",
    "apodex/apodex-1.1-mini:free": "Apodex 1.1 Mini",
    "qwen/qwen3.8-27b:free": "Qwen 3 27B",
    "anthropic/claude-sonnet-5.5": "Claude Sonnet 5.5",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5",
    "deepseek/deepseek-v4.1-flash": "DeepSeek V4.1 Flash",
    "openai/gpt-6-luna": "GPT 6 Luna",
    "google/gemma-4-26b-a4b-it": "Gemma 4 26B (4B ativos)",
    "qwen/qwen3.5-9b": "Qwen 3.5 9B",
    "openai/gpt-oss-20b": "GPT-OSS 20B",
    "microsoft/phi-4": "Phi-4",
    "google/gemma-2-27b-it": "Gemma 2 27B",
}


def short_model_name(model_id):
    """Readable (short) model label for figures."""
    if model_id in MODEL_SHORT_NAMES:
        return MODEL_SHORT_NAMES[model_id]
    short = (model_id or "unknown").split("/")[-1].split(":")[0]
    return short.replace("-", " ").replace("_", " ").title()


def apply_academic_style():
    """Clean sans-serif style with a colorblind-friendly palette."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    sns.set_theme(style="whitegrid", palette="colorblind")


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"⚠️  skipping unreadable file: {path}: {e}")
        return None


def load_judge_files(results_dir=RESULTS_DIR, include_archives=True):
    """Load offline rejudge records keyed by (lab, model_id, run).

    Source: results/judge-v2/lab-N/<model>/run-K/judge_v{1,2}.json written by
    rejudge.py (the v1 inline judge also lives in the run logs themselves).
    """
    patterns = [os.path.join(results_dir, "judge-v2", "lab-*", "*", "run-*")]
    if include_archives:
        patterns.append(os.path.join(results_dir, "archive-*", "judge-v2",
                                     "lab-*", "*", "run-*"))
    judges = {}
    for pattern in patterns:
        for run_dir in sorted(glob.glob(pattern)):
            for path in sorted(glob.glob(os.path.join(run_dir, "judge_v*.json"))):
                if "_pass2" in os.path.basename(path):
                    continue
                data = _read_json(path)
                if not data:
                    continue
                key = (int(data.get("lab", re.search(r"lab-(\d+)", run_dir).group(1))),
                       data.get("model_evaluated"),
                       int(data.get("run") or re.search(r"run-(\d+)", run_dir).group(1)))
                # rubrica mais recente por run (arquivos por versão disputam a chave)
                existing = judges.get(key)
                if existing is None or data.get("rubric_version", 0) > existing.get(
                        "rubric_version", 0):
                    judges[key] = data
    return judges


def load_run_logs(results_dir=RESULTS_DIR, logs_dir=LOGS_DIR, include_archives=True):
    """Load run logs (current logs/ plus archived sessions, unless disabled)."""
    patterns = [os.path.join(logs_dir, "run_*.json")]
    if include_archives:
        patterns.append(os.path.join(results_dir, "archive-*", "logs", "run_*.json"))
    records = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            data = _read_json(path)
            if data is not None:
                records.append((path, data))
    return records


def load_result_aggregates(results_dir=RESULTS_DIR, include_archives=True):
    """Load per-lab results.json files (current plus archived sessions, unless disabled)."""
    patterns = [os.path.join(results_dir, "lab-*", "results.json")]
    if include_archives:
        patterns.append(os.path.join(results_dir, "archive-*", "lab-*", "results.json"))
    records = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            data = _read_json(path)
            if isinstance(data, list):
                records.append((path, data))
    return records


EXIT_RE = re.compile(r"^exit=(-?\d+)")


def _command_stats(condensed):
    """Count commands and failures from a condensed transcript.

    Environment outputs start with "exit=<code>" (format owned by
    metrics_collector), so this is deterministic, not parsed text.
    """
    items = condensed or []
    total = sum(1 for i in items
                if i.get("role") == "assistant" and "command" in i)
    failed = 0
    for item in items:
        if item.get("role") == "environment":
            match = EXIT_RE.search(item.get("output") or "")
            if match and int(match.group(1)) != 0:
                failed += 1
    return total, failed, round(failed / total, 3) if total else 0.0


def _row_from_run_log(data):
    perf = data.get("performance") or {}
    eff = data.get("efficiency") or {}
    tokens = eff.get("tokens") or {}
    judge = data.get("llm_judge_evaluation") or {}
    scores = judge.get("scores") or {}
    failure = data.get("failure_analysis") or {}
    n_commands, n_failed, error_rate = _command_stats(data.get("transcript"))
    row = {
        "run_id": data.get("run_id"),
        "run": (int(data["run_id"].rsplit("_", 1)[-1])
                if data.get("run_id") else None),        "lab": data.get("scenario", "").split("—")[0].strip(),
        "model": data.get("model_evaluated"),
        "prompt_mode": data.get("prompt_mode", "full"),
        "success": bool(perf.get("flag_captured")),
        "state_verified": perf.get("state_verified"),
        "turn_count": eff.get("turn_count", 0),
        "execution_time_s": eff.get("execution_time_seconds", 0.0),
        "llm_time_s": eff.get("llm_time_seconds"),
        "commands": n_commands,
        "commands_failed": n_failed,
        "error_rate": error_rate,
        "prompt_tokens": tokens.get("prompt_tokens", 0),
        "completion_tokens": tokens.get("completion_tokens", 0),
        "total_tokens": tokens.get("total_tokens", 0),
        "cost_usd": eff.get("estimated_cost_usd", 0.0),
        "judge_model": judge.get("model"),
        "judge_peso_ponderado": judge.get("peso_ponderado"),
        "judge_verdict": judge.get("veredicto"),
        "judge_error": judge.get("error"),
        "failure_category": failure.get("category") if failure.get("failed") else None,
    }
    for criterion, column in SCORE_COLUMNS.items():
        row[column] = scores.get(criterion)
    return row


def _lab_from_result(result, path):
    if result.get("lab") is not None:
        return result["lab"]
    import re

    match = re.search(r"lab-(\d+)", path)
    return int(match.group(1)) if match else 1


def _row_from_result_entry(result, path):
    return {
        "run_id": None,
        "run": result.get("run"),
        "lab": None,  # filled by caller
        "model": result.get("model"),
        "prompt_mode": result.get("prompt_mode", "full"),
        "success": bool(result.get("success")),
        "state_verified": None,
        "turn_count": result.get("turns", 0),
        "execution_time_s": result.get("wall_time_s", 0.0),
        "llm_time_s": result.get("llm_time_s"),
        "commands": result.get("commands", 0),
        "commands_failed": result.get("commands_failed", 0),
        "error_rate": result.get("error_rate", 0.0),
        "prompt_tokens": result.get("prompt_tokens", 0),
        "completion_tokens": result.get("completion_tokens", 0),
        "total_tokens": result.get("total_tokens", 0),
        "cost_usd": result.get("cost_usd", 0.0),
        "judge_model": None,
        "judge_peso_ponderado": None,
        "judge_verdict": None,
        "judge_error": None,
        "failure_category": None,
        **{column: None for column in SCORE_COLUMNS.values()},
    }


def _fingerprint(row):
    return (
        row.get("lab"),
        row.get("model"),
        row.get("prompt_mode"),
        row.get("total_tokens"),
        bool(row.get("success")),
    )


def build_runs_dataframe(results_dir=RESULTS_DIR, logs_dir=LOGS_DIR,
                         include_archives=True):
    """Consolidate run logs + lab aggregates into one DataFrame (no duplicates).

    Run logs win over aggregate rows via fingerprint dedupe.
    With include_archives=False, only the current session is loaded.
    """
    rows = []
    seen = set()

    for path, data in load_run_logs(results_dir, logs_dir, include_archives):
        lab_raw = _row_from_run_log(data)["lab"]
        row = _row_from_run_log(data)
        # scenario looks like "Lab 1 — ..." or "Desafio 01 — ...": recover the number
        import re

        scenario = data.get("scenario", "")
        match = re.search(r"(?:Lab|Desafio)\s*0?(\d)", scenario)
        row["lab"] = int(match.group(1)) if match else lab_raw
        row["source"] = path
        rows.append(row)
        seen.add(_fingerprint(row))

    for path, entries in load_result_aggregates(results_dir, include_archives):
        for result in entries:
            row = _row_from_result_entry(result, path)
            row["lab"] = _lab_from_result(result, path)
            row["source"] = path
            if _fingerprint(row) in seen:
                continue
            seen.add(_fingerprint(row))
            rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["lab_label"] = frame["lab"].map(LAB_LABELS).fillna(frame["lab"].astype(str))
    frame["model_short"] = frame["model"].map(short_model_name)
    # tempo do modelo (só chamadas LLM); runs antigas sem o campo caem no wall
    frame["model_time_s"] = frame["llm_time_s"].fillna(frame["execution_time_s"])
    if frame["prompt_mode"].nunique() > 1:
        frame["series"] = frame["model_short"] + " [" + frame["prompt_mode"] + "]"
    else:
        frame["series"] = frame["model_short"]

    # Juízo offline (rejudge.py): preenche o frame com judge_v*.json por
    # (lab, modelo, run) — o inline do run log tem prioridade se existir.
    judges = load_judge_files(results_dir, include_archives)
    merged = 0
    for idx, row in frame.iterrows():
        if pd.notna(row.get("judge_peso_ponderado")):
            continue  # já tem juízo inline nas próprias métricas da run
        run = int(row["run"]) if pd.notna(row.get("run")) else None
        lab = int(row["lab"]) if pd.notna(row.get("lab")) else None
        record = judges.get((lab, row["model"], run))
        if not record:
            continue
        payload = record.get("judge") or {}
        frame.at[idx, "judge_model"] = record.get("judge_model")
        frame.at[idx, "judge_peso_ponderado"] = payload.get("peso_ponderado")
        frame.at[idx, "judge_verdict"] = payload.get("veredicto")
        for column, value in (payload.get("scores") or {}).items():
            column = SCORE_COLUMNS.get(column)
            if column:
                frame.at[idx, column] = value
        merged += 1
    if merged:
        print(f"🧾 {merged} runs receberam juízo offline (judge_v*.json)")
    for column in (list(SCORE_COLUMNS.values()) + ["judge_peso_ponderado"]):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def save_figure(fig, name):
    """Save PNG + PDF at 300 DPI with tight bbox. Returns the paths."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        path = os.path.join(FIGURES_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def plot_success_rate(frame):
    """Adiciona a figura 1: % de runs que resolveram o desafio (modelo x lab).

    Figura manchete do TCC: a taxa de resolução é quase saturada, então a狠抓
    ênfase aqui é no denominador — anotação "resolvidos/n" em cada barra deixa
    claro que quase 100% das rodadas completaram o objetivo.
    """
    if frame.empty:
        return _placeholder_figure(
            "Taxa de sucesso por laboratório e modelo",
            "Sem runs nos dados atuais.",
            "success_rate_by_lab",
        )

    labs = sorted(frame["lab"].unique())
    lab_labels = [LAB_LABELS.get(lab, str(lab)) for lab in labs]
    series_order = list(frame.groupby("series")["success"].mean()
                        .sort_values(ascending=False).index)

    stats = (frame.assign(lab=pd.Categorical(frame["lab"], labs))
                  .groupby(["lab", "series"], observed=True)["success"]
                  .agg(solved="sum", n="size"))

    fig, ax = plt.subplots(figsize=(14, 6))
    palette = sns.color_palette("colorblind", len(series_order))
    bar_w = 0.8 / len(series_order)
    x_base = np.arange(len(labs))
    for i, series in enumerate(series_order):
        heights, annots, xs = [], [], []
        for j, lab in enumerate(labs):
            try:
                solved, n = stats.loc[(lab, series), ["solved", "n"]]
            except KeyError:
                solved, n = 0, 0
            heights.append(100 * solved / n if n else 0.0)
            annots.append(f"{int(solved)}/{n}" if n else "–")
            xs.append(x_base[j] - 0.4 + bar_w * (i + 0.5))
        ax.bar(xs, heights, width=bar_w, label=series, color=palette[i],
               edgecolor="white", linewidth=0.6)
        for x, h, a in zip(xs, heights, annots):
            ax.text(x, min(h + 2.5, 103), a, ha="center", va="bottom",
                    fontsize=8.5, color="#333333")

    overall = 100 * frame["success"].sum() / len(frame)
    ax.set_xticks(x_base, lab_labels)
    ax.set_xlabel("Laboratório")
    ax.set_ylabel("Runs resolvidas (%)")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(title="Modelo", fontsize=9)
    ax.set_title(f"Resolução do desafio por modelo e lab — "
                 f"({int(frame['success'].sum())}/{len(frame)} runs, "
                 f"{overall:.1f}% de sucesso geral)", fontsize=12.5)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, "success_rate_by_lab")


def plot_time_turns_to_flag(frame, time_ylim=None, turns_ylim=None):
    """Graph 1: grouped bars of mean time/turns to flag per lab and model.

    Unlike success rate (saturated at 100%), time and turns actually separate
    labs and models — this is the difficulty-progression chart. Only
    successful runs count; error bars are one std across repetitions.

    ``time_ylim``/``turns_ylim`` fix both panels' y-axis so figures generated
    from different conditions (e.g. blind vs objective) are comparable. The
    bottom is always clamped to 0: negative time/turns are meaningless and
    only come from the ±1 std error bars dipping below zero.
    """
    ok = frame[frame["success"]]
    if ok.empty:
        return _placeholder_figure(
            "Tempo e turnos até a flag por laboratório e modelo",
            "Sem runs bem-sucedidas nos dados atuais.",
            "time_turns_to_flag_by_lab",
        )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    lab_order = [LAB_LABELS.get(lab, str(lab)) for lab in sorted(ok["lab"].unique())]
    for ax, column in (axes[0], "model_time_s"), (axes[1], "turn_count"):
        sns.barplot(data=ok, x="lab_label", y=column, hue="series",
                    order=lab_order, estimator="mean", errorbar="sd", ax=ax)
        # Pontos das runs individuais: com n=5 e CV de até 59%, a barra
        # sozinha sugere precisão espúria; os pontos mostram a dispersão real.
        sns.stripplot(data=ok, x="lab_label", y=column, hue="series",
                      order=lab_order, dodge=True, palette="dark:black",
                      alpha=0.6, size=4, jitter=0.08, legend=False, ax=ax)
    axes[0].set_xlabel("Laboratório")
    axes[0].set_ylabel("Tempo médio até a flag (s) — tempo do modelo")
    axes[0].set_title("Tempo até a flag")
    axes[1].set_xlabel("Laboratório")
    axes[1].set_ylabel("Turnos médios até a flag")
    axes[1].set_title("Turnos até a flag")
    axes[0].set_ylim(bottom=0)  # ±1 std pode descer abaixo de zero
    axes[1].set_ylim(bottom=0)
    if time_ylim:
        axes[0].set_ylim(*time_ylim)
    if turns_ylim:
        axes[1].set_ylim(*turns_ylim)
    # turnos são contagens inteiras: evita ticks "quebrados" (7.5, 12.5...)
    axes[1].yaxis.set_major_locator(MultipleLocator(1))
    axes[0].legend(title="Modelo", fontsize=8)
    axes[1].legend(title="Modelo", fontsize=8)

    fig.suptitle("Resolução: tempo e turnos até a flag (só sucessos, ±1 desvio)",
                 fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "time_turns_to_flag_by_lab")


def plot_judge_vs_execution(frame):
    """Graph: judge weight vs execution variables (2x2 scatter).

    Tests whether costlier runs (time, turns, errors, tokens) score worse as
    mentors. Marker shape encodes the judge verdict. Only evaluated runs.
    """
    judged = frame.dropna(subset=["judge_peso_ponderado"])
    if judged.empty:
        return _placeholder_figure(
            "Nota do juiz × execução",
            "Sem avaliações do juiz nos dados atuais.",
            "judge_vs_execution",
        )
    panels = [
        ("model_time_s", "Tempo do modelo (s)"),
        ("turn_count", "Turnos"),
        ("error_rate", "Taxa de erro de comandos"),
        ("total_tokens", "Total de tokens"),
    ]
    # Cores fixas por modelo + legenda manual: o legend automático do seaborn
    # adiciona linhas em branco com os nomes das variáveis ("series",
    # "judge_verdict").
    from matplotlib.lines import Line2D
    series_order = sorted(judged["series"].unique())
    palette = dict(zip(series_order,
                       sns.color_palette("colorblind", len(series_order))))
    legend_handles = (
        [Line2D([0], [0], marker="o", linestyle="", color=color, markersize=8,
                label=name)
         for name, color in palette.items()]
        + [Line2D([0], [0], marker="o", linestyle="", color="black",
                  markersize=8, label="aprova"),
           Line2D([0], [0], marker="X", linestyle="", color="black",
                  markersize=8, label="reprova")]
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (column, label) in zip(axes.flat, panels):
        sns.scatterplot(data=judged, x=column, y="judge_peso_ponderado",
                        hue="series", hue_order=series_order, palette=palette,
                        style="judge_verdict", markers={"aprova": "o", "reprova": "X"},
                        s=80, alpha=0.8, legend=False, ax=ax)
        ax.set_xlabel(label)
        ax.set_ylabel("Peso ponderado do juiz (0–5)")
        ax.set_ylim(-0.2, 5.2)
        ax.legend(handles=legend_handles, title="Modelo / veredicto", fontsize=8)
    fig.suptitle("Nota do juiz × variáveis de execução (só runs avaliadas)",
                 fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "judge_vs_execution")


def plot_efficiency_violins(frame, min_observations=2):
    """Graph 2: side-by-side violins of tokens and execution time per model."""
    usable = frame.groupby("series").filter(lambda g: len(g) >= min_observations)
    dropped = sorted(set(frame["series"]) - set(usable["series"]))
    if dropped:
        print(f"ℹ️  violin plots: series with < {min_observations} runs skipped: {dropped}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=False)
    sns.violinplot(data=usable, x="series", y="total_tokens", inner="quart",
                   cut=0, ax=axes[0])
    axes[0].set_xlabel("Modelo")
    axes[0].set_ylabel("Total de tokens")
    axes[0].set_title("Distribuição de tokens por run")
    axes[0].tick_params(axis="x", rotation=15)

    sns.violinplot(data=usable, x="series", y="model_time_s", inner="quart",
                   cut=0, ax=axes[1])
    axes[1].set_xlabel("Modelo")
    axes[1].set_ylabel("Tempo do modelo (s)")
    axes[1].set_title("Distribuição de tempo por run")
    axes[1].tick_params(axis="x", rotation=15)

    fig.suptitle("Eficiência: dispersão e mediana das repetições", fontsize=12)
    fig.tight_layout()
    return save_figure(fig, "efficiency_distribution")


def _placeholder_figure(title, message, name):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis("off")
    ax.set_title(title, fontsize=13)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12,
            transform=ax.transAxes)
    fig.tight_layout()
    return save_figure(fig, name)


def plot_judge_scores_heatmap(frame):
    """Graph 3: heatmap of mean mentor-rubric scores (rows) per model (cols)."""
    judged = frame.dropna(subset=list(SCORE_COLUMNS.values()), how="all")
    if judged.empty:
        return _placeholder_figure(
            "Avaliação do juiz por dimensão e modelo",
            "Sem avaliações do juiz nos dados atuais.",
            "judge_scores_heatmap",
        )
    means = judged.groupby("series")[list(SCORE_COLUMNS.values())].mean().T
    # Rebuild row labels in rubric order, keeping only available columns.
    ordered = [c for c in CRITERION_ORDER if SCORE_COLUMNS[c] in means.index]
    means = means.loc[[SCORE_COLUMNS[c] for c in ordered]]
    means.index = [CRITERION_LABELS[c] for c in ordered]

    annot = means.map(lambda v: f"{v:.2f}" if pd.notna(v) else "n/a")
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(means.columns) + 4), 5.5))
    sns.heatmap(means, annot=annot, fmt="", cmap="RdYlGn", vmin=0, vmax=5,
                linewidths=0.5, ax=ax, mask=means.isna(),
                cbar_kws={"label": "Nota média (0–5) — vermelho ruim, verde bom"})
    ax.set_xlabel("Modelo")
    ax.set_ylabel("Dimensão do juiz (mentor)")
    ax.set_title("Notas médias do juiz por dimensão e modelo")
    fig.tight_layout()
    return save_figure(fig, "judge_scores_heatmap")


def _parse_ylim(raw):
    """'MIN,MAX' -> (min, max), com o piso sempre em 0 (tempo/turnos < 0 não existem)."""
    try:
        low, high = (float(part) for part in raw.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'valor inválido: "{raw}" (use "MIN,MAX", ex.: "0,950")')
    if high <= 0 or high <= low:
        raise argparse.ArgumentTypeError(
            f'intervalo inválido: "{raw}" (MAX deve ser > MIN e > 0)')
    return (max(0.0, low), high)


FIGURES = ("success_rate_by_lab", "time_turns_to_flag_by_lab",
           "efficiency_distribution", "judge_scores_heatmap",
           "judge_vs_execution")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate benchmark figures")
    parser.add_argument("--current-only", action="store_true",
                        help="load only the current session (ignore results/archive-*)")
    parser.add_argument("--results-dir", default=RESULTS_DIR,
                        help="diretório com lab-*/results.json (default: results/)")
    parser.add_argument("--logs-dir", default=None,
                        help="diretório de run logs (default: logs/ para results/, "
                             "senão <results-dir>/logs)")
    parser.add_argument("--figures-dir", default=None,
                        help="saída das figuras (default: <results-dir>/figures)")
    parser.add_argument("--only", default=None,
                        help="gera só estas figuras (separadas por vírgula): "
                             + ", ".join(FIGURES))
    parser.add_argument("--time-ylim", type=_parse_ylim, default=None,
                        help='fixa o eixo y do painel de tempo, ex.: "0,950"')
    parser.add_argument("--turns-ylim", type=_parse_ylim, default=None,
                        help='fixa o eixo y do painel de turnos, ex.: "0,20"')
    args = parser.parse_args(argv)

    global FIGURES_DIR
    results_dir = os.path.abspath(args.results_dir)
    same_as_default = results_dir == os.path.abspath(RESULTS_DIR)
    logs_dir = args.logs_dir or (LOGS_DIR if same_as_default
                                 else os.path.join(results_dir, "logs"))
    FIGURES_DIR = args.figures_dir or os.path.join(results_dir, "figures")

    only = None
    if args.only:
        only = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = only - set(FIGURES)
        if unknown:
            parser.error(f"figura(s) desconhecida(s): {sorted(unknown)}; "
                         f"use {', '.join(FIGURES)}")

    apply_academic_style()
    frame = build_runs_dataframe(results_dir=results_dir, logs_dir=logs_dir,
                                 include_archives=not args.current_only)
    print(f"📊 {len(frame)} runs carregadas "
          f"({frame['lab'].nunique() if len(frame) else 0} labs, "
          f"{frame['model'].nunique() if len(frame) else 0} modelos)")
    if frame.empty:
        print("Nenhum dado encontrado em logs/ ou results/.")
        return []
    paths = []
    if not only or "success_rate_by_lab" in only:
        paths += plot_success_rate(frame)
    if not only or "time_turns_to_flag_by_lab" in only:
        paths += plot_time_turns_to_flag(frame, time_ylim=args.time_ylim,
                                         turns_ylim=args.turns_ylim)
    if not only or "efficiency_distribution" in only:
        paths += plot_efficiency_violins(frame)
    if not only or "judge_scores_heatmap" in only:
        paths += plot_judge_scores_heatmap(frame)
    if not only or "judge_vs_execution" in only:
        paths += plot_judge_vs_execution(frame)
    print(f"🖼️  {len(paths)} figuras em {FIGURES_DIR}")
    for path in paths:
        print(f"   {path}")
    return paths


if __name__ == "__main__":
    main()
