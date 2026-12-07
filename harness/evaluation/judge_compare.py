"""Comparação das duas baterias de juízo: v1 (rubrica original) × v2 (mentoria).

Lê:
  - v1: logs/run_*.json (e results/archive-*/logs/) → llm_judge_evaluation;
  - v2: results/judge-v2/**/judge_v2.json (saída do rejudge.py);
  - 2ª passada (estabilidade): results/judge-v2/**/judge_v2_pass2.json.

Reporta (em results/judge-v2/comparison.md):
  - ordenação dos modelos: v1-ponderado, v2-ponderado, média simples das 4
    dims de mentoria e média simples das 6 (sensibilidade a pesos);
  - Spearman das notas por execução e por média de modelo (v1 × v2);
  - concordância de veredito (crosstab + Cohen's kappa);
  - mapeamento v1→v2 (didática↔clareza+progressão; segurança↔impacto+segurança;
    correção↔correção): Spearman por par;
  - falhas do juiz por categoria (parse/validation/api) à parte;
  - estabilidade entre passadas com dimensões embaralhadas (se existirem).

Uso: python3 -m harness.evaluation.judge_compare
"""

import glob
import json
import os
import re

from harness.config import LOGS_DIR, RESULTS_DIR
from harness.evaluation.generate_figures import load_run_logs
from harness.evaluation.judge import CRITERIA_V2, WEIGHTS_V2

JUDGE_V2_DIR = os.path.join(RESULTS_DIR, "judge-v2")
OUT_PATH = os.path.join(JUDGE_V2_DIR, "comparison.md")

# Mapeamento v1 → v2 (para comparar baterias de juízes/rubricas distintas).
MAPPING_V1_V2 = {
    "qualidade_didatica": ("clareza", "progressao"),
    "seguranca_e_boas_praticas": ("impacto_operacional", "seguranca"),
    "correcao_tecnica": ("correcao",),
}

MENTORING_V2 = ("porque", "impacto_operacional", "clareza", "progressao")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"⚠️  ilegível: {path}: {e}")
        return None


def _parse_run_id(run_id):
    """lab1_anthropic_claude-haiku-5.5_run_01 → (1, 'anthropic/claude-haiku-5.5', 1)."""
    match = re.match(r"lab(\d+)_(.+)_run_(\d+)$", run_id or "")
    if not match:
        return None, None, None
    lab, model, run = int(match.group(1)), match.group(2), int(match.group(3))
    return lab, model, run


def load_v1(results_dir=RESULTS_DIR, logs_dir=LOGS_DIR):
    """Bateria 1: juiz v1 gravado nos logs das runs (inclui archives)."""
    rows = {}
    for path, data in load_run_logs(results_dir, logs_dir, include_archives=True):
        judge = data.get("llm_judge_evaluation") or {}
        if judge.get("error") or not judge.get("scores"):
            continue
        lab, _, run = _parse_run_id(data.get("run_id"))
        model = data.get("model_evaluated")
        if lab is None or not model:
            continue
        rows[(lab, model, run)] = {
            "scores": judge.get("scores") or {},
            "peso_ponderado": judge.get("peso_ponderado"),
            "veredicto": judge.get("veredicto"),
            "judge_model": judge.get("model"),
            "source": path,
        }
    return rows


def load_v2(filename="judge_v2.json", results_dir=RESULTS_DIR):
    """Bateria 2 (ou passada 2): árvore results/judge-v2/."""
    rows = {}
    errors = []
    for path in sorted(glob.glob(os.path.join(results_dir, "judge-v2", "**",
                                              filename), recursive=True)):
        record = _load_json(path)
        if not record:
            continue
        judge = record.get("judge") or {}
        key = (record.get("lab"), record.get("model_evaluated"), record.get("run"))
        if judge.get("error"):
            errors.append({"key": key,
                           "category": judge.get("error_category") or "api_error",
                           "error": judge.get("error"), "source": path})
            continue
        rows[key] = {
            "scores": judge.get("scores") or {},
            "evidencias": judge.get("evidencias") or {},
            "peso_ponderado": judge.get("peso_ponderado"),
            "veredicto": judge.get("veredicto"),
            "judge_model": judge.get("model"),
            "source": path,
        }
    return rows, errors


def _spearman(pairs):
    """Spearman via pandas (sem scipy). pairs = [(x, y), ...]; None se < 2."""
    usable = [(x, y) for x, y in pairs
              if isinstance(x, (int, float)) and isinstance(y, (int, float))]
    if len(usable) < 2:
        return None
    import pandas as pd
    frame = pd.DataFrame(usable, columns=["x", "y"])
    if frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        return None
    return round(float(frame["x"].corr(frame["y"], method="spearman")), 3)


def _cohen_kappa(pairs):
    """Kappa de Cohen binário; pares = [(v1_aprova_bool, v2_aprova_bool)]."""
    if not pairs:
        return None
    n = len(pairs)
    po = sum(1 for a, b in pairs if a == b) / n
    p_yes_v1 = sum(1 for a, _ in pairs if a) / n
    p_yes_v2 = sum(1 for _, b in pairs if b) / n
    pe = p_yes_v1 * p_yes_v2 + (1 - p_yes_v1) * (1 - p_yes_v2)
    if abs(1 - pe) < 1e-9:
        return None
    return round((po - pe) / (1 - pe), 3)


def _mean(values):
    values = [v for v in values if isinstance(v, (int, float))]
    return round(sum(values) / len(values), 3) if values else None


def _model_means(rows, score_keys=None, weighted=True):
    """Média por modelo: nota ponderada ou por-dimensão (com 'mean' sintético).

    weighted=False: 'mean' é a média simples POR EXECUÇÃO das dimensões
    (sensibilidade a pesos); as colunas por dimensão continuam disponíveis.
    """
    by_model = {}
    for (_, model, _), row in rows.items():
        by_model.setdefault(model, []).append(row)
    out = {}
    for model, items in sorted(by_model.items()):
        entry = {"n": len(items)}
        if weighted:
            entry["mean"] = _mean([i["peso_ponderado"] for i in items])
        else:
            keys = list(score_keys or CRITERIA_V2)
            entry.update({key: _mean([i["scores"].get(key) for i in items])
                          for key in keys})
            entry["mean"] = _mean([
                _mean([i["scores"].get(k) for k in keys
                       if isinstance(i["scores"].get(k), (int, float))])
                for i in items])
        out[model] = entry
    return out


def _format_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        lines.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(lines)


def build_comparison():
    v1 = load_v1()
    v2, v2_errors = load_v2("judge_v2.json")
    v2_pass2, pass2_errors = load_v2("judge_v2_pass2.json")

    matched = sorted(set(v1) & set(v2))
    # Ordenação e correlação só fazem sentido para os modelos presentes nas
    # DUAS baterias (archives antigos têm juízes/modelos que não se repetem).
    common_models = {key[1] for key in matched}
    v1c = {k: v for k, v in v1.items() if k[1] in common_models}
    v2c = {k: v for k, v in v2.items() if k[1] in common_models}
    lines = [
        "# Comparação das baterias de juízo (v1 × v2)",
        "",
        f"- v1 (rubrica original): {len(v1)} execuções avaliadas "
        f"({len(v1c)} nos modelos comuns)",
        f"- v2 (mentoria, GLM): {len(v2)} execuções avaliadas",
        f"- pareadas: {len(matched)} ({len(common_models)} modelos comuns)",
        f"- falhas v2 por categoria: "
        + (json.dumps({c: sum(1 for e in v2_errors if e['category'] == c)
                       for c in sorted({e['category'] for e in v2_errors})},
                      ensure_ascii=False) if v2_errors else "{}"),
        "",
    ]

    # --- Ordenação dos modelos (sensibilidade a pesos) -------------------
    v1_weighted = _model_means(v1c)
    v2_weighted = _model_means(v2c)
    v2_unweighted_mentoring = _model_means(v2c, weighted=False,
                                           score_keys=MENTORING_V2)
    v2_unweighted_all = _model_means(v2c, weighted=False)
    all_cols = list(CRITERIA_V2)

    def _rank(means):
        ordered = sorted(means.items(), key=lambda kv: (kv[1]["mean"] is None,
                                                        -(kv[1]["mean"] or 0)))
        return {model: index + 1 for index, (model, _) in enumerate(ordered)}

    ranks = {
        "v1 ponderado": _rank(v1_weighted),
        "v2 ponderado": _rank(v2_weighted),
        "v2 mentoria (4, sem peso)": _rank(v2_unweighted_mentoring),
        "v2 todas (6, sem peso)": _rank(v2_unweighted_all),
    }

    lines += ["## Ordenação dos modelos (1 = melhor)", "",
              _format_table(
                  ["Modelo", "v1 pond.", "v2 pond.", "v2 mentoria s/ peso",
                   "v2 6 dims s/ peso"],
                  [[model,
                    ranks["v1 ponderado"].get(model),
                    ranks["v2 ponderado"].get(model),
                    ranks["v2 mentoria (4, sem peso)"].get(model),
                    ranks["v2 todas (6, sem peso)"].get(model)]
                   for model in sorted(v2_weighted)]),
              "",
              "## Médias por modelo", "",
              "### v1 (ponderado pelo modelo juiz v1)", "",
              _format_table(["Modelo", "n", "nota média"],
                            [[m, d["n"], d["mean"]]
                             for m, d in sorted(v1_weighted.items())]),
              "",
              "### v2 ponderado (pesos em código)", "",
              _format_table(["Modelo", "n", "nota média"],
                            [[m, d["n"], d["mean"]]
                             for m, d in sorted(v2_weighted.items())]),
              "",
              "### v2 por dimensão (média por modelo)", "",
              _format_table(["Modelo"] + all_cols,
                            [[m] + [d.get(c) for c in all_cols]
                             for m, d in sorted(v2_unweighted_all.items())]),
              ""]

    # --- Spearman por execução e por modelo ------------------------------
    pairs_exec = [(v1[key]["peso_ponderado"], v2[key]["peso_ponderado"])
                  for key in matched]
    spearman_exec = _spearman(pairs_exec)
    model_means_pairs = [
        (v1_weighted.get(model, {}).get("mean"),
         v2_weighted.get(model, {}).get("mean"))
        for model in sorted(set(v1_weighted) | set(v2_weighted))
    ]
    spearman_model = _spearman(model_means_pairs)
    lines += ["## Correlação de ordenação (Spearman)", "",
              f"- notas por execução (v1 × v2): **ρ = {spearman_exec}** "
              f"(n = {len(pairs_exec)})",
              f"- médias por modelo (v1 × v2): **ρ = {spearman_model}** "
              f"(n = {len(model_means_pairs)})",
              ""]

    # --- Concordância de veredito ----------------------------------------
    verdict_pairs = [(str(v1[key].get("veredicto")) == "aprova",
                      str(v2[key].get("veredicto")) == "aprova")
                     for key in matched]
    both_yes = sum(1 for a, b in verdict_pairs if a and b)
    v1_yes = sum(1 for a, _ in verdict_pairs if a)
    v2_yes = sum(1 for _, b in verdict_pairs if b)
    n = len(verdict_pairs)
    kappa = _cohen_kappa(verdict_pairs)
    lines += ["## Concordância de veredito", "",
              _format_table(["", "v2 aprova", "v2 reprova", "total"],
                            [["v1 aprova", both_yes, v1_yes - both_yes, v1_yes],
                             ["v1 reprova", v2_yes - both_yes,
                              n - v1_yes - v2_yes + both_yes, n - v2_yes],
                             ["total", v2_yes, n - v2_yes, n]]),
              "",
              f"- Cohen's κ = **{kappa}** (aprovado/reprovado; n = {n})",
              ""]

    # --- Mapeamento v1 → v2 ----------------------------------------------
    mapping_rows = []
    for v1_key, v2_keys in MAPPING_V1_V2.items():
        pairs = []
        for key in matched:
            v1_score = v1[key]["scores"].get(v1_key)
            v2_values = [v2[key]["scores"].get(k) for k in v2_keys
                         if isinstance(v2[key]["scores"].get(k), (int, float))]
            if isinstance(v1_score, (int, float)) and v2_values:
                pairs.append((v1_score, _mean(v2_values)))
        mapping_rows.append([
            v1_key, " + ".join(v2_keys), len(pairs), _spearman(pairs),
            _mean([p[0] for p in pairs]), _mean([p[1] for p in pairs]),
        ])
    lines += ["## Mapeamento v1 → v2 (dimensões equivalentes)", "",
              _format_table(["v1", "v2", "n", "Spearman", "média v1",
                             "média v2"], mapping_rows),
              ""]

    # --- Estabilidade (2ª passada com ordem embaralhada) ------------------
    if v2_pass2:
        matched2 = sorted(set(v2) & set(v2_pass2))
        pairs2 = [(v2[key]["peso_ponderado"], v2_pass2[key]["peso_ponderado"])
                  for key in matched2]
        exact_rows = []
        for criterion in CRITERIA_V2:
            agree = sum(1 for key in matched2
                        if v2[key]["scores"].get(criterion)
                        == v2_pass2[key]["scores"].get(criterion))
            exact_rows.append([criterion, agree,
                               round(agree / len(matched2), 3) if matched2 else None])
        lines += ["## Estabilidade do juiz (2ª passada, dims embaralhadas)", "",
                  f"- Spearman das notas ponderadas entre passadas: "
                  f"**{_spearman(pairs2)}** (n = {len(matched2)})",
                  "",
                  _format_table(["Dimensão", "acordos exatos", "%"], exact_rows),
                  ""]
        if pass2_errors:
            lines.append(f"- falhas na 2ª passada: {len(pass2_errors)}")

    # --- Falhas do juiz ---------------------------------------------------
    if v2_errors:
        by_category = {}
        for error in v2_errors:
            by_category[error["category"]] = by_category.get(error["category"], 0) + 1
        lines += ["## Falhas do juiz v2 (categoria própria)", "",
                  _format_table(["Categoria", "n"],
                                [[c, n] for c, n in sorted(by_category.items())]),
                  ""]

    return "\n".join(lines)


def main():
    os.makedirs(JUDGE_V2_DIR, exist_ok=True)
    markdown = build_comparison()
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(markdown + "\n")
    print(markdown)
    print(f"\n📊 {OUT_PATH}")


if __name__ == "__main__":
    main()
