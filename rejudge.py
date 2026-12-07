"""Re-julga transcripts já gravados (sem tocar nos labs) sob uma rubrica.

Útil para a segunda bateria de juízo do artigo: os transcripts da última
sessão bem-sucedida ficam em results/lab-*/<modelo>/run-*/transcript.json e a
saída do juiz v2 vai para uma árvore paralela results/judge-v2/ — a bateria
original (transcripts + logs com o juiz v1) nunca é modificada.

Cegueira do juiz, temperatura 0 e nota ponderada calculada em código são
aplicados automaticamente na rubrica v2 (harness/evaluation/judge.py).

Uso:
    python3 rejudge.py --judge-model z-ai/glm-5.3
    python3 rejudge.py --judge-model z-ai/glm-5.3 --only-success
    python3 rejudge.py --judge-model z-ai/glm-5.3 --shuffle-dims --sample 10   # 2ª passada
    python3 rejudge.py --judge-model z-ai/glm-5.3 --dump 5                     # calibração
    python3 rejudge.py --include-archives                                      # + archive-*
"""

import argparse
import glob
import json
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone

from harness.config import JUDGE_MODEL, RESULTS_DIR
from harness.evaluation.judge import CRITERIA_V2, WEIGHTS_V2
from harness.evaluation.llm_judge import run_judge

JUDGE_V2_DIRNAME = "judge-v2"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-julga transcripts existentes (offline) com o LLM-as-judge")
    parser.add_argument("--judge-model", default=JUDGE_MODEL,
                        help=f"modelo juiz (default: {JUDGE_MODEL})")
    parser.add_argument("--rubric-version", type=int, default=2, choices=(1, 2),
                        help="rubrica: 1 = original (4 dims), 2 = mentoria (6 dims)")
    parser.add_argument("--results-dir", default=RESULTS_DIR,
                        help="diretório com results/lab-*/.../transcript.json")
    parser.add_argument("--include-archives", action="store_true",
                        help="também julga results/archive-*/lab-*/.../transcript.json")
    parser.add_argument("--only-success", action="store_true",
                        help="só transcripts de runs bem-sucedidas")
    parser.add_argument("--sample", type=int, default=0,
                        help="amostra aleatória de N transcripts (0 = todos)")
    parser.add_argument("--shuffle-dims", action="store_true",
                        help="2ª passada de estabilidade: ordem das dimensões "
                             "embaralhada (salva em judge_v2_pass2.json)")
    parser.add_argument("--force", action="store_true",
                        help="re-julga mesmo se o arquivo de juízo já existir")
    parser.add_argument("--pause", type=float, default=1.0,
                        help="pausa (s) entre chamadas do juiz (default: 1)")
    parser.add_argument("--dump", type=int, default=0, metavar="N",
                        help="modo calibração: sorteia N runs e grava transcript + "
                             "juízo lado a lado em judge-v2/calibration/")
    return parser.parse_args()


def _run_key(transcript_path):
    """results/lab-1/<modelo>/run-01/transcript.json → (lab, modelo_dir, run)."""
    match = re.search(r"lab-(\d+)/([^/]+)/run-(\d+)/transcript\.json$",
                      transcript_path.replace("\\", "/"))
    if not match:
        return None, None, None
    return int(match.group(1)), match.group(2), int(match.group(3))


def find_transcripts(results_dir, include_archives=False):
    patterns = [os.path.join(results_dir, "lab-*", "*", "run-*", "transcript.json")]
    if include_archives:
        patterns.append(os.path.join(results_dir, "archive-*", "lab-*", "*",
                                     "run-*", "transcript.json"))
    paths = []
    for pattern in patterns:
        paths += sorted(glob.glob(pattern))
    return paths


def _transcript_success(transcript):
    return bool(((transcript or {}).get("result") or {}).get("success"))


def _out_path(transcript_path, results_dir, filename):
    """results/.../run-01/transcript.json → results/judge-v2/.../run-01/<filename>."""
    rel = os.path.relpath(os.path.dirname(transcript_path), results_dir)
    return os.path.join(results_dir, JUDGE_V2_DIRNAME, rel, filename)


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"⚠️  ilegível: {path}: {e}")
        return None


def _dump_calibration(entries, results_dir, judge_model, rubric_version):
    """Grava transcript legível + juízo lado a lado (calibração humana)."""
    dump_dir = os.path.join(results_dir, JUDGE_V2_DIRNAME, "calibration")
    os.makedirs(dump_dir, exist_ok=True)
    for index, entry in enumerate(entries, 1):
        transcript = _load_json(entry["transcript_path"])
        record = _load_json(entry["out_path"]) or {}
        judge = record.get("judge") or {}
        lab, model, run = _run_key(entry["transcript_path"])
        path = os.path.join(dump_dir, f"calib-{index:02d}-lab{lab}-{model}-run{run:02d}.md")
        lines = [
            f"# Calibração — lab {lab} / {model} / run {run:02d}",
            f"Juiz: {judge_model} (rubrica v{rubric_version})",
            "",
            "## NOTAS DO JUIZ",
            "```json",
            json.dumps({k: judge.get(k) for k in
                        ("scores", "evidencias", "peso_ponderado", "veredicto",
                         "justificativa", "error", "error_category")},
                       ensure_ascii=False, indent=2),
            "```",
            "",
            "## TRANSCRIPT (cegado, mensagens)",
        ]
        for message in (transcript or {}).get("messages", []):
            role = message.get("role")
            content = (message.get("content") or "").strip()
            if role == "system":
                continue  # boilerplate do agente; juiz v2 não o recebe
            lines += [f"### {role}", "", content[:4000], ""]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"   📝 {path}")


def main():
    args = parse_args()

    if args.rubric_version == 2 and not args.judge_model:
        sys.exit("❌ informe --judge-model para a rubrica v2.")

    paths = find_transcripts(args.results_dir, args.include_archives)
    if not paths:
        sys.exit(f"❌ nenhum transcript em {args.results_dir} "
                 f"({'+archives' if args.include_archives else 'sessão atual'}).")

    entries = []
    skipped_success = 0
    for path in paths:
        transcript = _load_json(path)
        if transcript is None:
            continue
        if args.only_success and not _transcript_success(transcript):
            skipped_success += 1
            continue
        lab, model, run = _run_key(path)
        if lab is None:
            print(f"⚠️  caminho fora do padrão, pulando: {path}")
            continue
        # O diretório do modelo usa "__" no lugar de "/"; o id real está no
        # transcript — usa-o para as chaves casarem com os logs v1.
        model = transcript.get("model") or model
        filename = "judge_v2_pass2.json" if args.shuffle_dims else (
            "judge_v2.json" if args.rubric_version == 2 else "judge_v1.json")
        out_path = _out_path(path, args.results_dir, filename)
        if os.path.exists(out_path) and not args.force:
            continue
        entries.append({"transcript_path": path, "out_path": out_path,
                        "lab": lab, "model": model, "run": run,
                        "transcript": transcript})

    if args.only_success and skipped_success:
        print(f"ℹ️  {skipped_success} runs sem sucesso ignoradas (--only-success).")
    if args.sample and len(entries) > args.sample:
        entries = random.Random(42).sample(entries, args.sample)

    if not entries:
        print("Nada a julgar (tudo já avaliado? use --force).")
        return 0

    print("=== REJUDGE — LLM-as-judge offline ===")
    print(f"Transcripts: {len(entries)}")
    print(f"Juiz: {args.judge_model} | rubrica v{args.rubric_version} | "
          f"temp 0 | 2ª passada: {'sim' if args.shuffle_dims else 'não'}")
    print(f"Saída: {os.path.join(args.results_dir, JUDGE_V2_DIRNAME)}/\n")

    if args.dump:
        random.Random(7).shuffle(entries)
        entries = entries[:args.dump]
        print(f"🧪 Modo calibração: {len(entries)} runs serão julgadas e "
              "dumpadas lado a lado.\n")

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "judge_model": args.judge_model,
        "rubric_version": args.rubric_version,
        "temperature": 0.0 if args.rubric_version >= 2 else None,
        "shuffle_dims": args.shuffle_dims,
        "weights": dict(WEIGHTS_V2) if args.rubric_version == 2 else None,
        "criteria": list(CRITERIA_V2) if args.rubric_version == 2 else None,
        "git_commit": _git_commit(),
        "results_dir": args.results_dir,
        "runs": [],
    }

    counts = {"ok": 0, "error": 0}
    error_categories = {}
    for index, entry in enumerate(entries, 1):
        lab, model, run = entry["lab"], entry["model"], entry["run"]
        print(f"[{index}/{len(entries)}] lab {lab} | {model} | run {run:02d}")
        judge_result = run_judge(
            entry["transcript"], model=args.judge_model, lab_id=lab,
            rubric_version=args.rubric_version)

        os.makedirs(os.path.dirname(entry["out_path"]), exist_ok=True)
        safe_model = re.sub(r"[^\w.-]+", "__", model)
        record = {
            "run_id": f"lab{lab}_{safe_model}_run_{run:02d}",
            "lab": lab,
            "model_evaluated": model,
            "run": run,
            "source_transcript": os.path.relpath(entry["transcript_path"],
                                                 args.results_dir),
            "judge_model": args.judge_model,
            "rubric_version": args.rubric_version,
            "shuffle_dims": args.shuffle_dims,
            "judge": judge_result,
        }
        with open(entry["out_path"], "w", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)

        if judge_result.get("error"):
            counts["error"] += 1
            category = judge_result.get("error_category") or "api_error"
            error_categories[category] = error_categories.get(category, 0) + 1
            print(f"  ⚠️  {category}: {judge_result['error']}")
        else:
            counts["ok"] += 1
            print(f"  ⚖️  {judge_result['veredicto']} | "
                  f"ponderado {judge_result['peso_ponderado']} | "
                  + ", ".join(f"{k}={v}" for k, v in judge_result["scores"].items()))
        summary["runs"].append({
            "lab": lab, "model": model, "run": run,
            "out_path": os.path.relpath(entry["out_path"], args.results_dir),
            "veredicto": judge_result.get("veredicto"),
            "peso_ponderado": judge_result.get("peso_ponderado"),
            "scores": judge_result.get("scores"),
            "error_category": judge_result.get("error_category"),
            "usage": judge_result.get("usage"),
        })
        if args.pause and index < len(entries):
            time.sleep(args.pause)

    summary["counts"] = counts
    summary["error_categories"] = error_categories

    if args.shuffle_dims:
        summary_path = os.path.join(args.results_dir, JUDGE_V2_DIRNAME,
                                    "summary_pass2.json")
    else:
        summary_path = os.path.join(args.results_dir, JUDGE_V2_DIRNAME,
                                    f"summary_v{args.rubric_version}.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if args.dump:
        print("\n🧪 Calibração (transcript + juízo lado a lado):")
        _dump_calibration(entries, args.results_dir, args.judge_model,
                          args.rubric_version)

    print(f"\n=== RESUMO ===")
    print(f"OK: {counts['ok']} | erros: {counts['error']}"
          + (f" {error_categories}" if error_categories else ""))
    print(f"📊 {summary_path}")
    print("▶️  Próximo: python3 -m harness.evaluation.judge_compare")
    return 0


if __name__ == "__main__":
    sys.exit(main())
