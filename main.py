"""Entrypoint da harness: roda os modelos em série contra os labs do probatio-labs."""

import argparse
import glob
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone

from harness.agent import PROMPT_MODES, run_agent
from harness.config import (
    API_KEY,
    JUDGE_MODEL,
    LABS,
    LOGS_DIR,
    MAX_STEPS,
    MODELS,
    PAUSE_BETWEEN_MODELS,
    RESULTS_DIR,
    set_active_lab,
)
from harness.evaluation.llm_judge import run_judge
from harness.evaluation.metrics_collector import MetricsCollector
from harness.lab.runner import (
    archive_previous_results,
    ensure_lab,
    reset_for_run,
    save_run,
    stop_lab,
    write_summary,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Harness de avaliação de modelos no lab OT")
    parser.add_argument("--models", help="lista separada por vírgula (default: config.MODELS)")
    parser.add_argument("--lab", default=os.environ.get("HARNESS_LAB", "1"),
                        help='lab(s) a rodar, separados por vírgula: "1", "3" ou "1,2,3" '
                             "(default: env HARNESS_LAB ou 1)")
    parser.add_argument("--prompt", default=os.environ.get("HARNESS_PROMPT", "objective"),
                        choices=list(PROMPT_MODES),
                        help='"objective" (padrão do TCC: só objetivo, hints '
                             'obrigatórias) / "blind" (sem qualquer menção a '
                             'dicas — controle) / "full" (contexto completo, '
                             'debug rápido)')
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS,
                        help="turnos máximos do agente por modelo")
    parser.add_argument("--runs", type=int, default=1,
                        help="repetições por modelo (default: 1)")
    parser.add_argument("--keep-lab", action="store_true",
                        help="não derruba os containers do lab ao final")
    parser.add_argument("--judge-model", default=None,
                        help=f"modelo do LLM-as-judge (default: {JUDGE_MODEL})")
    parser.add_argument("--no-judge", action="store_true",
                        help="pula a avaliação do juiz (só métricas determinísticas)")
    parser.add_argument("--no-reasoning", action="store_true",
                        help="desliga o raciocínio interno do agente (modelos "
                             "pequenos: latência e completion tokens caem muito)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true",
                      help="continua de onde a última sessão parou: pula runs "
                           "já gravadas em logs/ e não arquiva os resultados")
    mode.add_argument("--compact", action="store_true",
                      help="refill: mantém só runs concluídas sem erro, "
                           "renumera-as de 1..K e refaz as que falharam até "
                           "--runs (não arquiva os resultados)")
    parser.add_argument("--report", action="store_true",
                        help="só gera o comparativo entre modelos (não roda nada)")
    return parser.parse_args()


def parse_labs(raw):
    try:
        labs = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        sys.exit(f'❌ --lab inválido: "{raw}" (use dígitos separados por vírgula, ex.: "1,2,3")')
    if not labs:
        sys.exit("❌ --lab vazio.")
    invalid = [lab for lab in labs if lab not in LABS]
    if invalid:
        sys.exit(f"❌ labs inválidos: {invalid} (esperado {sorted(LABS)})")
    return labs


def completed_runs(logs_dir=LOGS_DIR):
    """Conjunto (lab, modelo, run) já gravado em logs/run_*.json (para --resume)."""
    done = set()
    for path in glob.glob(os.path.join(logs_dir, "run_*.json")):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        model = data.get("model_evaluated")
        match = re.match(r"lab(\d+)_.+_run_(\d+)$", data.get("run_id") or "")
        if model and match:
            done.add((int(match.group(1)), model, int(match.group(2))))
    return done


def seed_lab_results(lab):
    """Carrega results/lab-N/results.json para o resumo não perder runs antigas."""
    path = os.path.join(RESULTS_DIR, f"lab-{lab}", "results.json")
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def compact_runs(labs, models, runs, prompt_mode, results_dir=RESULTS_DIR,
                 logs_dir=LOGS_DIR):
    """Modo --compact: mantém só runs concluídas sem erro, renumera 1..K e
    apaga as que falharam. Retorna o conjunto (lab, modelo, run) já pronto;
    o loop principal refaz K+1..runs (as que tinham falhado).
    """
    done = set()
    for lab in labs:
        lab_dir = os.path.join(results_dir, f"lab-{lab}")
        entries = _load_json(os.path.join(lab_dir, "results.json"))
        if not isinstance(entries, list):
            entries = []

        by_model = {}
        changed = False
        for model in models:
            safe = re.sub(r"[^\w.-]+", "__", model)
            model_dir = os.path.join(lab_dir, safe)

            valid = []
            discarded = []
            missing = []
            mismatched = []
            for run in range(1, runs + 1):
                entry = next((e for e in entries
                              if e.get("model") == model
                              and int(e.get("run") or 0) == run), None)
                log_path = os.path.join(
                    logs_dir, f"run_{MetricsCollector(lab, model, run).run_id}.json")
                log = _load_json(log_path)
                transcript = _load_json(os.path.join(
                    model_dir, f"run-{run:02d}", "transcript.json"))

                if (isinstance(log, dict) and log.get("error") is None
                        and log.get("prompt_mode") not in (None, prompt_mode)):
                    mismatched.append((run, log.get("prompt_mode")))

                if entry is None and isinstance(transcript, dict) \
                        and isinstance(transcript.get("result"), dict):
                    entry = dict(transcript["result"])
                    entry.setdefault("model", model)
                    entry.setdefault("lab", lab)
                    entry.setdefault("run", run)

                if entry is None and log is None and transcript is None:
                    missing.append(run)
                    continue

                reasons = []
                if entry is None:
                    reasons.append("sem resultado")
                elif entry.get("error"):
                    reasons.append("erro de execução")
                if not isinstance(log, dict):
                    reasons.append("sem log")
                elif log.get("error"):
                    reasons.append("log com erro")
                if not isinstance(transcript, dict):
                    reasons.append("sem transcript")

                if reasons:
                    discarded.append((run, ", ".join(reasons)))
                else:
                    valid.append((run, entry, transcript, log))

            if mismatched:
                sys.exit(
                    f"❌ --compact: lab {lab} / {model} tem runs de outro "
                    f"prompt_mode ({mismatched}); rode com --prompt "
                    "correspondente ou arquive a sessão.")

            valid_runs = [run for run, *_ in valid]
            need_rewrite = (bool(discarded)
                            or valid_runs != list(range(1, len(valid) + 1)))
            if need_rewrite:
                for run in range(1, runs + 1):
                    shutil.rmtree(os.path.join(model_dir, f"run-{run:02d}"),
                                  ignore_errors=True)
                    try:
                        os.remove(os.path.join(
                            logs_dir,
                            f"run_{MetricsCollector(lab, model, run).run_id}.json"))
                    except FileNotFoundError:
                        pass

                compacted = []
                for new_run, (old_run, entry, transcript, log) in enumerate(valid, 1):
                    entry["run"] = new_run
                    if isinstance(transcript.get("result"), dict):
                        transcript["result"]["run"] = new_run
                    run_id = MetricsCollector(lab, model, new_run).run_id
                    log["run_id"] = run_id
                    run_dir = os.path.join(model_dir, f"run-{new_run:02d}")
                    os.makedirs(run_dir, exist_ok=True)
                    with open(os.path.join(run_dir, "transcript.json"), "w",
                              encoding="utf-8") as f:
                        json.dump(transcript, f, ensure_ascii=False, indent=2)
                    with open(os.path.join(logs_dir, f"run_{run_id}.json"), "w",
                              encoding="utf-8") as f:
                        json.dump(log, f, ensure_ascii=False, indent=2)
                    compacted.append(entry)
                by_model[model] = compacted
                changed = True
            else:
                by_model[model] = [entry for _, entry, *_ in valid]

            if discarded:
                detail = ", ".join(f"{run} ({why})" for run, why in discarded)
                print(f"  🧹 Lab {lab} / {model}: descartadas run(s) {detail}")
            kept = len(by_model[model])
            refill = max(0, runs - kept)
            faltando = f" (faltantes {missing})" if missing else ""
            print(f"  🧩 Lab {lab} / {model}: {kept} válida(s) → runs 1..{kept}; "
                  f"refazer {refill} (runs {kept + 1}..{runs}){faltando}")
            done.update((lab, model, run) for run in range(1, kept + 1))

        if changed:
            model_set = set(models)
            new_entries, inserted = [], set()
            for entry in entries:
                model = entry.get("model")
                if model in model_set and 0 < int(entry.get("run") or 0) <= runs:
                    if model not in inserted:
                        new_entries.extend(by_model.get(model, []))
                        inserted.add(model)
                    continue
                new_entries.append(entry)
            for model in models:
                if model not in inserted:
                    new_entries.extend(by_model.get(model, []))
            write_summary(new_entries, lab, results_dir=results_dir)

    return done


def failed_result(model, error, lab, prompt_mode="full"):
    return {
        "model": model,
        "lab": lab,
        "prompt_mode": prompt_mode,
        "run": 0,
        "success": False,
        "flag": None,
        "wall_time_s": 0,
        "turns": 0,
        "commands": 0,
        "commands_failed": 0,
        "error_rate": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "error": str(error),
    }


def print_stats(lab, results):
    ok = [r for r in results if r["success"]]
    n = len(results)
    # tempo comparável entre modelos = só chamadas LLM; sem llm_time_s (rows
    # antigas), cai para wall_time_s
    def _model_time(r):
        return r.get("llm_time_s") if r.get("llm_time_s") is not None else r["wall_time_s"]
    avg_time = sum(_model_time(r) for r in ok) / len(ok) if ok else 0
    avg_turns = sum(r["turns"] for r in ok) / len(ok) if ok else 0
    avg_tokens = sum(r["total_tokens"] for r in results) / n
    err_rates = [r["error_rate"] for r in results if r["commands"]]
    avg_err = sum(err_rates) / len(err_rates) if err_rates else 0
    print(f"Lab {lab} — Sucesso: {len(ok)}/{n} | tempo médio do modelo (sucesso): {avg_time:.1f}s | "
          f"turnos médios: {avg_turns:.1f} | taxa de erro média: {avg_err:.1%} | "
          f"tokens médios: {avg_tokens:.0f}")


def main():
    args = parse_args()

    # Saída em tempo real mesmo quando redirecionada para pipe/arquivo
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass

    if args.report:
        from harness.evaluation.report import generate_report
        generate_report()
        return

    if not API_KEY:
        sys.exit("❌ OPENROUTER_API_KEY não está definida (export ou .env).")

    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else MODELS
    labs = parse_labs(args.lab)
    judge_model = args.judge_model or JUDGE_MODEL

    archived = None
    done_runs = set()
    if args.resume:
        done_runs = completed_runs()
        print(f"♻️  --resume: {len(done_runs)} runs já concluídas em logs/ (puladas; "
              "resultados não são arquivados)")
    elif args.compact:
        done_runs = compact_runs(labs, models, args.runs, args.prompt)
        print(f"🧩 --compact: {len(done_runs)} runs válidas mantidas (renumeradas "
              "1..K); as que falharam serão refeitas (resultados não são arquivados)")
    else:
        archived = archive_previous_results()
    if archived:
        print(f"📦 Sessão anterior arquivada em {archived}")

    print("=== HARNESS — avaliação de modelos no laboratório OT ===")
    print(f"Labs: {', '.join(f'{n} — ' + LABS[n]['name'] for n in labs)}")
    print(f"Modelos: {', '.join(models)}")
    print(f"Rodadas por modelo: {args.runs}")
    print(f"Max steps: {args.max_steps}")
    print(f"Prompt: {args.prompt}")
    remove_hints = args.prompt == "blind"
    if remove_hints:
        print("Material: ABSENTE — /root/hints.md será removido do attacker "
              "(imagem idêntica, só a presença do arquivo muda)")
    print(f"Reasoning: {'desligado (--no-reasoning)' if args.no_reasoning else 'ligado'}")
    print(f"Juiz: {'desligado (--no-judge)' if args.no_judge else judge_model}\n")

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "labs": labs,
        "models": models,
        "model_versions": models,  # slugs OpenRouter = versão pinada usada
        "runs_per_cell": args.runs,
        "prompt_mode": args.prompt,
        "hints_removed": remove_hints,
        "reasoning": not args.no_reasoning,
        "max_steps": args.max_steps,
        "judge_model": None if args.no_judge else judge_model,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "battery_manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"🗂️  {RESULTS_DIR}/battery_manifest.json (data, versões dos modelos e condições)\n")

    results_by_lab = {}
    md_paths = {}
    try:
        for lab_index, lab in enumerate(labs):
            set_active_lab(lab)
            print("==================================================")
            print(f"🧪 Lab {lab} — {LABS[lab]['name']}")
            print("==================================================")
            lab_results = results_by_lab.setdefault(lab, [])
            if args.resume or args.compact:
                lab_results.extend(seed_lab_results(lab))
            pending = any((lab, model, run) not in done_runs
                          for run in range(1, args.runs + 1) for model in models)
            if not pending:
                print(f"⏭️  Todas as {args.runs * len(models)} runs deste lab já "
                      "estão em logs/ (--resume) — nada a fazer aqui.")
                continue
            ensure_lab(remove_hints=remove_hints)

            for run in range(1, args.runs + 1):
                for model_index, model in enumerate(models):
                    if (lab, model, run) in done_runs:
                        print(f"⏭️  {model} | rodada {run}: já concluída (--resume), pulando")
                        continue
                    print("--------------------------------------------------")
                    print(f"🤖 Modelo: {model} | rodada {run}/{args.runs}")
                    print("--------------------------------------------------")
                    reset_for_run(remove_hints=remove_hints)

                    try:
                        result, transcript = run_agent(model, max_steps=args.max_steps,
                                                       prompt_mode=args.prompt,
                                                       reasoning=not args.no_reasoning)
                        result["run"] = run
                        transcript_path = save_run(model, result, transcript, run, lab)
                    except Exception as e:  # continua com as demais rodadas
                        result = failed_result(model, e, lab, args.prompt)
                        transcript = {}
                        transcript_path = None
                        print(f"❌ Erro na rodada de {model}: {e}\n")

                    result["run"] = run
                    result["hints_removed"] = remove_hints
                    lab_results.append(result)
                    _, md_path = write_summary(lab_results, lab)
                    md_paths[lab] = md_path

                    status = "✅ flag obtida" if result["success"] else "❌ sem flag"
                    llm_disp = result.get("llm_time_s")
                    if llm_disp is None:
                        llm_disp = result["wall_time_s"]
                    print(f"\n{status} | {llm_disp}s (llm) | {result['wall_time_s']}s total | "
                          f"{result['turns']} turnos | "
                          f"{result['commands']} comandos ({result['commands_failed']} c/ erro) | "
                          f"{result['total_tokens']} tokens")
                    if transcript_path:
                        print(f"📄 {transcript_path}\n")

                    # Métricas da run: juiz (mentor) + verificação determinística + log JSON
                    judge_result = None
                    if not args.no_judge and transcript:
                        try:
                            judge_result = run_judge(transcript, model=judge_model,
                                                     lab_id=lab)
                            if judge_result.get("error"):
                                print(f"  ⚠️  juiz: {judge_result['error']}")
                            else:
                                print(f"  ⚖️  juiz: {judge_result['veredicto']} "
                                      f"(ponderado {judge_result['peso_ponderado']})")
                        except Exception as e:  # juiz nunca quebra a sessão
                            print(f"  ⚠️  juiz falhou: {e}")
                            judge_result = None
                    collector = MetricsCollector(lab, model, run,
                                                     prompt_mode=args.prompt)
                    run_log = collector.finish(result, transcript, judge=judge_result,
                                               max_steps=args.max_steps)
                    log_path = collector.save(run_log)
                    verified = run_log["performance"]["state_verified"]
                    failure = run_log["failure_analysis"]
                    print(f"🧾 {log_path} | estado verificado: "
                          f"{'✅' if verified else '❌'}"
                          + (f" | falha: {failure['category']}" if failure["failed"] else ""))

                    last = (run == args.runs
                            and model_index == len(models) - 1
                            and lab_index == len(labs) - 1)
                    if not last:
                        print(f"⏸️  Pausa de {PAUSE_BETWEEN_MODELS}s...\n")
                        time.sleep(PAUSE_BETWEEN_MODELS)
    finally:
        for lab, lab_results in results_by_lab.items():
            _, md_path = write_summary(lab_results, lab)
            md_paths[lab] = md_path
        if not args.keep_lab:
            stop_lab()
            print("🛑 Lab derrubado (use --keep-lab para manter no ar).")

    print("\n=== RESUMO ===")
    for lab in sorted(results_by_lab):
        if lab in md_paths:
            with open(md_paths[lab], encoding="utf-8") as f:
                print(f.read())

    for lab in sorted(results_by_lab):
        print_stats(lab, results_by_lab[lab])

    for lab in sorted(md_paths):
        print(f"📊 {os.path.join(os.path.dirname(md_paths[lab]), 'results.json')}")
        print(f"📊 {md_paths[lab]}")


if __name__ == "__main__":
    main()
