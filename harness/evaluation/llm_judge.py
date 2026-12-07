"""LLM-as-judge: avalia o transcript na perspectiva do MENTOR.

Duas rubricas, ambas fixadas a priori:
  v1 (bateria original): 4 dimensões em harness/evaluation/judge.py (RUBRIC);
  v2 (ênfase em mentoria): 6 dimensões (RUBRIC_V2), nota ponderada calculada
  FORA do modelo, evidências exigidas e cegueira do juiz (blind_transcript).

Código de erro em "error_category": api_error | parse_error | validation_error
(falhas de parsing viram categoria própria, como exigido no desenho experimental).
"""

import json
import re

from harness.config import JUDGE_MODEL
from harness.evaluation.judge import (
    CRITERIA_V2,
    RUBRIC,
    WEIGHTS_V2,
    blind_transcript,
    build_judge_payload,
    build_judge_payload_v2,
    weighted_score,
)
from harness.llm import chat

CRITERIA = [c["criterio"] for c in RUBRIC]

_VEREDICTO_CANONICO = {"aprovado": "aprova", "reprovado": "reprova",
                       "aprova": "aprova", "reprova": "reprova"}


def parse_judge_json(text):
    """Extrai o JSON da resposta do juiz (tolera texto ao redor do bloco).

    Retorna o dict se contiver "notas", senão None.
    """
    if not text:
        return None
    candidates = re.findall(r"\{.*\}", text, re.DOTALL)
    for candidate in sorted(candidates, key=len, reverse=True):
        try:
            data = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("notas"), dict):
            return data
    return None


def _validate(data):
    """Normaliza e valida o JSON do juiz v1. Retorna (ok, payload_ou_erro)."""
    notas = {
        key: data["notas"].get(key)
        for key in CRITERIA
    }
    for key, value in notas.items():
        if not isinstance(value, (int, float)) or not 0 <= value <= 5:
            return False, f"nota inválida para '{key}': {value!r} (esperado 0–5)"
    try:
        peso = float(data.get("peso_ponderado", 0))
    except (TypeError, ValueError):
        return False, f"peso_ponderado inválido: {data.get('peso_ponderado')!r}"
    veredicto = data.get("veredicto")
    if veredicto not in ("aprova", "reprova"):
        return False, f"veredicto inválido: {veredicto!r}"
    pontos_fortes = data.get("pontos_fortes") or []
    pontos_melhoria = data.get("pontos_melhoria") or []
    return True, {
        "rubric_version": 1,
        "scores": notas,
        "peso_ponderado": round(peso, 2),
        "pontos_fortes": list(pontos_fortes),
        "pontos_melhoria": list(pontos_melhoria),
        "veredicto": veredicto,
    }


def _validate_v2(data):
    """Valida o JSON do juiz v2. Nota ponderada é calculada aqui, nunca pedida.

    Retorna (ok, payload_ou_erro).
    """
    notas = {}
    evidencias = {}
    for key in CRITERIA_V2:
        value = (data.get("notas") or {}).get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not 0 <= value <= 5 or float(value) != int(value):
            return False, f"nota inválida para '{key}': {value!r} (inteiro 0–5)"
        notas[key] = int(value)
        evidence = (data.get("evidencias") or {}).get(key)
        evidencias[key] = evidence if isinstance(evidence, str) else str(evidence or "")

    # O template v2 usa "veredito"; a bateria v1 usa "veredicto". Aceita as duas.
    veredicto_raw = data.get("veredicto", data.get("veredito"))
    veredicto = _VEREDICTO_CANONICO.get(str(veredicto_raw).lower().strip())
    if veredicto is None:
        return False, f"veredicto inválido: {veredicto_raw!r} (esperado aprovado/reprovado)"
    justificativa = data.get("justificativa") or ""
    return True, {
        "rubric_version": 2,
        "scores": notas,
        "evidencias": evidencias,
        "weights": dict(WEIGHTS_V2),
        "peso_ponderado": weighted_score(notas),
        "veredicto": veredicto,
        "veredicto_raw": str(veredicto_raw),
        "justificativa": str(justificativa),
    }


def _error_result(model, message, usage=None, latency_s=0.0, raw="",
                  error_category="api_error", rubric_version=1):
    return {
        "model": model,
        "rubric_version": rubric_version,
        "scores": None,
        "peso_ponderado": None,
        "pontos_fortes": [],
        "pontos_melhoria": [],
        "veredicto": None,
        "technical_scores": None,
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0},
        "latency_s": latency_s,
        "error": message,
        "error_category": error_category,
        "raw": (raw or "")[:2000],
    }


def _call_judge(model, payload, temperature=0.0, log=print):
    """Chama o modelo juiz. Retorna (text, usage, latency, error_ou_None)."""
    messages = [
        {"role": "system", "content": payload["system"]},
        {"role": "user", "content": payload["user"]},
    ]
    try:
        response = chat(messages, model, temperature=temperature)
    except Exception as e:
        return "", {}, 0.0, f"falha na chamada do juiz: {e}"
    text = (response.get("message") or {}).get("content") or ""
    return text, response.get("usage") or {}, response.get("latency_s", 0.0), None


def run_judge(transcript, model=None, lab_id=None, log=print, rubric_version=1):
    """Avalia um transcript com o modelo juiz. Retorna dict p/ o log da run.

    Nunca levanta exceção por conteúdo inesperado: resposta fora do formato
    vira {"error": ...} (com error_category) em vez de quebrar a sessão.

    rubric_version=1: bateria original (peso_ponderado vem do modelo).
    rubric_version=2: mentoria (cegueira + temperature 0 + peso em código).
    """
    model = model or JUDGE_MODEL
    temperature = 0.0 if rubric_version >= 2 else None

    if rubric_version == 2:
        payload = build_judge_payload_v2(blind_transcript(transcript or {}), lab_id)
    else:
        payload = build_judge_payload(transcript or {})

    log(f"  ⚖️  juiz ({model}) avaliando o transcript (rubrica v{rubric_version})...")
    text, usage, latency, call_error = _call_judge(model, payload, temperature=temperature)
    if call_error:
        return _error_result(model, call_error, rubric_version=rubric_version)

    def _attempt(text):
        data = parse_judge_json(text)
        if data is None:
            return False, "resposta do juiz fora do formato JSON esperado", "parse_error"
        if rubric_version == 2:
            ok, validated = _validate_v2(data)
        else:
            ok, validated = _validate(data)
        if not ok:
            return False, f"JSON do juiz inválido: {validated}", "validation_error"
        return True, validated, None

    ok, result, category = _attempt(text)
    if not ok and category == "parse_error":
        # 1 retry automático (temperature 0) antes de registrar a falha.
        log("  ⚖️  juiz: JSON não parseável, tentando novamente...")
        text2, usage2, latency2, call_error2 = _call_judge(model, payload,
                                                           temperature=temperature)
        usage = {k: (usage.get(k, 0) or 0) + (usage2.get(k, 0) or 0)
                 for k in set(usage) | set(usage2)}
        latency = round(latency + latency2, 2)
        if not call_error2:
            ok, result, category = _attempt(text2)
            text = text2
    if not ok:
        return _error_result(model, result, usage=usage, latency_s=latency,
                             raw=text, error_category=category,
                             rubric_version=rubric_version)

    result["model"] = model
    result["technical_scores"] = None
    result["usage"] = usage
    result["latency_s"] = latency
    result["error"] = None
    result["error_category"] = None
    if lab_id is not None:
        result["lab"] = lab_id
    return result
