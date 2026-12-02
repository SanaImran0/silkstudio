"""
Rewrite a prompt you typed so it suits the chosen image model.

A cheap text model (through OpenRouter) turns your rough request into one clear
prompt. The result is shown to you, saved next to the image, and sent to the image
model in place of your original wording.

    PROMPT_REFINER_MODEL   default refiner (default google/gemini-2.5-flash-lite)

The rewrite uses roughly a thousand tokens, so it costs a tiny fraction of the image.
"""

import os
import re
import time

import requests

from generate_face import API_URL, OPENROUTER_API_KEY

DEFAULT_REFINER = os.environ.get("PROMPT_REFINER_MODEL", "google/gemini-2.5-flash-lite")
# Small, low-priced instruction-following models. Only those OpenRouter lists right now are offered.
CANDIDATES = (
    "google/gemini-2.5-flash-lite",
    "google/gemma-3-27b-it",
    "openai/gpt-5-nano",
    "openai/gpt-4.1-nano",
    "google/gemini-2.5-flash",
)
MAX_PROMPT_CHARS = 1500
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._:-]*$")
_REF = re.compile(r"reference\s*#?\s*(\d+)", re.I)
_cache: dict = {"at": 0.0, "models": [], "source": ""}


def _models_url() -> str:
    return API_URL.rsplit("/chat/completions", 1)[0] + "/models"


def refiner_models(refresh: bool = False) -> tuple[list[dict], str]:
    """The shortlist with live per-million-token prices. Falls back to the default model alone."""
    now = time.time()
    if not refresh and _cache["models"] and now - _cache["at"] < 600:
        return _cache["models"], _cache["source"]
    try:
        response = requests.get(_models_url(), timeout=20)
        response.raise_for_status()
        by_id = {m.get("id"): m for m in response.json().get("data", [])}
        models = []
        for model_id in CANDIDATES:
            item = by_id.get(model_id)
            if not item or "text" not in ((item.get("architecture") or {}).get("output_modalities") or ["text"]):
                continue
            pricing = item.get("pricing") or {}
            try:
                cost_in, cost_out = float(pricing["prompt"]) * 1e6, float(pricing["completion"]) * 1e6
            except (KeyError, TypeError, ValueError):
                cost_in = cost_out = None
            models.append({"id": model_id, "name": item.get("name") or model_id,
                           "input_per_m": cost_in, "output_per_m": cost_out})
        if not models:
            raise ValueError("none of the shortlisted models are listed")
        models.sort(key=lambda m: (m["id"] != DEFAULT_REFINER, (m["input_per_m"] or 1e9) + (m["output_per_m"] or 1e9)))
        _cache.update({"at": now, "models": models, "source": "openrouter"})
    except Exception as exc:
        print(f"Could not load the refiner model list: {exc}", flush=True)
        fallback = [{"id": DEFAULT_REFINER, "name": DEFAULT_REFINER, "input_per_m": None, "output_per_m": None}]
        _cache.update({"at": now - 540, "models": fallback, "source": "fallback"})
    return _cache["models"], _cache["source"]


def default_refiner() -> str:
    models, _ = refiner_models()
    return DEFAULT_REFINER if any(m["id"] == DEFAULT_REFINER for m in models) else models[0]["id"]


_RULES = """You are a prompt engineer for photorealistic fashion-model photography. Rewrite the user's request as ONE prompt for the image model named in the message. Reply with the final prompt only: no quotes, no labels, no explanation, no markdown.

How to rewrite:
- Keep every instruction, fact and constraint the user gave. Do not invent new subjects, outfits, places or people.
- Turn vague wishes into specific visual terms. If the user asks for realism, "not AI-looking", better skin, colour or lighting, name the concrete things a real photograph shows. Pick the fitting terms from the vocabulary below and use only the few that matter.
- If the user refers to her saved details ("saved details", "metadata", "as saved", "all her features"), or the request would clash without them, write the relevant saved details into the prompt as concrete visual terms: skin tone and undertone, eye colour, hair colour and style, apparent age, build, expression, facial structure. Describe them in words, never as field names. Where the user's request changes one of them, the request wins.
- Write natural descriptive sentences, not a keyword dump. Order: the main request first, then face and skin, hair, pose and setting, then light, camera and colour.
- About 80 to 150 words. Precise terms only. No filler such as "stunning", "masterpiece" or "ultra detailed".
- State what you want. Use at most one short "no ..." clause, for example "no airbrushing or plastic skin".
- The subject is an adult woman who works as a professional fashion model. Never make her look like a child. Never name or describe a real person: if the user names one, drop the name and keep only the general qualities they asked for.

Vocabulary to draw from (use what fits, do not list it all):
- Skin: visible pores, fine vellus hair along the jaw and temples, subtle uneven pigmentation, faint redness at the nose and cheeks, soft shadow under the eyes, natural satin sheen with small specular highlights, healthy subsurface warmth, fine surface texture.
- Colour: true-to-life colour, neutral white balance, warm golden undertone, natural variation in skin hue, gentle contrast, mild film grain, no heavy colour grade.
- Hair: individual strands, a few fine flyaways, natural shine, soft root volume, a realistic parting.
- Eyes: a clear catchlight, visible iris detail, defined natural lashes.
- Camera and light: 85mm portrait lens, f/2.8, shallow depth of field, sharp focus on the eyes, a large softbox slightly above and to one side with gentle fill, natural light falloff, full-frame sensor look.
- Expression: a relaxed, confident gaze, composed and lively, a hint of a smile at one corner of the mouth."""

_KINDS = {
    "face_edit": (
        "This is a change to an existing casting photograph of the same woman. Write clear instructions: first what changes, in "
        "precise terms, then that everything else stays the same unless her saved details say otherwise. The user may mention "
        "'reference 1', 'reference 2' and so on. These point to separate written feature notes, not photos. Keep those phrases "
        "exactly as the user wrote them."
    ),
    "custom": (
        "This is a new photograph of the same woman. Her face and full-length look are supplied as reference images, so refer "
        "to her as 'the same woman'. Describe the scene: what she wears and does, where, the camera framing and the light. "
        "Describe her face, hair or skin only if the user asked for that or referred to her saved details."
    ),
}


def _family_note(image_model: str) -> str:
    name = image_model.lower()
    if "seedream" in name:
        return ("Target model: ByteDance Seedream. It understands natural language well and does better with concise, "
                "precise prompts than long ones. Words placed earlier carry more weight.")
    if "gemini" in name:
        return "Target model: a Google Gemini image model. It follows descriptive scene sentences and photographic terms well."
    return "Target model: a general text-to-image model."


def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text).strip()
    text = re.sub(r"^(refined\s+)?prompt\s*:\s*", "", text, flags=re.I)
    text = text.strip("\"'\u201c\u201d ")
    return re.sub(r"\s*\n+\s*", " ", text).strip()


def _keep_references(original: str, refined: str) -> str:
    """If the rewrite dropped a 'reference N' instruction, put the user's own sentence back."""
    have = {n for n in _REF.findall(refined)}
    missing = {n for n in _REF.findall(original)} - have
    if not missing:
        return refined
    sentences = re.split(r"(?<=[.!?])\s+|\n+", original)
    restored = [s.strip() for s in sentences if {n for n in _REF.findall(s)} & missing]
    return (refined + " " + " ".join(restored)).strip() if restored else refined


def refine_prompt(prompt: str, kind: str, image_model: str, context: str = "", refiner_model: str | None = None) -> dict:
    """Returns {"text", "model", "cost", "original"}. Raises ValueError or RuntimeError."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise ValueError("Write a prompt first.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"Keep the prompt under {MAX_PROMPT_CHARS} characters.")
    if kind not in _KINDS:
        raise ValueError("Unknown prompt type.")
    model = (refiner_model or default_refiner()).strip()
    if not _MODEL_ID.match(model):
        raise ValueError("Invalid refiner model.")
    if not OPENROUTER_API_KEY:
        raise RuntimeError("Set OPENROUTER_API_KEY in .env or the environment.")

    system = f"{_RULES}\n\n{_family_note(image_model)}\n\n{_KINDS[kind]}"
    user = f"Image model: {image_model}\n"
    if context:
        user += f"\nSaved details of this character (use them as the rules say):\n{context}\n"
    user += f"\nUser's request:\n{prompt}"
    body: dict = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": 0.3,
        "max_tokens": 900,
        "usage": {"include": True},
    }
    if "gpt-5" in model:
        body["reasoning"] = {"effort": "minimal"}  # a rewrite needs no hidden thinking tokens

    try:
        response = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"},
            json=body,
            timeout=90,
        )
    except requests.RequestException as exc:
        raise RuntimeError(f"Prompt refiner network error: {exc}") from exc
    if not response.ok:
        raise RuntimeError(f"Prompt refiner returned {response.status_code}: {response.text[:600]}")
    try:
        payload = response.json()
        text = payload["choices"][0]["message"]["content"]
        if isinstance(text, list):
            text = "".join(part.get("text", "") for part in text if isinstance(part, dict))
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise RuntimeError("Prompt refiner gave no text.") from exc
    text = _clean(text or "")
    if len(text) < 8:
        raise RuntimeError("Prompt refiner gave an empty answer.")
    if re.match(r"^(i can('|\u2019)?t|i cannot|i'm sorry|sorry|as an ai)", text, re.I):
        raise RuntimeError("Prompt refiner declined: " + text[:200])
    if len(text) > MAX_PROMPT_CHARS:
        text = text[:MAX_PROMPT_CHARS].rsplit(" ", 1)[0]
    if kind == "face_edit":
        text = _keep_references(prompt, text)

    cost = (payload.get("usage") or {}).get("cost")
    if cost is None:  # fall back to tokens x the listed price
        usage = payload.get("usage") or {}
        info = next((m for m in refiner_models()[0] if m["id"] == model), None)
        if info and info["input_per_m"] is not None and usage.get("prompt_tokens") is not None:
            cost = (usage["prompt_tokens"] * info["input_per_m"] + (usage.get("completion_tokens") or 0) * info["output_per_m"]) / 1e6
    return {"text": text, "model": model, "cost": cost, "original": prompt}