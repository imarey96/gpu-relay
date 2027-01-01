"""Turns a prompt into an ordered plan of model calls and runs it."""
import base64
import json
import time
from graphlib import CycleError, TopologicalSorter

from . import gpu as runtime
from .store import Store

MAX_STEPS = 8
PURPOSES = {
    "text": "general writing, reasoning, summarising, and writing image prompts",
    "code": "writing, fixing or explaining code",
    "vision": "looking at images and answering in text; needs at least one image input",
    "image": "drawing one new image from text; cannot take image inputs",
}


class PlanError(Exception):
    pass


PLANNER_PROMPT = """You plan pipelines of AI models. Split the user's request into the fewest steps that fully answer it.
You only plan: never answer the request yourself.

Purposes:
{purposes}

Rules:
- Step ids are s1, s2, ... A step produces one output: an image for purpose "image", text for all others.
- "inputs" lists every output the step needs: ids of other steps, or names of existing session items (a1, a2, ...).
- A step sees only the user's request, its own instruction and its inputs. It cannot see anything else.
- An "image" step that has text inputs draws exactly that text, so the step feeding it must output only a short visual description. With no inputs it draws its instruction, which must then be a visual description.
- To examine, describe or check an image, use a "vision" step with that image as input.
- Most requests need one step. Add steps only when a different purpose is needed.

Existing session items:
{items}"""


def plan_schema(purposes: list[str]) -> dict:
    return {
        "type": "object", "additionalProperties": False, "required": ["steps"],
        "properties": {"steps": {
            "type": "array", "minItems": 1, "maxItems": MAX_STEPS,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["id", "purpose", "instruction", "inputs"],
                "properties": {
                    "id": {"type": "string", "pattern": "^s[1-9]$"},
                    "purpose": {"enum": purposes},
                    "instruction": {"type": "string", "minLength": 1},
                    "inputs": {"type": "array", "maxItems": 8, "items": {"type": "string", "pattern": "^[as][0-9]{1,4}$"}},
                }}}}}


def order_plan(steps: list[dict], artifact_kinds: dict[str, str], purposes: list[str]) -> list[dict]:
    """Check the model's plan and return its steps in dependency order."""
    if not 1 <= len(steps) <= MAX_STEPS:
        raise PlanError(f"a plan needs 1 to {MAX_STEPS} steps")
    by_id = {s["id"]: s for s in steps}
    if len(by_id) != len(steps):
        raise PlanError("step ids must be unique")
    for s in steps:
        if s["purpose"] not in purposes:
            raise PlanError(f"{s['id']}: unknown purpose {s['purpose']}")
    kinds = artifact_kinds | {i: "image" if s["purpose"] == "image" else "text" for i, s in by_id.items()}
    for s in steps:
        for i in s["inputs"]:
            if i not in kinds:
                raise PlanError(f"{s['id']}: input {i} does not exist")
        has_image = any(kinds[i] == "image" for i in s["inputs"])
        if s["purpose"] == "vision" and not has_image:
            raise PlanError(f"{s['id']}: a vision step needs an image input")
        if s["purpose"] != "vision" and has_image:
            raise PlanError(f"{s['id']}: a {s['purpose']} step cannot take an image input; describe it with a vision step first")
    try:
        order = TopologicalSorter({s["id"]: [i for i in s["inputs"] if i in by_id] for s in steps}).static_order()
        return [by_id[i] for i in order]
    except CycleError as e:
        raise PlanError("steps depend on each other in a circle") from e


def make_plan(prompt: str, artifacts: list[dict], purposes: list[str]) -> list[dict]:
    # shortcut: only the 30 newest items are offered to the planner, add search or summaries for longer sessions
    items = "\n".join(
        f"- {a['name']} ({a['kind']}): {a['description'][:200]}" + (f" | starts: {a['text'][:200]!r}" if a["text"] else "")
        for a in artifacts[-30:]) or "none"
    messages = [
        {"role": "system", "content": PLANNER_PROMPT.format(
            purposes="\n".join(f"- {p}: {PURPOSES[p]}" for p in purposes), items=items)},
        {"role": "user", "content": prompt},
    ]
    kinds = {a["name"]: a["kind"] for a in artifacts}
    for attempt in range(2):
        reply, _ = runtime.chat(messages, plan_schema(purposes))
        try:
            return order_plan(json.loads(reply)["steps"], kinds, purposes)
        except (PlanError, ValueError) as e:
            if attempt:
                raise PlanError(f"could not plan this request: {e}") from e
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"That plan is invalid: {e}. Return a corrected plan."}]


def run_step(store: Store, sid: str, prompt: str, step: dict, inputs: list[dict],
             feeds_image: bool) -> tuple[str | bytes, bool]:
    texts = [a for a in inputs if a["kind"] == "text"]
    if step["purpose"] == "image":
        return runtime.generate_image("\n".join(a["text"] for a in texts) or step["instruction"]), False
    body = f"Overall user request, for context:\n{prompt}\n\n"
    body += "".join(f"Input {a['name']} ({a['description'][:200]}):\n{a['text']}\n\n" for a in texts)
    body += f"Do only this task and output only its result:\n{step['instruction']}"
    if feeds_image:
        body += "\n\nAn image model will draw your output. Write one visual description of at most 45 words and nothing else."
    content = [{"type": "text", "text": body}]
    for a in inputs:
        if a["kind"] == "image":
            data = base64.b64encode(store.image_path(sid, a["name"]).read_bytes()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}})
    return runtime.chat([{"role": "user", "content": content if len(content) > 1 else body}])


def run(store: Store, gpu: runtime.Gpu, sid: str, prompt: str, images: list[bytes]) -> dict:
    """Run one request. Callers hold the pipeline lock."""
    run_id = store.new_run(sid, prompt)
    try:
        for i, data in enumerate(images, 1):
            store.add_artifact(sid, run_id, f"image {i} uploaded by the user with the request: {prompt}", data)
        purposes = [p for p in PURPOSES if any(p in m["rank"] for m in gpu.registry.values())]
        t0 = time.monotonic()
        planner = gpu.ensure("text")
        t1 = time.monotonic()
        plan = make_plan(prompt, store.artifacts(sid), purposes)
        store.set_plan(run_id, json.dumps(plan))
        report = [{"id": "plan", "model": planner, "swap_s": round(t1 - t0, 1), "run_s": round(time.monotonic() - t1, 1)}]

        # SDXL ignores everything after 77 tokens, so text written for it has to be short.
        image_inputs = {i for s in plan if s["purpose"] == "image" for i in s["inputs"]}
        done: dict[str, dict] = {}
        for step in plan:
            t0 = time.monotonic()
            model = gpu.ensure(step["purpose"])
            t1 = time.monotonic()
            inputs = [done.get(i) or store.artifact(sid, i) for i in step["inputs"]]
            content, truncated = run_step(store, sid, prompt, step, inputs, step["id"] in image_inputs)
            done[step["id"]] = store.add_artifact(sid, run_id, step["instruction"], content)
            report.append({**step, "model": model, "output": done[step["id"]]["name"], "truncated": truncated,
                           "swap_s": round(t1 - t0, 1), "run_s": round(time.monotonic() - t1, 1)})
    except Exception as e:
        store.finish_run(run_id, str(e) or type(e).__name__)
        raise
    store.finish_run(run_id)
    used = {i for s in plan for i in s["inputs"]}
    return {"session_id": sid, "run_id": run_id, "steps": report,
            "outputs": [view(a) for i, a in done.items() if i not in used]}


def view(a: dict) -> dict:
    out = {"name": a["name"], "kind": a["kind"], "description": a["description"]}
    if a["kind"] == "image":
        return out | {"url": f"/sessions/{a['session_id']}/images/{a['name']}"}
    return out | {"text": a["text"]}
