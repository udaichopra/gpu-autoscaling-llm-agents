"""
Steps 6-8: the LLM decision agent.

For every pool and test hour t, the agent is asked (through a local Ollama
model) how many GPUs to run. It's shown only what would be known at hour t-h:
the demand forecast turned into GPUs, an uncertainty range in GPUs, the GPUs
needed in the last 3 known hours and its own previous decision.

Two versions:
  nolearn   fixed uncertainty range, no memory              (llm_agent)
  learning  adaptive (conformal) range, plus memory of its
            last 5 known outcomes and short "lessons" it
            wrote itself after mistakes                     (llm_agent_learning)

Safety check on every reply: parse the JSON, cast gpus to int and clip it to
[1, pool max]. An invalid reply is retried up to 2 times; after that the agent
falls back to the conformal upper bound and the row is marked fallback=1.

Run from the project root (Ollama server must be running):
    python scripts/agent.py --mode nolearn --lead 1
    python scripts/agent.py --mode learning --lead 2
    python scripts/agent.py --mode nolearn --lead 1 --pools 986b967e_4d23f9cb --hours 5 --log results/agent_log_check.csv

Outputs:
    results/agent_log_<...>.csv           one row per decision with every input and the reply
    results/agent_reflections_<...>.csv   lessons written by the learning agent
    results/agent_config.json             model name, digest and options used
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lets us import src/

import httpx
import ollama
import pandas as pd

from src.common import ROOT, check_lead_time, gpus_from_demand, load_config, load_pools, set_seed, test_hours

SYSTEM_MESSAGE = (
    "You decide how many GPUs to keep running for one GPU pool that serves an AI model, one hour at a time. "
    "Too few GPUs causes slow responses (SLA violations), which is 5 times worse than one idle GPU. "
    "Too many wastes money. Use the forecast and its uncertainty range to choose a sensible safety margin. "
    'Reply ONLY with JSON: {"gpus": <integer>, "reason": "<one short sentence>"}.'
)

RETRY_MESSAGE = (
    'That reply was not valid. Reply ONLY with JSON like {"gpus": <integer>, "reason": "<one short sentence>"}.'
)

REFLECTION_SYSTEM = (
    "You review your own past decisions about how many GPUs to run for one GPU pool. "
    "Too few GPUs is 5 times worse than one idle GPU. Answer in one sentence of at most 40 words."
)

DEFAULT_LOGS = {
    ("nolearn", 1): "results/agent_log_nolearn.csv",
    ("learning", 1): "results/agent_log_learning.csv",
    ("learning", 2): "results/agent_log_learning_lead2.csv",
    ("learning", 3): "results/agent_log_learning_lead3.csv",
}


# ---------- talking to the model ----------

def ask(client, cfg, messages, as_json=True, num_predict=None):
    a = cfg["agent"]
    options = {"temperature": a["temperature"], "seed": a["seed"], "num_predict": num_predict or a["num_predict"]}
    started = time.time()
    reply = client.chat(model=a["model"], messages=messages, format="json" if as_json else "", options=options)
    return reply["message"]["content"], time.time() - started


def parse_reply(text):
    """Return (gpus, reason) or None if the reply can't be used."""
    try:
        data = json.loads(text)
        value = data["gpus"]
        if isinstance(value, bool):
            return None
        gpus = int(float(value))
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
    reason = data.get("reason", "")
    return gpus, str(reason) if reason is not None else ""


def decide(client, cfg, user_message, pool_max, fallback_gpus):
    """Ask, check, retry up to max_retries times, else fall back."""
    messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": user_message}]
    invalid, seconds = 0, 0.0
    for _ in range(cfg["agent"]["max_retries"] + 1):
        text, took = ask(client, cfg, messages)
        seconds += took
        parsed = parse_reply(text)
        if parsed is not None:
            gpus, reason = parsed
            clipped = min(max(gpus, cfg["min_gpus"]), pool_max)
            return {"gpus": clipped, "llm_gpus": gpus, "reason": reason, "raw_reply": text,
                    "invalid_replies": invalid, "fallback": 0, "clipped": int(clipped != gpus), "seconds": seconds}
        invalid += 1
        messages += [{"role": "assistant", "content": text}, {"role": "user", "content": RETRY_MESSAGE}]

    return {"gpus": fallback_gpus, "llm_gpus": None, "reason": "", "raw_reply": text,
            "invalid_replies": invalid, "fallback": 1, "clipped": 0, "seconds": seconds}


def reflect(client, cfg, chosen, needed):
    gap = abs(needed - chosen)
    kind = "short" if chosen < needed else "idle"
    question = (
        f"Last time in this pool you chose {chosen} GPUs and {needed} were needed ({kind} by {gap}). "
        "In one sentence, what should you do differently next time?"
    )
    messages = [{"role": "system", "content": REFLECTION_SYSTEM}, {"role": "user", "content": question}]
    text, took = ask(client, cfg, messages, as_json=False, num_predict=cfg["learning"]["reflection_num_predict"])
    # Bound the lesson length no matter what the model writes
    words = " ".join(text.split()).split(" ")
    return " ".join(words[:cfg["learning"]["reflection_max_words"]]), question, took


# ---------- building the prompt ----------

def outcome_label(chosen, needed, idle_threshold):
    """Same rule decides the memory label and whether to reflect."""
    if chosen < needed:
        return f"short by {needed - chosen}", True
    if chosen - needed > idle_threshold * needed:
        return f"idle by {chosen - needed}", True
    return "about right", False


def user_message(x, memory=None, lessons=None):
    lines = [
        f"- Pool: {x['pool']} (traffic pattern: {x['pattern']})",
        f"- Deciding for hour of day {x['hour_of_day']}, {x['lead']} hour(s) ahead",
        f"- Forecast GPUs needed: {x['forecast_gpus']}",
        f"- Uncertainty range in GPUs: {x['range_low']} to {x['range_high']}",
        f"- GPUs actually needed in the last 3 known hours: {x['needed_1']}, {x['needed_2']}, {x['needed_3']}",
        f"- Your previous decision: {x['previous_decision']}",
        f"- Allowed range: 1 to {x['pool_max']}",
    ]
    if memory is not None:
        lines.append("Recent results in this pool:")
        lines += [f"- {m}" for m in memory] or ["- none yet"]
        lines.append("Lessons from past mistakes:")
        lines += [f"- {l}" for l in lessons] or ["- none yet"]
    return "\n".join(lines)


# ---------- one pool ----------

def run_pool(client, cfg, pools, ranges, pool, lead, mode, hours, reflections):
    learning = mode == "learning"
    lc = cfg["learning"]
    pmax = cfg["pools"][pool]["max_gpus"]
    p = pools[pools["pool"] == pool].set_index("hour")
    capacity = p["capacity"].iloc[0]
    r = ranges[(ranges["pool"] == pool) & (ranges["lead"] == lead)].set_index("target_hour")
    low_col, high_col = ("adaptive_lower", "adaptive_upper") if learning else ("fixed_lower", "fixed_upper")

    decisions = {}         # target hour -> GPUs chosen
    outcomes = []          # (target hour, chosen, needed) once the actual is known
    lessons = []           # (target hour it is about, text)
    rows = []

    for t in hours:
        decided_at = t - lead

        # Outcomes become known at hour s; only those with s <= t - h exist at decision time
        if learning:
            revealed = {o[0] for o in outcomes}
            for s in sorted(decisions):
                if s <= decided_at and s not in revealed:
                    needed_s = int(p.at[s, "gpus_needed"])
                    outcomes.append((s, decisions[s], needed_s))
                    _, mistake = outcome_label(decisions[s], needed_s, lc["reflection_idle_threshold"])
                    if mistake:
                        text, question, took = reflect(client, cfg, decisions[s], needed_s)
                        lessons.append((s, text))
                        reflections.append({"pool": pool, "lead": lead, "about_target": s, "made_at_hour": decided_at,
                                            "chosen": decisions[s], "needed": needed_s, "question": question,
                                            "lesson": text, "seconds": took})
            lessons = lessons[-lc["max_lessons"]:]

        known = [decided_at - 2, decided_at - 1, decided_at]
        check_lead_time(t, lead, max(known), "needed history")
        previous = decisions.get(t - 1, "none")
        if t - 1 in decisions:
            check_lead_time(t, lead, t - 1 - lead, "previous decision")

        x = {
            "pool": pool, "target_hour": t, "lead": lead, "mode": mode,
            "pattern": cfg["pools"][pool]["pattern"], "hour_of_day": t % 24,
            "forecast_gpus": int(gpus_from_demand(r.at[t, "forecast_demand"], capacity, pmax)),
            "range_type": "adaptive" if learning else "fixed",
            "range_low": int(gpus_from_demand(r.at[t, low_col], capacity, pmax)),
            "range_high": int(gpus_from_demand(r.at[t, high_col], capacity, pmax)),
            "latest_known_hour": decided_at,
            "needed_1": int(p.at[known[0], "gpus_needed"]),
            "needed_2": int(p.at[known[1], "gpus_needed"]),
            "needed_3": int(p.at[known[2], "gpus_needed"]),
            "previous_decision": previous, "pool_max": pmax,
            "fallback_gpus": int(gpus_from_demand(r.at[t, "adaptive_upper"], capacity, pmax)),
        }

        memory, lesson_texts = None, None
        if learning:
            recent = outcomes[-lc["memory_size"]:]
            lesson_list = [l for l in lessons if l[0] <= decided_at]
            if recent:
                check_lead_time(t, lead, max(o[0] for o in recent), "memory")
            if lesson_list:
                check_lead_time(t, lead, max(l[0] for l in lesson_list), "lessons")
            memory = [
                f"hour of day {s % 24}: you chose {c} GPUs, {n} were needed, "
                f"{outcome_label(c, n, lc['reflection_idle_threshold'])[0]}"
                for s, c, n in recent
            ]
            lesson_texts = [text for _, text in lesson_list]
            x["memory"] = " | ".join(memory)
            x["lessons"] = " | ".join(lesson_texts)

        prompt = user_message(x, memory, lesson_texts)
        result = decide(client, cfg, prompt, pmax, x["fallback_gpus"])
        decisions[t] = result["gpus"]
        rows.append({**x, "model": cfg["agent"]["model"], "prompt": prompt, **result})
    return rows


# ---------- run bookkeeping ----------

def record_model(client, cfg):
    """Write the model name, digest and options to results/agent_config.json."""
    model = cfg["agent"]["model"]
    listed = {m["model"]: m for m in client.list()["models"]}
    if model not in listed:
        sys.exit(f"{model} is not pulled yet: run  ollama pull {model}")
    digest = listed[model]["digest"]
    version = httpx.get("http://127.0.0.1:11434/api/version").json()["version"]

    out = ROOT / "results/agent_config.json"
    if out.exists():
        old = json.loads(out.read_text())
        if old["model"] == model and old["digest"] != digest:
            sys.exit(f"model digest changed since the last run ({old['digest']} -> {digest}); results would not be comparable")
    info = {
        "model": model, "digest": digest, "ollama_version": version,
        "options": {k: cfg["agent"][k] for k in ["temperature", "seed", "num_predict"]},
        "format": "json", "reflection_num_predict": cfg["learning"]["reflection_num_predict"],
    }
    out.write_text(json.dumps(info, indent=2) + "\n")
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["nolearn", "learning"], required=True)
    parser.add_argument("--lead", type=int, default=1)
    parser.add_argument("--pools", nargs="+", help="default: all five pools")
    parser.add_argument("--hours", type=int, help="only the first N test hours")
    parser.add_argument("--log", help="where to save the decision log")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    log_path = ROOT / (args.log or DEFAULT_LOGS[(args.mode, args.lead)])
    pool_list = args.pools or sorted(cfg["pools"])
    hours = test_hours(cfg)[: args.hours] if args.hours else test_hours(cfg)

    client = ollama.Client()
    try:
        info = record_model(client, cfg)
    except (httpx.ConnectError, ConnectionError):
        sys.exit("Can't reach the Ollama server. Start it with:  ollama serve")
    print(f"model {info['model']} digest {info['digest'][:12]}, mode {args.mode}, lead {args.lead}, "
          f"{len(pool_list)} pool(s) x {len(hours)} hours")

    # One untimed call loads the model into memory so the timings are fair
    ask(client, cfg, [{"role": "user", "content": 'Reply with {"ok": true}'}])

    pools = load_pools(cfg)
    ranges = pd.read_csv(ROOT / "data/processed/ranges.csv")
    rows, reflections = [], []
    started = time.time()
    for pool in pool_list:
        rows += run_pool(client, cfg, pools, ranges, pool, args.lead, args.mode, hours, reflections)
        pd.DataFrame(rows).to_csv(log_path, index=False)  # saved after each pool in case a run stops
        done = len(rows)
        total = len(pool_list) * len(hours)
        elapsed = time.time() - started
        print(f"  {pool}: done ({done}/{total}), {elapsed / 60:.1f} min so far, "
              f"about {elapsed / done * (total - done) / 60:.1f} min left")

    log = pd.DataFrame(rows)
    if reflections:
        refl_path = log_path.with_name(log_path.name.replace("agent_log", "agent_reflections"))
        pd.DataFrame(reflections).to_csv(refl_path, index=False)
        print(f"Saved {refl_path.relative_to(ROOT)} ({len(reflections)} lessons)")
    minutes = (time.time() - started) / 60
    print(f"Saved {log_path.relative_to(ROOT)}: {len(log)} decisions, "
          f"{int(log['fallback'].sum())} fallbacks, {int(log['invalid_replies'].sum())} invalid replies, "
          f"average {log['seconds'].mean():.2f} s per decision, total {minutes:.1f} min")

    # Keep one wall-clock time per log file for the summary
    times_path = ROOT / "results/agent_run_times.csv"
    times = pd.read_csv(times_path) if times_path.exists() else pd.DataFrame()
    if len(times):
        times = times[times["log"] != str(log_path.relative_to(ROOT))]
    new = pd.DataFrame([{"log": str(log_path.relative_to(ROOT)), "mode": args.mode, "lead": args.lead,
                         "decisions": len(log), "reflections": len(reflections),
                         "wall_minutes": round(minutes, 2), "model": info["model"]}])
    pd.concat([times, new], ignore_index=True).to_csv(times_path, index=False)


if __name__ == "__main__":
    main()
