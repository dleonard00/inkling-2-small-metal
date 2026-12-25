#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for inkling2-http.
Called ONCE per HTTP request before prefill (0% CPU & 0 GIL during decode / SSE streaming).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
from collections import OrderedDict
import hashlib
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TURN_BOUNDARY = "<|end_message|>"
TURN_BOUNDARY_LEN = len(TURN_BOUNDARY)


def _canonicalize_messages(messages):
    out = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        nm = dict(m)
        if nm.get("content") is None:
            nm["content"] = ""
        tcs = nm.get("tool_calls")
        if isinstance(tcs, list):
            new_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                ntc = dict(tc)
                fn = ntc.get("function")
                if isinstance(fn, dict):
                    nfn = dict(fn)
                    args = nfn.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            nfn["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                nfn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                            except Exception:
                                nfn["arguments"] = {"raw": args}
                    elif args is None:
                        nfn["arguments"] = {}
                    elif not isinstance(args, dict):
                        nfn["arguments"] = {"value": args}
                    ntc["function"] = nfn
                new_tcs.append(ntc)
            nm["tool_calls"] = new_tcs
        out.append(nm)
    return out


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache: OrderedDict[str, list[int]] = OrderedDict()
    pref_cache: OrderedDict[str, list[int]] = OrderedDict()
    msg_cache: OrderedDict[str, list[int]] = OrderedDict()
    full_tok_sum = 0
    pref_tok_sum = 0
    msg_tok_sum = 0
    last_long_render_sig = ""
    last_long_render_ids: list[int] = []
    last_long_msg_sig = ""
    last_long_msg_ids: list[int] = []
    last_rendered_str = ""
    last_rendered_ids: list[int] = []
    last_rendered_offsets: list[tuple[int, int]] = []
    MAX_CACHE = 64
    MAX_LRU_ENTRY_TOKS = 32768
    MAX_CACHE_TOKENS = 262144
    MAX_OFFSETS_CHARS = 262144

    def _lru_put(cache: OrderedDict[str, list[int]], tok_sum: int, key: str, ids: list[int]) -> int:
        if len(ids) > MAX_LRU_ENTRY_TOKS:
            return tok_sum
        old = cache.pop(key, None)
        if old is not None:
            tok_sum -= len(old)
        cache[key] = ids
        tok_sum += len(ids)
        while len(cache) > MAX_CACHE or (tok_sum > MAX_CACHE_TOKENS and len(cache) > 1):
            _, ev = cache.popitem(last=False)
            tok_sum -= len(ev)
        return tok_sum

    def encode_cached(rendered: str) -> list[int]:
        nonlocal full_tok_sum, pref_tok_sum, last_long_render_sig, last_long_render_ids
        nonlocal last_rendered_str, last_rendered_ids, last_rendered_offsets
        if len(rendered) > MAX_OFFSETS_CHARS:
            sig = hashlib.sha256(rendered.encode("utf-8")).hexdigest()
            if sig == last_long_render_sig:
                return last_long_render_ids
            ids = tok.encode(rendered, add_special_tokens=False)
            last_long_render_sig = sig
            last_long_render_ids = ids
            return ids
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit
        ids = None
        if len(rendered) >= 1024:
            last_b = rendered.rfind(TURN_BOUNDARY)
            prev_b = rendered.rfind(TURN_BOUNDARY, 0, last_b) if last_b > 0 else -1
            if prev_b > 0:
                sp = prev_b + TURN_BOUNDARY_LEN
                prefix_str = rendered[:sp]
                p_ids = pref_cache.get(prefix_str)
                if p_ids is not None:
                    pref_cache.move_to_end(prefix_str)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
                else:
                    p_ids = tok.encode(prefix_str, add_special_tokens=False)
                    t_ids = tok.encode(rendered[sp:], add_special_tokens=False)
                    pref_tok_sum = _lru_put(pref_cache, pref_tok_sum, prefix_str, p_ids)
                    ids = p_ids + t_ids
            # Offset-mapped 36x LCP fallback for long prompts without a cached turn boundary
            if ids is None and len(last_rendered_str) >= 1024 and last_rendered_offsets:
                lim = min(len(rendered), len(last_rendered_str))
                lo, hi = 0, lim
                while lo < hi:
                    mid = (lo + hi + 1) >> 1
                    if rendered[:mid] == last_rendered_str[:mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                if lo >= 1024:
                    # Find last token strictly before LCP char offset lo (leave 2-tok BPE merge safety margin)
                    k_idx = 0
                    t_lo, t_hi = 0, len(last_rendered_offsets)
                    while t_lo < t_hi:
                        tm = (t_lo + t_hi) >> 1
                        if last_rendered_offsets[tm][1] <= lo:
                            t_lo = tm + 1
                        else:
                            t_hi = tm
                    k_idx = max(0, t_lo - 2)
                    if k_idx >= 256:
                        char_cut = last_rendered_offsets[k_idx - 1][1]
                        ids = last_rendered_ids[:k_idx] + tok.encode(rendered[char_cut:], add_special_tokens=False)
        if ids is None:
            if 1024 <= len(rendered) <= MAX_OFFSETS_CHARS and getattr(tok, "is_fast", False):
                enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
                ids = enc["input_ids"]
                last_rendered_str = rendered
                last_rendered_ids = ids
                last_rendered_offsets = enc["offset_mapping"]
            else:
                ids = tok.encode(rendered, add_special_tokens=False)
        full_tok_sum = _lru_put(full_cache, full_tok_sum, rendered, ids)
        return ids

    def get_msg_cache_key(endpoint: str, msgs, eff, tools) -> str:
        return json.dumps([endpoint, msgs, eff, tools], separators=(",", ":"), sort_keys=True)

    sys.stdout.write("READY\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "ids": ids,
                    "stream": bool(body.get("stream", False)),
                    "include_usage": include_usage,
                    "max_tokens": int(body.get("max_tokens") or 1024),
                    "temperature": float(body.get("temperature", 0.0) or 0.0),
                    "top_p": float(body.get("top_p", 1.0) or 1.0),
                    "top_k": int(body.get("top_k", 0) or 0),
                    "seed": body.get("seed"),
                    "stop": stop,
                    "model": body.get("model") or "",
                }
                sys.stdout.write(json.dumps(out) + "\n")
                sys.stdout.flush()
                continue

            if endpoint == "anthropic":
                msgs = []
                sys_prompt = body.get("system")
                if isinstance(sys_prompt, str) and sys_prompt:
                    msgs.append({"role": "system", "content": sys_prompt})
                elif isinstance(sys_prompt, list):
                    stxt = "".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                    if stxt:
                        msgs.append({"role": "system", "content": stxt})
                for m in body.get("messages", []):
                    c = m.get("content", "")
                    if isinstance(c, list):
                        c = "".join(
                            p.get("text", "")
                            for p in c
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    msgs.append({"role": m.get("role", "user"), "content": c})
                thinking = body.get("thinking")
                eff = "high" if (isinstance(thinking, dict) and thinking.get("type") == "enabled") else "none"
                tools = None
                if body.get("tools"):
                    tools = []
                    for t in body["tools"]:
                        if "function" in t:
                            tools.append(t)
                        else:
                            tools.append({
                                "type": "function",
                                "function": {
                                    "name": t.get("name", ""),
                                    "description": t.get("description", ""),
                                    "parameters": t.get("input_schema", {}),
                                },
                            })
                mkey = get_msg_cache_key("anthropic", msgs, eff, tools)
                if len(mkey) > MAX_OFFSETS_CHARS:
                    msig = hashlib.sha256(mkey.encode("utf-8")).hexdigest()
                    if msig == last_long_msg_sig:
                        ids = last_long_msg_ids
                    else:
                        kwargs = {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": eff}
                        if tools:
                            kwargs["tools"] = tools
                        rendered = tok.apply_chat_template(msgs, **kwargs)
                        ids = encode_cached(rendered)
                        last_long_msg_sig = msig
                        last_long_msg_ids = ids
                else:
                    ids = msg_cache.get(mkey)
                    if ids is not None:
                        msg_cache.move_to_end(mkey)
                    else:
                        kwargs = {"tokenize": False, "add_generation_prompt": True, "reasoning_effort": eff}
                        if tools:
                            kwargs["tools"] = tools
                        rendered = tok.apply_chat_template(msgs, **kwargs)
                        ids = encode_cached(rendered)
                        msg_tok_sum = _lru_put(msg_cache, msg_tok_sum, mkey, ids)
                stop = body.get("stop_sequences") or []
                if isinstance(stop, str):
                    stop = [stop]
            else:
                messages = _canonicalize_messages(body.get("messages", []))
                if not messages:
                    raise ValueError("messages required")
                ctk = body.get("chat_template_kwargs") or {}
                eff = body.get("reasoning_effort", ctk.get("reasoning_effort", "high"))
                if body.get("enable_thinking") is False or ctk.get("enable_thinking") is False:
                    eff = "none"
                elif isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "disabled":
                    eff = "none"
                tools = body.get("tools")
                mkey = get_msg_cache_key("openai", messages, eff, tools)
                if len(mkey) > MAX_OFFSETS_CHARS:
                    msig = hashlib.sha256(mkey.encode("utf-8")).hexdigest()
                    if msig == last_long_msg_sig:
                        ids = last_long_msg_ids
                    else:
                        kwargs = {"tokenize": False, "add_generation_prompt": True}
                        if eff is not None:
                            kwargs["reasoning_effort"] = eff
                        if tools:
                            kwargs["tools"] = tools
                        rendered = tok.apply_chat_template(messages, **kwargs)
                        ids = encode_cached(rendered)
                        last_long_msg_sig = msig
                        last_long_msg_ids = ids
                else:
                    ids = msg_cache.get(mkey)
                    if ids is not None:
                        msg_cache.move_to_end(mkey)
                    else:
                        kwargs = {"tokenize": False, "add_generation_prompt": True}
                        if eff is not None:
                            kwargs["reasoning_effort"] = eff
                        if tools:
                            kwargs["tools"] = tools
                        rendered = tok.apply_chat_template(messages, **kwargs)
                        ids = encode_cached(rendered)
                        msg_tok_sum = _lru_put(msg_cache, msg_tok_sum, mkey, ids)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]

            out = {
                "ids": ids,
                "stream": bool(body.get("stream", False)),
                "include_usage": include_usage,
                "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                "temperature": float(body.get("temperature", 0.0) or 0.0),
                "top_p": float(body.get("top_p", 1.0) or 1.0),
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
