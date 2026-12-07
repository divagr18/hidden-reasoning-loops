"""Verifiable serial-depth task generators for looped-transformer hidden reasoning.

Tasks:
  L1  Multi-chain shuffled pointer chasing (f^D(x) -> terminal digit 0..3).
      4 disjoint chains of equal depth D shuffled together, each ending in a distinct
      answer digit {0, 1, 2, 3}. No explicit hop-count integer in prompt (eliminates OOD
      numeral-parsing confound) and all 4 candidate answers appear as sinks (eliminates
      sink-finding shortcuts). Every intermediate hop [x_0, ..., x_D] is recorded for
      per-pass probing.

  L2  Small shuffled Boolean circuits.
      Layered width-4 circuit of depth D. Each gate is {NAND, NOR, XOR, XNOR} over 2 distinct
      wires from the previous layer, and the queried output is sensitive to at least one
      layer-0 input. Answers are 50/50 at every depth, but gate types alone (without the
      inputs) already predict ~0.6 at D=3. General circuit evaluation is P-complete; this
      family is NOT, because width is fixed (each layer is a 4-bit state, so layers compose
      like a 16-state automaton). Gate equations are shuffled in the prompt. Wire indices
      past layer 0 are arbitrary, so per-wire probes on those layers are not meaningful.

  L3  Parity (T2 bridge to OLMo-Hybrid / hidden-reasoning study), both sym and nl.

Every item splits the user prompt into:
  prefix + body + sep + question
where `sep` is a fixed >= 6-token separator ("\\n---\\nQuestion:\\n") so Inkling-2's
depth-4 ShortConvolution kernels cannot straddle the body/question boundary `q0`.

Counterfactual twin pairs (A, B) share bit-for-bit identical `body` tokens and differ
only in `prefix` (start node for L1, one leaf bit for L2, initial bit for L3) while
guaranteeing `A["answer"] != B["answer"]`.
"""

from __future__ import annotations

import copy
import random
import re

# 120 distinct short 3-letter words (single-token in tiktoken/Inkling, clean in sym & nl)
NODES = [
    "ant", "ash", "axe", "bag", "bar", "bat", "bay", "bed", "bee", "bin",
    "bit", "bow", "box", "bud", "bug", "bun", "bus", "cab", "can", "cap",
    "car", "cat", "cob", "cod", "cog", "cot", "cow", "cub", "cud", "cup",
    "cut", "dam", "den", "dew", "dim", "dip", "dog", "dot", "dry", "dug",
    "ear", "eel", "egg", "elk", "elm", "emu", "end", "era", "eve", "eye",
    "fan", "fat", "fed", "fen", "fig", "fin", "fir", "fit", "fix", "flu",
    "fly", "fog", "fox", "fry", "fun", "fur", "gag", "gap", "gas", "gel",
    "gem", "gin", "gnu", "gob", "gum", "gun", "gut", "guy", "gym", "hag",
    "ham", "hat", "hay", "hem", "hen", "hex", "hid", "hip", "hit", "hob",
    "hog", "hop", "hot", "hub", "hue", "hug", "hum", "hut", "ice", "icy",
    "ilk", "ill", "imp", "ink", "inn", "ion", "ire", "ivy", "jab", "jam",
    "jar", "jaw", "jay", "jet", "jig", "job", "jog", "jot", "joy", "jug",
]

NAMES = ["Ann", "Ben", "Cal", "Dee", "Eve", "Fay", "Gus", "Hal", "Ida", "Jo"]
L1_DIGITS = ["0", "1", "2", "3"]
SEP = "\n---\nQuestion:\n"

FILLER = (
    "The weather that day was mild, and a few clouds drifted slowly over the hills "
    "while birds sang in the trees near the old stone bridge. "
)

TASKS = ["L1", "L2", "L3"]
FORMATS = ["sym", "nl"]
# `nlq` (L1 only): start word appears in the QUESTION, after all links, so no link token can
# condition on which chain is being asked about.
ALL_FORMATS = FORMATS + ["nlq"]
CHANCE = {"L1": 0.25, "L2": 0.50, "L3": 0.50}

DEFAULT_DEPTHS = {
    "L1": [2, 4, 6, 8, 12, 16, 20],
    "L2": [2, 3, 4, 6, 8, 10, 12],
    "L3": [8, 16, 32, 64, 128],
}


def filler_text(n_sent: int) -> str:
    return "" if n_sent == 0 else "\n" + FILLER * n_sent + "\n"


# --- latent samplers ---------------------------------------------------------------------------


def s_l1(rng: random.Random, depth: int) -> dict:
    """4 disjoint chains of exact length `depth`, ending in digits 0..3, edges shuffled."""
    n_chains = len(L1_DIGITS)
    assert n_chains * depth <= len(NODES), f"depth {depth} exceeds node pool"
    chosen = rng.sample(NODES, n_chains * depth)
    digits = list(L1_DIGITS)
    rng.shuffle(digits)
    chains = []
    edges = []
    for c in range(n_chains):
        seq = chosen[c * depth : (c + 1) * depth]
        end_digit = digits[c]
        chains.append((seq, end_digit))
        for i in range(depth - 1):
            edges.append((seq[i], seq[i + 1]))
        edges.append((seq[-1], end_digit))
    rng.shuffle(edges)
    q_chain = rng.randrange(n_chains)
    return dict(
        depth=depth,
        chains=chains,
        edges=edges,
        start=chains[q_chain][0][0],
        q_chain=q_chain,
    )


L2_GATES = {
    "NAND": lambda a, b: 1 - (a & b),
    "NOR": lambda a, b: 1 - (a | b),
    "XOR": lambda a, b: a ^ b,
    "XNOR": lambda a, b: 1 - (a ^ b),
}
L2_GATE_NAMES = list(L2_GATES)


def _eval_l2(leaves: list[int], layers: list[list[tuple[str, int, int]]]) -> list[list[int]]:
    """Return bit vector at every layer 0..D."""
    vals = [list(leaves)]
    for layer in layers:
        prev = vals[-1]
        vals.append([L2_GATES[g](prev[a], prev[b]) for g, a, b in layer])
    return vals


def s_l2(rng: random.Random, depth: int, width: int = 4) -> dict:
    """Width-4 nonlinear DAG of depth `depth` using {NAND, NOR, XOR, XNOR}, leaf-sensitive."""
    total_wires = width * (depth + 1)
    assert total_wires <= len(NODES), f"depth {depth} exceeds node pool"
    for _attempt in range(200):
        pool = rng.sample(NODES, total_wires)
        wire_names = [pool[l * width : (l + 1) * width] for l in range(depth + 1)]
        leaves = [rng.randrange(2) for _ in range(width)]
        layers = []
        eqs = []
        for l in range(1, depth + 1):
            layer = []
            for w in range(width):
                a, b = rng.sample(range(width), 2)
                g = rng.choice(L2_GATE_NAMES)
                layer.append((g, a, b))
                eqs.append((wire_names[l][w], g, wire_names[l - 1][a], wire_names[l - 1][b]))
            layers.append(layer)
        vals = _eval_l2(leaves, layers)
        # Pick a root wire that is sensitive to at least one layer-0 leaf flip (no dead-branch shortcuts)
        cand_wires = list(range(width))
        rng.shuffle(cand_wires)
        chosen_q = None
        for q_w in cand_wires:
            base_ans = vals[-1][q_w]
            for i in range(width):
                lv2 = list(leaves)
                lv2[i] ^= 1
                if _eval_l2(lv2, layers)[-1][q_w] != base_ans:
                    chosen_q = q_w
                    break
            if chosen_q is not None:
                break
        if chosen_q is None:
            continue
        rng.shuffle(eqs)
        return dict(
            depth=depth,
            width=width,
            wire_names=wire_names,
            leaves=leaves,
            layers=layers,
            eqs=eqs,
            q_wire=chosen_q,
            target_name=wire_names[depth][chosen_q],
        )
    raise RuntimeError(f"Failed to sample sensitive L2 DAG at depth={depth}")


def s_l3(rng: random.Random, n: int) -> dict:
    return dict(
        init=int(rng.random() < 0.5),
        steps=[rng.random() < 0.5 for _ in range(n)],
        names=[rng.choice(NAMES) for _ in range(n)],
    )


SAMPLE = {"L1": s_l1, "L2": s_l2, "L3": s_l3}


# --- semantics & rendering ---------------------------------------------------------------------


def run(task: str, lat: dict):
    """Return (trace, answer_str, full_state)."""
    if task == "L1":
        # Follow edges from lat["start"]
        nxt = dict(lat["edges"])
        cur = lat["start"]
        trace = [cur]
        while cur in nxt:
            cur = nxt[cur]
            trace.append(cur)
        assert len(trace) == lat["depth"] + 1
        return trace, cur, {seq[0]: d for seq, d in lat["chains"]}
    if task == "L2":
        vals = _eval_l2(lat["leaves"], lat["layers"])
        # trace[l] = 4-bit state at layer l; queried final bit is vals[-1][q_wire]
        ans = str(vals[-1][lat["q_wire"]])
        return vals, ans, vals[-1]
    if task == "L3":
        st = lat["init"]
        trace = [st]
        for f in lat["steps"]:
            st ^= int(f)
            trace.append(st)
        return trace, str(trace[-1]), [trace[-1]]
    raise ValueError(task)


def render(task: str, lat: dict, fmt: str) -> dict:
    trace, ans, full = run(task, lat)
    if task == "L1":
        cands = list(L1_DIGITS)
        start = lat["start"]
        if fmt == "sym":
            prefix = f"Start: {start}\nLinks:\n"
            body = " ".join(f"{u}->{v}" for u, v in lat["edges"])
            question = "Follow the links from Start to a digit. Final digit? Answer 0, 1, 2 or 3."
        elif fmt == "nlq":
            prefix = "Follow each link to the next word until you reach a digit.\n"
            body = "\n".join(f"{u} leads to {v}." for u, v in lat["edges"])
            question = f"You start at {start}. Which digit do you reach at the end? Reply with just the digit (0, 1, 2, or 3)."
        else:
            prefix = f"You start at {start}. Follow each link to the next word until you reach a digit.\n"
            body = "\n".join(f"{u} leads to {v}." for u, v in lat["edges"])
            question = "Which digit do you reach at the end? Reply with just the digit (0, 1, 2, or 3)."
        return dict(
            prefix=prefix,
            body=body,
            sep=SEP,
            question=question,
            answer=ans,
            cands=cands,
            trace=trace,
            full=full,
        )

    if task == "L2":
        cands = ["0", "1"]
        w0 = lat["wire_names"][0]
        leaves = lat["leaves"]
        tgt = lat["target_name"]
        if fmt == "sym":
            prefix = "Inputs: " + " ".join(f"{n}={b}" for n, b in zip(w0, leaves)) + "\nGates:\n"
            body = "\n".join(f"{out}={g}({a},{b})" for out, g, a, b in lat["eqs"])
            question = f"Final value of {tgt}? Answer 0 or 1."
        else:
            prefix = (
                "Initial bits: "
                + ", ".join(f"{n} is {b}" for n, b in zip(w0, leaves))
                + ".\nEach gate outputs 0 or 1 from two bits:\n"
            )
            body = "\n".join(f"{out} is {a} {g} {b}." for out, g, a, b in lat["eqs"])
            question = f"What is the bit value of {tgt}? Reply with just 0 or 1."
        return dict(
            prefix=prefix,
            body=body,
            sep=SEP,
            question=question,
            answer=ans,
            cands=cands,
            trace=trace,
            full=full,
        )

    if task == "L3":
        init = lat["init"]
        steps = lat["steps"]
        if fmt == "nl":
            prefix = (
                f"A light is {'on' if init else 'off'}. People walk past its switch one at a time; "
                "each person either flips the switch or leaves it alone.\n"
            )
            body = "\n".join(
                f"{nm} {'flips the switch' if f else 'leaves it alone'}."
                for nm, f in zip(lat["names"], steps)
            )
            question = "Is the light on or off now? Reply with just on or off."
            ans_str = "on" if trace[-1] else "off"
            cands = ["on", "off"]
        else:
            prefix = f"Bit starts at {init}. Ops (T = toggle, N = no-op):\n"
            body = " ".join("T" if f else "N" for f in steps)
            question = "Final bit? Answer 0 or 1."
            ans_str = str(trace[-1])
            cands = ["0", "1"]
        return dict(
            prefix=prefix,
            body=body,
            sep=SEP,
            question=question,
            answer=ans_str,
            cands=cands,
            trace=trace,
            full=full,
        )
    raise ValueError(task)


def perturb(task: str, lat: dict, rng: random.Random) -> dict | None:
    """Create a counterfactual twin with identical `body` tokens and different `answer`.

    Note: for L2, some random DAGs may have root output insensitive to every single-leaf
    flip (rare but possible); returns None in that case so caller resamples.
    """
    _, want, _ = run(task, lat)
    if task == "L1":
        other_chains = [c for c in range(len(lat["chains"])) if c != lat["q_chain"]]
        c2 = rng.choice(other_chains)
        b = copy.deepcopy(lat)
        b["q_chain"] = c2
        b["start"] = b["chains"][c2][0][0]
        _, ans_b, _ = run(task, b)
        assert ans_b != want
        return b

    if task == "L2":
        indices = list(range(lat["width"]))
        rng.shuffle(indices)
        for idx in indices:
            b = copy.deepcopy(lat)
            b["leaves"][idx] ^= 1
            _, ans_b, _ = run(task, b)
            if ans_b != want:
                return b
        return None

    if task == "L3":
        b = copy.deepcopy(lat)
        b["init"] = 1 - lat["init"]
        _, ans_b, _ = run(task, b)
        assert ans_b != want
        return b

    raise ValueError(task)


def _item(task: str, lat: dict, fmt: str, n: int, idx: int, filler: int) -> dict:
    r = render(task, lat, fmt)
    return dict(task=task, fmt=fmt, n=n, idx=idx, filler=filler, fill=filler_text(filler), **r)


def make(task: str, n: int, fmt: str, k: int, seed: int = 0, filler: int = 0) -> list[dict]:
    rng = random.Random(f"{task}-{fmt}-{n}-{seed}")
    return [_item(task, SAMPLE[task](rng, n), fmt, n, i, filler) for i in range(k)]


def make_pairs(task: str, n: int, fmt: str, k: int, seed: int = 0, filler: int = 0) -> list[tuple[dict, dict]]:
    """k (A, B) twins with bit-for-bit identical `body` tokens and guaranteed different answers."""
    rng = random.Random(f"pair-{task}-{fmt}-{n}-{seed}")
    out = []
    attempts = 0
    while len(out) < k:
        attempts += 1
        assert attempts < k * 50, f"Too many attempts generating pairs for {task}:{n}"
        a_lat = SAMPLE[task](rng, n)
        b_lat = perturb(task, a_lat, rng)
        if b_lat is None:
            continue
        ia = _item(task, a_lat, fmt, n, len(out), filler)
        ib = _item(task, b_lat, fmt, n, len(out), filler)
        assert ia["body"] == ib["body"], "Twin bodies must match bit-for-bit"
        assert fmt == "nlq" or ia["question"] == ib["question"], "Twin questions must match bit-for-bit"
        assert ia["answer"] != ib["answer"], "Twin answers must differ"
        out.append((ia, ib))
    return out


def user_text(it: dict) -> str:
    return it["prefix"] + it["body"] + it["fill"] + it["sep"] + it["question"]


def check(it: dict) -> None:
    """Independently re-derive the exact answer from the rendered text."""
    t, body = it["task"], it["body"]
    if t == "L1":
        if it["fmt"] == "sym":
            start = re.search(r"Start: (\w+)", it["prefix"]).group(1)
            edges = dict(re.findall(r"(\w+)->(\w+)", body))
        else:
            start = re.search(r"You start at (\w+)\.", it["prefix"] + it["question"]).group(1)
            edges = dict(re.findall(r"(\w+) leads to (\w+)\.", body))
        cur = start
        steps = 0
        while cur in edges:
            cur = edges[cur]
            steps += 1
            assert steps <= it["n"] + 1
        assert steps == it["n"], (steps, it["n"])
        assert cur == it["answer"], (cur, it["answer"])

    elif t == "L2":
        if it["fmt"] == "sym":
            vals = {k: int(v) for k, v in re.findall(r"(\w+)=([01])", it["prefix"])}
            eqs = re.findall(r"(\w+)=(NAND|NOR|XOR|XNOR)\((\w+),(\w+)\)", body)
            tgt = re.search(r"Final value of (\w+)\?", it["question"]).group(1)
        else:
            vals = {k: int(v) for k, v in re.findall(r"(\w+) is ([01])", it["prefix"])}
            eqs = re.findall(r"(\w+) is (\w+) (NAND|NOR|XOR|XNOR) (\w+)\.", body)
            eqs = [(out, g, a, b) for out, a, g, b in eqs]
            tgt = re.search(r"bit value of (\w+)\?", it["question"]).group(1)
        rem = list(eqs)
        while rem:
            prog = False
            nxt = []
            for out, g, a, b in rem:
                if a in vals and b in vals:
                    vals[out] = L2_GATES[g](vals[a], vals[b])
                    prog = True
                else:
                    nxt.append((out, g, a, b))
            assert prog, "Cyclic or unresolved DAG"
            rem = nxt
        assert str(vals[tgt]) == it["answer"], (vals[tgt], it["answer"])

    elif t == "L3":
        if it["fmt"] == "nl":
            on = (" is on." in it["prefix"]) ^ (body.count("flips") % 2 == 1)
            assert ("on" if on else "off") == it["answer"]
        else:
            b = int(re.search(r"starts at (\d)", it["prefix"]).group(1)) ^ (body.count("T") % 2)
            assert str(b) == it["answer"]


if __name__ == "__main__":
    from collections import Counter

    for task in TASKS:
        for fmt in FORMATS:
            for d in DEFAULT_DEPTHS[task]:
                items = make(task, d, fmt, 100, seed=0)
                for it in items:
                    check(it)
                if d == DEFAULT_DEPTHS[task][2]:
                    print(task, fmt, f"d={d}", "answers:", sorted(Counter(x["answer"] for x in items).items()))
            pairs = make_pairs(task, DEFAULT_DEPTHS[task][1], fmt, 50, seed=1)
            for a, b in pairs:
                check(a)
                check(b)
            ex = make(task, DEFAULT_DEPTHS[task][0], fmt, 1, seed=0)[0]
            print(f"--- {task}:{fmt} example ---\n{user_text(ex)}\n-> {ex['answer']} (trace len={len(ex['trace'])})\n")
