#!/usr/bin/env python3
"""
molnft_rpc_statbench.py
=======================
Statistically rigorous benchmark of MolNFT structure retrieval across GenesisL1
RPC endpoints, over a size-stratified set of molecules.

Latency measured = FETCH BY NFTID: the on-chain read only, assuming you already
hold the token id (a local PDBID->NFTID index). For each (endpoint, molecule):

    getCombinedData(token) -> base64-decode -> gunzip -> BCIF bytes

Per endpoint it computes central tendency (mean / median / trimmed / geomean),
dispersion (SD, CV%, IQR, MAD, full percentile ladder), shape (skew, kurtosis,
p99/p50 tail), 95% CIs (t on the mean, bootstrap on the median), and reliability
(success rate + error breakdown).

Across the RPC endpoints (same protocol, paired on molecules): Kruskal-Wallis
omnibus on size-normalised latencies, pairwise Mann-Whitney U + Cliff's delta,
per-molecule median ratios with bootstrap CI + Wilcoxon, a relative-latency index,
and OLS scaling of latency on payload size.

RCSB's BinaryCIF CDN is included as a baseline (HTTP GET of the full .bcif) and,
crucially, as a first-class MolNFT-vs-RCSB head-to-head: per RPC vs RCSB, paired
on the same molecules, with ratio + CI, win rate, MW/Wilcoxon, Cliff's delta, and
a per-tier breakdown. Both retrieve the identical BCIF, so it is a fair
end-to-end "time to obtain the structure" comparison.

Endpoints (default): balancer, remote direct node, and a LOCAL node so the whole
test can run on the box that hosts your node.

Requires: Python 3.9+, web3, numpy, scipy   ->   pip install web3 numpy scipy

Examples:
  python molnft_rpc_statbench.py --iterations 30 --json rpc_stats.json
  python molnft_rpc_statbench.py --pairs "100D:1,101D:2" --no-rcsb          # offline-ish, local index
  python molnft_rpc_statbench.py --rpcs "local=http://localhost:8545"        # only the local node
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import random
import sys
import time
from datetime import datetime, timezone

try:
    import numpy as np
    from scipy import stats as sps
except ImportError:
    sys.exit("Needs numpy and scipy.  Install:  pip install numpy scipy")
try:
    from web3 import Web3
    import requests
except ImportError:
    sys.exit("Needs web3 (brings requests).  Install:  pip install web3")

now = time.perf_counter
UA = "molnft-rpc-statbench/1.1"

CONTRACT_DEFAULT = "0xd58B01f6C18086e5202cdC5D7Ad3E41790360102"
GLAST_URL_DEFAULT = "https://api.molnft.org"
FILE_FIELD = 10

# RPC endpoints under test (same protocol -> statistically comparable):
#   balancer           -> the public load balancer
#   remote-node-direct -> a specific remote node, bypassing the balancer
#   localhost          -> your local node's EVM JSON-RPC (run the test on that box)
DEFAULT_RPCS = [
    ("balancer",           "https://rpc.genesisl1.org"),
    ("remote-node-direct", "https://rpca.genesisl1.org"),
    ("localhost",          "http://localhost:8545"),
]
RCSB_URL = "https://models.rcsb.org/{id_lower}.bcif"

# Size-stratified default set: small + medium + LARGE (no giant capsids/ribosomes).
# IDs resolve to tokens via GLAST; unminted ones are skipped. Sizes are MEASURED,
# so the tiers below come from the data. Override with --structures / --pairs.
DEFAULT_STRUCTS = [
    "100D", "101D", "1CRN",          # small (DNA / crambin)
    "4HHB", "102M", "1AKE",          # medium (haemoglobin / myoglobin / adenylate kinase)
    "1AON", "1FNT",                  # large (GroEL-GroES / 20S proteasome)
]

ABI = [
 {"inputs": [{"name": "p", "type": "uint256"}], "name": "getCombinedData",
  "outputs": [{"name": "", "type": "string"}], "stateMutability": "view", "type": "function"},
 {"inputs": [{"name": "t", "type": "uint256"}], "name": "getMetadata",
  "outputs": [{"name": n, "type": "string"} for n in
              ("IDCODE", "HEADER", "ACCESSION_DATE", "COMPOUND", "SOURCE", "AUTHOR_LIST",
               "RESOLUTION", "EXPERIMENT_TYPE", "SEQUENCE", "imageBase64", "fileBase64")],
  "stateMutability": "view", "type": "function"},
 {"inputs": [{"name": "p", "type": "uint256"}], "name": "getChildren",
  "outputs": [{"name": "", "type": "uint256[]"}], "stateMutability": "view", "type": "function"},
]

TIERS = ["small", "medium", "large"]


def size_tier(nbytes):
    kb = nbytes / 1024.0
    if kb < 100:
        return "small"
    if kb < 1024:              # < 1 MB
        return "medium"
    return "large"             # >= 1 MB


# --------------------------------------------------------------------------- #
#  Fetching                                                                    #
# --------------------------------------------------------------------------- #
_contracts = {}


def contract_for(url, contract_addr, timeout):
    if url not in _contracts:
        w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": timeout}))
        _contracts[url] = w3.eth.contract(address=Web3.to_checksum_address(contract_addr), abi=ABI)
    return _contracts[url]


def classify_err(msg):
    m = msg.lower()
    if ("exceeding limit" in m) or ("response" in m and "limit" in m) or ("larger than" in m):
        return "cap"
    if "timeout" in m or "timed out" in m:
        return "timeout"
    if "revert" in m:
        return "revert"
    if "connection" in m or "refused" in m or "max retries" in m:
        return "conn"
    return "other"


def fetch_rpc(url, token, contract_addr, method, timeout):
    c = contract_for(url, contract_addr, timeout)
    t0 = now()
    try:
        if method == "own":
            b64 = c.functions.getMetadata(token).call()[FILE_FIELD]
        elif method == "children":
            kids = list(c.functions.getChildren(token).call())
            b64 = "".join(c.functions.getMetadata(k).call()[FILE_FIELD] for k in kids)
        else:
            b64 = c.functions.getCombinedData(token).call()
        raw = base64.b64decode(b64) if b64 else b""
        data = gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw
        ms = (now() - t0) * 1000
        if len(data) == 0:
            return {"ok": False, "ms": ms, "bytes": 0, "wire": len(b64), "errc": "empty"}
        return {"ok": True, "ms": ms, "bytes": len(data), "wire": len(b64), "errc": ""}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "ms": (now() - t0) * 1000, "bytes": 0, "wire": 0,
                "errc": classify_err(repr(e))}


def fetch_http(url_tmpl, idcode, timeout):
    url = url_tmpl.replace("{id_lower}", idcode.lower()).replace("{id}", idcode)
    t0 = now()
    try:
        with requests.get(url, stream=True, timeout=timeout,
                          headers={"User-Agent": UA}, allow_redirects=True) as r:
            nbytes = sum(len(ch) for ch in r.iter_content(65536) if ch)
            ms = (now() - t0) * 1000
            ok = r.status_code == 200 and nbytes > 0
            return {"ok": ok, "ms": ms, "bytes": nbytes, "wire": nbytes,
                    "errc": "" if ok else f"http{r.status_code}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "ms": (now() - t0) * 1000, "bytes": 0, "wire": 0,
                "errc": classify_err(repr(e))}


def resolve_token(glast_url, idcode, token_map, timeout):
    if idcode in token_map:
        return int(token_map[idcode])
    url = glast_url.rstrip("/") + "/api/nft_by_idcode?code=" + idcode
    r = requests.get(url, timeout=timeout, headers={"User-Agent": UA}, allow_redirects=True)
    if r.status_code == 404:
        raise RuntimeError("not in GLAST index")
    r.raise_for_status()
    d = r.json()
    if d.get("NFTID") is None or d.get("status") != "success":
        raise RuntimeError("GLAST resolve failed")
    return int(d["NFTID"])


def _find_items(d):
    if isinstance(d, list):
        return d
    if isinstance(d, dict):
        for k in ("items", "results", "nfts", "data", "molecules", "hits", "rows"):
            if isinstance(d.get(k), list):
                return d[k]
        for v in d.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    return []


def fetch_title(glast_url, idcode, timeout):
    """Human-readable name: MolNFT's own HEADER/COMPOUND via GLAST, then the RCSB
    title, then the idcode."""
    try:
        r = requests.get(glast_url.rstrip("/") + "/api/nfts",
                         params={"query": idcode, "limit": 8}, timeout=timeout,
                         headers={"User-Agent": UA}, allow_redirects=True)
        if r.status_code == 200:
            for it in _find_items(r.json()):
                if str(it.get("IDCODE", it.get("idcode", ""))).upper() == idcode.upper():
                    for key in ("COMPOUND", "HEADER", "compound", "header", "title", "TITLE"):
                        t = it.get(key)
                        if t and str(t).strip():
                            return str(t).strip()[:44]
    except Exception:
        pass
    try:
        r = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{idcode}",
                         timeout=timeout, headers={"User-Agent": UA})
        if r.status_code == 200:
            t = (r.json().get("struct", {}) or {}).get("title")
            if t:
                return str(t).strip()[:44]
    except Exception:
        pass
    return idcode


# --------------------------------------------------------------------------- #
#  Statistics                                                                  #
# --------------------------------------------------------------------------- #
def boot_median_ci(a, B=3000, seed=0):
    a = np.asarray(a, float)
    if len(a) < 2:
        return (float(a[0]), float(a[0])) if len(a) else (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(a, size=(B, len(a)), replace=True), axis=1)
    return (float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5)))


def boot_ratio_ci(pairs, B=5000, seed=1):
    r = np.array([p for p in pairs if p > 0 and np.isfinite(p)], float)
    if len(r) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    gm = np.exp(np.mean(np.log(rng.choice(r, size=(B, len(r)), replace=True)), axis=1))
    return (float(np.percentile(gm, 2.5)), float(np.percentile(gm, 97.5)))


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.sort(np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    lt = np.searchsorted(b, a, side="left").sum()
    gt = (len(b) - np.searchsorted(b, a, side="right")).sum()
    return float((lt - gt) / (len(a) * len(b)))


def describe(x):
    a = np.asarray(x, float)
    n = len(a)
    if n == 0:
        return {"n": 0}
    p = lambda q: float(np.percentile(a, q))
    d = {
        "n": n, "mean": float(a.mean()), "median": p(50),
        "trim_mean10": float(sps.trim_mean(a, 0.1)) if n >= 5 else float(a.mean()),
        "gmean": float(sps.gmean(a)) if (a > 0).all() else float("nan"),
        "sd": float(a.std(ddof=1)) if n > 1 else 0.0,
        "cv": float(a.std(ddof=1) / a.mean() * 100) if n > 1 and a.mean() else 0.0,
        "min": float(a.min()), "p25": p(25), "p75": p(75), "p90": p(90),
        "p95": p(95), "p99": p(99), "max": float(a.max()),
        "iqr": p(75) - p(25),
        "mad": float(sps.median_abs_deviation(a, scale="normal")) if n > 1 else 0.0,
        "skew": float(sps.skew(a)) if n > 2 else float("nan"),
        "kurtosis": float(sps.kurtosis(a)) if n > 3 else float("nan"),
        "tail_p99_p50": (p(99) / p(50)) if p(50) else float("nan"),
    }
    if n > 1:
        se = a.std(ddof=1) / math.sqrt(n)
        tc = float(sps.t.ppf(0.975, n - 1))
        d["ci95_mean"] = (d["mean"] - tc * se, d["mean"] + tc * se)
    else:
        d["ci95_mean"] = (d["mean"], d["mean"])
    d["ci95_median"] = boot_median_ci(a)
    return d


def compare_to_rcsb(rpc_names, rcsb_name, structs, tiers, med_x, norm_x):
    """Per-RPC vs RCSB, paired on molecules."""
    out = []
    if not rcsb_name:
        return out
    for rpc in rpc_names:
        ratios, pa, pb, wins, nmol = [], [], [], 0, 0
        per_tier = {t: [] for t in TIERS}
        for s in structs:
            ma, mb = med_x[rpc][s["idcode"]], med_x[rcsb_name][s["idcode"]]
            if ma and mb and np.isfinite(ma) and np.isfinite(mb):
                ratios.append(ma / mb); pa.append(ma); pb.append(mb); nmol += 1
                wins += 1 if ma < mb else 0
                per_tier[tiers[s["idcode"]]].append(ma / mb)
        gm = float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
        wil = None
        if len(pa) >= 6 and any(x != y for x, y in zip(pa, pb)):
            try:
                wil = float(sps.wilcoxon(pa, pb)[1])
            except Exception:
                wil = None
        mw = None
        if len(norm_x.get(rpc, [])) > 1 and len(norm_x.get(rcsb_name, [])) > 1:
            try:
                mw = float(sps.mannwhitneyu(norm_x[rpc], norm_x[rcsb_name], alternative="two-sided")[1])
            except Exception:
                mw = None
        tratio = {t: (float(np.exp(np.mean(np.log(v)))) if v else float("nan"))
                  for t, v in per_tier.items()}
        out.append({"rpc": rpc, "gm_ratio": gm, "ratio_ci": boot_ratio_ci(ratios),
                    "wilcoxon_p": wil, "mannwhitney_p": mw,
                    "cliffs_delta": cliffs_delta(norm_x.get(rpc, []), norm_x.get(rcsb_name, [])),
                    "win_rate": (wins / nmol) if nmol else float("nan"),
                    "wins": wins, "n_mol": nmol, "tier_ratio": tratio})
    return out


# --------------------------------------------------------------------------- #
#  Collection                                                                  #
# --------------------------------------------------------------------------- #
def collect(cfg, endpoints, structs):
    random.seed(cfg.seed)
    rows = []
    dead = set()   # (ep_name, idcode) that hard-fail (cap/timeout/revert/conn) -> stop retrying

    def one(ep, st):
        if ep["type"] == "http":
            return fetch_http(ep["url"], st["idcode"], cfg.timeout)
        return fetch_rpc(ep["url"], st["token"], cfg.contract, cfg.method, cfg.timeout)

    total = cfg.iterations * len(structs) * len(endpoints)
    done = 0
    for it in range(cfg.iterations):
        for st in structs:
            order = endpoints[:]
            random.shuffle(order)                 # fairness: randomise endpoint order
            for ep in order:
                key = (ep["name"], st["idcode"])
                if key in dead:                   # already failed once; skip re-hitting
                    done += 1
                    continue
                r = one(ep, st)
                r.update({"ep": ep["name"], "idcode": st["idcode"]})
                rows.append(r)
                if not r["ok"] and r["errc"] in ("cap", "timeout", "revert", "conn"):
                    dead.add(key)                 # fail fast on subsequent iterations
                done += 1
            sys.stdout.write(f"  sampling... {done}/{total}\r"); sys.stdout.flush()
    sys.stdout.write(" " * 46 + "\r")
    return rows


# --------------------------------------------------------------------------- #
#  Analysis + reporting                                                        #
# --------------------------------------------------------------------------- #
def f(x, nd=1):
    return " n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{nd}f}"


def hb(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f}{u}"
        n /= 1024


def analyse(cfg, endpoints, structs, rows):
    ep_names = [e["name"] for e in endpoints]
    rpc_names = [e["name"] for e in endpoints if e["type"] == "rpc"]

    ok = lambda ep=None, idc=None: [
        r for r in rows if r["ok"]
        and (ep is None or r["ep"] == ep) and (idc is None or r["idcode"] == idc)]

    # per-structure size (max decompressed bytes across endpoints) + absolute tier
    sizes = {}
    for st in structs:
        b = [r["bytes"] for r in ok(idc=st["idcode"])]
        sizes[st["idcode"]] = float(max(b)) if b else 0.0
    tiers = {st["idcode"]: size_tier(sizes[st["idcode"]]) for st in structs}

    ep_stats = {name: describe([r["ms"] for r in ok(ep=name)]) for name in ep_names}

    reliab = {}
    for name in ep_names:
        rs = [r for r in rows if r["ep"] == name]
        errc = {}
        for r in rs:
            if not r["ok"]:
                errc[r["errc"]] = errc.get(r["errc"], 0) + 1
        reliab[name] = {"n": len(rs), "ok": sum(1 for r in rs if r["ok"]),
                        "success_pct": 100 * sum(1 for r in rs if r["ok"]) / len(rs) if rs else 0.0,
                        "errors": errc}

    med = {name: {st["idcode"]: (float(np.median([r["ms"] for r in ok(ep=name, idc=st["idcode"])]))
                                 if ok(ep=name, idc=st["idcode"]) else float("nan"))
                  for st in structs} for name in ep_names}

    # size-normalised samples: latency / (grand median for that molecule across ALL
    # endpoints). Per-molecule the divisor is identical for both groups compared, so
    # pairwise/omnibus rank tests stay valid and RCSB can participate.
    grand = {}
    for st in structs:
        vals = [r["ms"] for r in rows if r["ok"] and r["idcode"] == st["idcode"]]
        grand[st["idcode"]] = float(np.median(vals)) if vals else float("nan")
    norm = {name: [r["ms"] / grand[r["idcode"]]
                   for r in rows if r["ok"] and r["ep"] == name
                   and grand[r["idcode"]] and np.isfinite(grand[r["idcode"]])]
            for name in ep_names}

    kruskal = None
    groups = [norm[n] for n in rpc_names if len(norm[n]) > 1]
    if len(groups) >= 2 and all(len(g) > 1 for g in groups):
        try:
            H, pk = sps.kruskal(*groups)
            kruskal = {"H": float(H), "p": float(pk)}
        except Exception:
            kruskal = None

    pairwise = []
    for i in range(len(rpc_names)):
        for j in range(i + 1, len(rpc_names)):
            A, B = rpc_names[i], rpc_names[j]
            pairs = [(med[A][s["idcode"]], med[B][s["idcode"]]) for s in structs
                     if med[A][s["idcode"]] and med[B][s["idcode"]]
                     and np.isfinite(med[A][s["idcode"]]) and np.isfinite(med[B][s["idcode"]])]
            ratios = [x / y for x, y in pairs]
            gm = float(np.exp(np.mean(np.log(ratios)))) if ratios else float("nan")
            pa = [x for x, _ in pairs]; pb = [y for _, y in pairs]
            wil = None
            if len(pa) >= 6 and any(x != y for x, y in zip(pa, pb)):
                try:
                    wil = float(sps.wilcoxon(pa, pb)[1])
                except Exception:
                    wil = None
            mw = None
            if len(norm[A]) > 1 and len(norm[B]) > 1:
                try:
                    mw = float(sps.mannwhitneyu(norm[A], norm[B], alternative="two-sided")[1])
                except Exception:
                    mw = None
            pairwise.append({"a": A, "b": B, "gm_ratio": gm, "ratio_ci": boot_ratio_ci(ratios),
                             "wilcoxon_p": wil, "mannwhitney_p": mw,
                             "cliffs_delta": cliffs_delta(norm[A], norm[B]), "n_pairs": len(ratios)})

    rel_index = {}
    for name in rpc_names:
        rr = []
        for s in structs:
            best = min([med[n][s["idcode"]] for n in rpc_names
                        if med[n][s["idcode"]] and np.isfinite(med[n][s["idcode"]])], default=float("nan"))
            if best and np.isfinite(best) and med[name][s["idcode"]] and np.isfinite(med[name][s["idcode"]]):
                rr.append(med[name][s["idcode"]] / best)
        rel_index[name] = float(np.exp(np.mean(np.log(rr)))) if rr else float("nan")

    rcsb_name = next((e["name"] for e in endpoints if e["type"] == "http"), None)
    vs_rcsb = compare_to_rcsb(rpc_names, rcsb_name, structs, tiers, med, norm)

    # scaling: OLS latency(median per molecule) ~ on-chain wire bytes; + Spearman
    scaling = {}
    for name in ep_names:
        xs, ys = [], []
        for s in structs:
            w = [r["wire"] for r in ok(ep=name, idc=s["idcode"])]
            if med[name][s["idcode"]] and np.isfinite(med[name][s["idcode"]]) and w:
                xs.append(float(np.median(w)) / 1024.0)
                ys.append(med[name][s["idcode"]])
        if len(xs) >= 3:
            lr = sps.linregress(xs, ys)
            rho, prho = sps.spearmanr(xs, ys)
            scaling[name] = {"slope_ms_per_kb": float(lr.slope), "intercept_ms": float(lr.intercept),
                             "r2": float(lr.rvalue ** 2), "spearman_rho": float(rho),
                             "spearman_p": float(prho), "n": len(xs)}
        else:
            scaling[name] = None

    return {"sizes": sizes, "tiers": tiers, "ep_stats": ep_stats, "reliab": reliab,
            "med": med, "rel_index": rel_index, "kruskal": kruskal, "pairwise": pairwise,
            "vs_rcsb": vs_rcsb, "rcsb_name": rcsb_name, "scaling": scaling,
            "rpc_names": rpc_names, "ep_names": ep_names}


def report(cfg, endpoints, structs, rows, A):
    line = "=" * 84
    print("\n" + line)
    print("  MolNFT RPC STATISTICAL BENCHMARK  —  FETCH BY NFTID (RPC read only)")
    print(line)
    print(f"  contract   : {cfg.contract}")
    print(f"  method     : {cfg.method}   iterations: {cfg.iterations}")
    print(f"  molecules  : {len(structs)}   endpoints: {len(endpoints)}")
    for e in endpoints:
        tag = "RPC" if e["type"] == "rpc" else "HTTP baseline"
        print(f"               - {e['name']:<18} {e['url']}  [{tag}]")

    print("\n" + "-" * 84)
    print("  MOLECULES (measured, decompressed BCIF size)")
    print(f"  {'idcode':<7}{'token':>9}{'tier':>8}{'size':>11}   title")
    for st in sorted(structs, key=lambda s: A['sizes'][s['idcode']]):
        print(f"  {st['idcode']:<7}{st['token']:>9}{A['tiers'][st['idcode']]:>8}"
              f"{hb(A['sizes'][st['idcode']]):>11}   {st.get('title', '')}")

    print("\n" + "-" * 84)
    print("  PER-ENDPOINT LATENCY (ms) — pooled over all molecules & iterations")
    print(f"  {'endpoint':<18}{'n':>5}{'ok%':>6}{'median':>9}{'mean':>9}{'p95':>9}"
          f"{'p99':>9}{'SD':>8}{'CV%':>7}{'skew':>7}{'tail':>7}")
    for name in A["ep_names"]:
        s = A["ep_stats"][name]; rl = A["reliab"][name]
        if s.get("n"):
            print(f"  {name:<18}{s['n']:>5}{f(rl['success_pct'],0):>6}{f(s['median']):>9}"
                  f"{f(s['mean']):>9}{f(s['p95']):>9}{f(s['p99']):>9}{f(s['sd']):>8}"
                  f"{f(s['cv'],0):>7}{f(s['skew'],2):>7}{f(s['tail_p99_p50'],2):>7}")
        else:
            print(f"  {name:<18}{'—':>5}  (no successful samples)")
    print("  (CV%=SD/mean; skew>0 right-tailed; tail=p99/p50)")

    print("\n  95% CONFIDENCE INTERVALS")
    print(f"  {'endpoint':<18}{'median [95% CI]':>28}{'mean [95% CI]':>28}")
    for name in A["ep_names"]:
        s = A["ep_stats"][name]
        if s.get("n"):
            mci, aci = s["ci95_median"], s["ci95_mean"]
            print(f"  {name:<18}{f(s['median'])+' ['+f(mci[0])+', '+f(mci[1])+']':>28}"
                  f"{f(s['mean'])+' ['+f(aci[0])+', '+f(aci[1])+']':>28}")

    print("\n" + "-" * 84)
    print("  PER-MOLECULE MEDIAN LATENCY (ms)")
    hdr = f"  {'idcode':<7}{'tier':>7}"
    for name in A["ep_names"]:
        hdr += f"{name[:16]:>17}"
    hdr += "   title"
    print(hdr)
    for st in sorted(structs, key=lambda s: A['sizes'][s['idcode']]):
        ln = f"  {st['idcode']:<7}{A['tiers'][st['idcode']]:>7}"
        for name in A["ep_names"]:
            ln += f"{f(A['med'][name][st['idcode']]):>17}"
        ln += f"   {st.get('title', '')[:22]}"
        print(ln)

    print("\n" + "-" * 84)
    print("  RELIABILITY")
    for name in A["ep_names"]:
        rl = A["reliab"][name]
        errs = ", ".join(f"{k}:{v}" for k, v in rl["errors"].items()) or "none"
        print(f"  {name:<18} {rl['ok']}/{rl['n']} ok ({f(rl['success_pct'],1)}%)   errors: {errs}")

    print("\n" + "-" * 84)
    print("  RPC COMPARISON  (RPC endpoints only; paired on molecules)")
    print("  Relative latency index (1.00 = fastest per molecule, geomean):")
    for name, v in sorted(A["rel_index"].items(), key=lambda kv: (math.inf if math.isnan(kv[1]) else kv[1])):
        print(f"     {name:<18} {f(v,3)}")
    if A["kruskal"]:
        sig = "significant" if A["kruskal"]["p"] < 0.05 else "not significant"
        print(f"\n  Kruskal-Wallis (size-normalised latencies across RPCs): "
              f"H={f(A['kruskal']['H'],2)}, p={A['kruskal']['p']:.2e}  -> {sig}")
    print("\n  Pairwise (A vs B): median ratio A/B [95% CI], Mann-Whitney p, Cliff's delta, Wilcoxon p")
    for pw in A["pairwise"]:
        mwp = "n/a" if pw["mannwhitney_p"] is None else f"{pw['mannwhitney_p']:.2e}"
        wp = "n/a" if pw["wilcoxon_p"] is None else f"{pw['wilcoxon_p']:.3f}"
        print(f"     {pw['a']:<17} / {pw['b']:<17} "
              f"ratio {f(pw['gm_ratio'],3)} [{f(pw['ratio_ci'][0],3)}, {f(pw['ratio_ci'][1],3)}]  "
              f"MW p={mwp}  d={f(pw['cliffs_delta'],2)}  Wilcoxon p={wp}")

    if A["rcsb_name"] and A["vs_rcsb"]:
        print("\n" + "-" * 84)
        print("  MolNFT vs RCSB  (same molecules; identical BCIF; fetch by NFTID vs direct GET)")
        print("  ratio = RPC median / RCSB median  (<1.00 => MolNFT FASTER than RCSB). paired.")
        print(f"  {'RPC vs RCSB':<18}{'ratio [95% CI]':>24}{'win':>8}{'MW p':>10}"
              f"{'delta':>7}{'Wx':>7}   sml/med/lrg")
        for v in sorted(A["vs_rcsb"], key=lambda x: (math.inf if math.isnan(x['gm_ratio']) else x['gm_ratio'])):
            mwp = "n/a" if v["mannwhitney_p"] is None else f"{v['mannwhitney_p']:.1e}"
            wp = "n/a" if v["wilcoxon_p"] is None else f"{v['wilcoxon_p']:.2f}"
            ci = f"[{f(v['ratio_ci'][0],2)},{f(v['ratio_ci'][1],2)}]"
            tstr = "/".join(f(v["tier_ratio"][t], 2).strip() for t in TIERS)
            print(f"  {v['rpc']:<18}{f(v['gm_ratio'],3)+' '+ci:>24}"
                  f"{str(v['wins'])+'/'+str(v['n_mol']):>8}{mwp:>10}"
                  f"{f(v['cliffs_delta'],2):>7}{wp:>7}   {tstr}")
        print("  win = molecules where MolNFT beat RCSB; per-tier ratios show how the")
        print("  advantage scales with structure size (MolNFT ships gzip; RCSB ships full bcif).")

    print("\n" + "-" * 84)
    print("  SCALING — latency vs on-chain payload size (OLS on per-molecule medians)")
    print(f"  {'endpoint':<18}{'base ms':>10}{'ms/KB':>10}{'R^2':>8}{'Spearman rho':>14}{'p':>9}")
    for name in A["ep_names"]:
        sc = A["scaling"][name]
        if sc:
            print(f"  {name:<18}{f(sc['intercept_ms']):>10}{f(sc['slope_ms_per_kb'],3):>10}"
                  f"{f(sc['r2'],3):>8}{f(sc['spearman_rho'],3):>14}{sc['spearman_p']:>9.3f}")
        else:
            print(f"  {name:<18}  (insufficient points)")

    conclusion(cfg, A)
    print("\n" + line + "\n")


def conclusion(cfg, A):
    print("\n" + "-" * 84)
    print("  STATISTICAL CONCLUSION")
    rpcs = A["rpc_names"]
    valid = [n for n in rpcs if not math.isnan(A["rel_index"].get(n, float("nan")))]
    if not valid:
        print("  No RPC produced enough successful samples to compare.")
        return
    fastest = min(valid, key=lambda n: A["rel_index"][n])
    print(f"  * FASTEST RPC: '{fastest}' — relative latency index {f(A['rel_index'][fastest],3)} "
          f"(fastest per molecule, size-normalised).")
    for pw in A["pairwise"]:
        if fastest in (pw["a"], pw["b"]):
            other = pw["b"] if pw["a"] == fastest else pw["a"]
            ratio = pw["gm_ratio"] if pw["a"] == fastest else (1 / pw["gm_ratio"] if pw["gm_ratio"] else float("nan"))
            if np.isfinite(ratio):
                pct = (1 - ratio) * 100
                sig = pw["mannwhitney_p"]
                sigtxt = (f"significant (MW p={sig:.1e})" if sig is not None and sig < 0.05
                          else f"NOT significant (MW p={('n/a' if sig is None else f'{sig:.2f}')})")
                print(f"      vs '{other}': ~{f(abs(pct),1)}% {'faster' if pct >= 0 else 'slower'} "
                      f"(median), {sigtxt}, effect d={f(abs(pw['cliffs_delta']),2)}.")

    if A["rcsb_name"] and A["vs_rcsb"]:
        valid_v = [v for v in A["vs_rcsb"] if not math.isnan(v["gm_ratio"])]
        if valid_v:
            best_v = min(valid_v, key=lambda v: v["gm_ratio"])
            r = best_v["gm_ratio"]; pct = abs(1 - r) * 100; mw = best_v["mannwhitney_p"]
            sigtxt = (f"significant (MW p={mw:.1e})" if mw is not None and mw < 0.05
                      else f"not significant (MW p={('n/a' if mw is None else f'{mw:.2f}')})")
            print(f"  * MolNFT vs RCSB (fetch by NFTID): best RPC '{best_v['rpc']}' is ~{f(pct,1)}% "
                  f"{'FASTER' if r < 1 else 'SLOWER'} than RCSB (ratio {f(r,3)} "
                  f"[{f(best_v['ratio_ci'][0],3)}, {f(best_v['ratio_ci'][1],3)}]), {sigtxt}; "
                  f"won {best_v['wins']}/{best_v['n_mol']} molecules.")
            tr = best_v["tier_ratio"]
            trend = [f"{t} {f(tr[t],2)}x" for t in TIERS if not math.isnan(tr[t])]
            if trend:
                print(f"      by size tier (RPC/RCSB): {', '.join(trend)} (<1 = MolNFT faster).")

    cvs = {n: A["ep_stats"][n].get("cv", float("nan")) for n in valid if A["ep_stats"][n].get("n")}
    if cvs:
        steady = min(cvs, key=lambda n: cvs[n])
        print(f"  * MOST CONSISTENT RPC: '{steady}' — lowest dispersion (CV {f(cvs[steady],1)}%, "
              f"tail p99/p50 {f(A['ep_stats'][steady]['tail_p99_p50'],2)}).")

    rel = {n: A["reliab"][n]["success_pct"] for n in rpcs}
    worst = min(rel, key=lambda n: rel[n]); best = max(rel, key=lambda n: rel[n])
    if rel[worst] >= 100:
        print("  * RELIABILITY: all RPCs served 100% of requests.")
    elif abs(rel[best] - rel[worst]) < 1e-9:
        errset = set()
        for n in rpcs:
            errset |= set(A["reliab"][n]["errors"].keys())
        print(f"  * RELIABILITY: all RPCs served {f(rel[worst],1)}% "
              f"(errors: {', '.join(sorted(errset)) or 'none'}) — often the large tier vs a response cap.")
    else:
        errs = ", ".join(f"{k}:{v}" for k, v in A["reliab"][worst]["errors"].items())
        print(f"  * RELIABILITY: '{best}' best at {f(rel[best],1)}%; '{worst}' worst at "
              f"{f(rel[worst],1)}% (errors: {errs}) — likely large structures hitting a response cap.")

    if A["kruskal"]:
        if A["kruskal"]["p"] < 0.05:
            print(f"  * RPCs differ significantly overall (Kruskal-Wallis p={A['kruskal']['p']:.1e}); "
                  f"the ranking is statistically supported.")
        else:
            print(f"  * No significant overall difference among RPCs "
                  f"(Kruskal-Wallis p={A['kruskal']['p']:.2f}); treat the ranking as indicative.")
    print("  * Caveat: the localhost node has no network hop, so it is expected to lead on")
    print("    latency; the balancer/remote comparison is the network-fair one. Point-in-time.")


# --------------------------------------------------------------------------- #
#  Main                                                                        #
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="Fetch-by-NFTID statistical benchmark for MolNFT retrieval.")
    p.add_argument("--structures", default=",".join(DEFAULT_STRUCTS),
                   help="Comma-separated IDCODEs (GLAST-resolved). Should span sizes.")
    p.add_argument("--pairs", default="",
                   help="idcode:token pairs to skip GLAST (local PDBID->NFTID index), "
                        "e.g. '100D:1,101D:2'.")
    p.add_argument("--iterations", type=int, default=25,
                   help="Timed samples per structure per endpoint.")
    p.add_argument("--method", choices=["combined", "own", "children"], default="combined")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--contract", default=CONTRACT_DEFAULT)
    p.add_argument("--glast-url", default=GLAST_URL_DEFAULT)
    p.add_argument("--localhost-url", default="http://localhost:8545",
                   help="Local EVM JSON-RPC URL for the 'localhost' endpoint (adjust the port).")
    p.add_argument("--rpcs", default="",
                   help="Override RPCs as 'name=url,name=url,...'. Default: balancer + remote "
                        "direct + localhost.")
    p.add_argument("--no-rcsb", action="store_true", help="Exclude the RCSB HTTP baseline.")
    p.add_argument("--json")
    p.add_argument("--seed", type=int, default=42)
    return p


def main():
    cfg = build_parser().parse_args()

    if cfg.rpcs:
        rpcs = []
        for part in [x.strip() for x in cfg.rpcs.split(",") if x.strip()]:
            name, url = part.split("=", 1)
            rpcs.append((name.strip(), url.strip()))
    else:
        rpcs = [(n, cfg.localhost_url if n == "localhost" else u) for n, u in DEFAULT_RPCS]
    endpoints = [{"name": n, "url": u, "type": "rpc"} for n, u in rpcs]
    if not cfg.no_rcsb:
        endpoints.append({"name": "RCSB-base", "url": RCSB_URL, "type": "http"})

    token_map = {}
    if cfg.pairs:
        for part in [x.strip() for x in cfg.pairs.split(",") if x.strip()]:
            idc, tok = part.split(":", 1)
            token_map[idc.strip()] = tok.strip()
    idcodes = [s.strip() for s in cfg.structures.split(",") if s.strip()]
    if cfg.pairs:
        idcodes = list(dict.fromkeys(list(token_map.keys()) + idcodes))

    print("Resolving tokens via GLAST ...")
    structs = []
    for idc in idcodes:
        try:
            tok = resolve_token(cfg.glast_url, idc, token_map, cfg.timeout)
            title = fetch_title(cfg.glast_url, idc, cfg.timeout)
            structs.append({"idcode": idc, "token": tok, "title": title})
            print(f"  {idc:<8} -> token #{tok:<8}  {title}")
        except Exception as e:  # noqa: BLE001
            print(f"  {idc:<8} -> SKIPPED ({e})")
    if len(structs) < 2:
        sys.exit("Need at least 2 resolvable molecules.")

    rows = collect(cfg, endpoints, structs)
    A = analyse(cfg, endpoints, structs, rows)
    report(cfg, endpoints, structs, rows, A)

    if cfg.json:
        out = {
            "config": {"contract": cfg.contract, "method": cfg.method,
                       "iterations": cfg.iterations, "endpoints": endpoints,
                       "molecules": [{"idcode": s["idcode"], "token": s["token"],
                                      "title": s.get("title", ""),
                                      "size_bytes": A["sizes"][s["idcode"]],
                                      "tier": A["tiers"][s["idcode"]]} for s in structs],
                       "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            "per_endpoint_stats": A["ep_stats"],
            "reliability": A["reliab"],
            "per_molecule_median_ms": A["med"],
            "relative_latency_index": A["rel_index"],
            "kruskal_wallis": A["kruskal"],
            "pairwise_rpc": A["pairwise"],
            "molnft_vs_rcsb": A["vs_rcsb"],
            "scaling": A["scaling"],
            "raw_samples": rows,
        }
        with open(cfg.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)
        print(f"  full results + raw samples -> {cfg.json}\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nInterrupted.")
