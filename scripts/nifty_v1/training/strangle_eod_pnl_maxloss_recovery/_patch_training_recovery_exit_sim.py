"""Add OOT recovery exit simulation cells to all training_recovery notebooks.

Uses the first OOT entry sim (lag-1) from the paired training_new model:
  wing + signal_bar (e.g. enter 09:46 => values at 09:45) -> recovery path
  after 10:00, stop when recovery pred_p_pos < EXIT_PROB_THR
  if stop before 14:00 => MTM return at stop; else => eod_return_pct
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "training_recovery"

MD_CELL = """## OOT recovery simulation — exit after training_new lag-1 entries

**Inputs:** first OOT entry sim from the paired `training_new` notebook
(`0945_1015_15m` · lag-1 · max-prob wing). Example: enter at **09:46** means
features at **09:45** were used → recovery `entry_datetime` floored to the 5m grid.

**Rule (per taken entry day):**
1. Lock that day's **wing / strikes / entry_datetime** from the entry log.
2. From **10:00 → 14:00** walk the recovery path for that locked trade (5m bars).
3. **Stop** on the first bar where `pred_p_pos < EXIT_PROB_THR` (optional lag-1).
4. If stop **before 14:00** → report **MTM capital `return_pct` at stop**.
5. If still holding at **14:00** → report that trade's **`eod_return_pct`** (hold to EOD).

MTM uses the same capital formula as the EOD target (LOT=65, CAPITAL=225k, 0.5% slip/leg),
approximated from recovery `pair_credit` vs entry credit.
"""

CODE_CELL = r'''from datetime import time as dt_time
from IPython.display import display, Markdown

# ── knobs ──────────────────────────────────────────────────────────
EXIT_PROB_THR_BASE = 0.5
USE_VAL_CHOSEN_THR_FOR_EXIT = False  # True => use Val CHOSEN_THR when available
EXIT_USE_LAG1 = True  # decide at bar t using pred from previous 5m bar
PREFER_ENTRY_THR_TAG = "040"  # prefer oot_*_entry_lag1_thr040.csv from training_new
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0
MONITOR_START_T = dt_time(10, 0)
MONITOR_END_T = dt_time(14, 0)

EXIT_PROB_THR = float(EXIT_PROB_THR_BASE)
if USE_VAL_CHOSEN_THR_FOR_EXIT and "CHOSEN_THR" in globals():
    EXIT_PROB_THR = float(CHOSEN_THR)
    print(f"Exit thr from Val CHOSEN_THR={EXIT_PROB_THR:.3f}")
else:
    print(f"Exit thr from EXIT_PROB_THR_BASE={EXIT_PROB_THR:.3f}")
print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")


def _entry_model_group(recovery_group: str) -> str:
    return recovery_group.replace("1000_1400_recovery", "0945_1015_15m")


def _floor_5m(t: dt_time) -> dt_time:
    total = int(t.hour) * 60 + int(t.minute)
    floored = (total // 5) * 5
    return dt_time(floored // 60, floored % 60)


def _parse_hhmm(s) -> dt_time | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    txt = str(s).strip()
    if not txt or txt.lower() == "nan":
        return None
    hh, mm = txt.split(":")[:2]
    return dt_time(int(hh), int(mm))


def _find_entry_lag1_csv(entry_model_dir: Path, prefer_thr: str = "040") -> Path:
    """Latest training_new run CSV for first OOT sim (lag-1, not 2-bar)."""
    if not entry_model_dir.is_dir():
        raise FileNotFoundError(f"Missing paired entry model dir: {entry_model_dir}")
    cands: list[Path] = []
    for run in sorted(entry_model_dir.iterdir()):
        if not run.is_dir():
            continue
        for p in run.glob("oot_*_entry_lag1_thr*.csv"):
            if "2bar" in p.name:
                continue
            cands.append(p)
    if not cands:
        raise FileNotFoundError(
            f"No oot_*_entry_lag1_thr*.csv under {entry_model_dir} "
            "(run the lag-1 OOT entry sim in the paired training_new notebook first)"
        )
    prefer = [p for p in cands if f"thr{prefer_thr}" in p.name]
    pool = prefer or cands
    # latest by parent run folder name (YYYYMMDD_HHMMSS), then mtime
    pool = sorted(pool, key=lambda p: (p.parent.name, p.stat().st_mtime))
    return pool[-1]


def _mtm_return_pct(row: pd.Series) -> float:
    """Capital return % at this recovery bar vs entry credit (target-compatible)."""
    pct = float(row["pair_credit_pct_spot"])
    d_entry = float(row["d_pair_credit_pct_entry"])
    entry_spot = float(row["entry_spot"])
    cur_credit = float(row["pair_credit"])
    if not np.isfinite(pct) or not np.isfinite(d_entry) or not np.isfinite(entry_spot):
        return float("nan")
    if not np.isfinite(cur_credit) or entry_spot == 0:
        return float("nan")
    entry_credit = (pct - d_entry) * entry_spot
    points = entry_credit * (1.0 - SLIP_ENTRY) - cur_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


ENTRY_MODEL_GROUP = _entry_model_group(MODEL_GROUP)
ENTRY_MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / ENTRY_MODEL_GROUP
entry_csv = _find_entry_lag1_csv(ENTRY_MODEL_DIR, prefer_thr=PREFER_ENTRY_THR_TAG)
entry_log = pd.read_csv(entry_csv)
print(f"Paired entry model: {ENTRY_MODEL_GROUP}")
print(f"Loaded entry log: {entry_csv}")

sim = scored_oot1.copy()
need_cols = [
    "Datetime",
    "entry_datetime",
    "TradeDate",
    "wing_k",
    PRED_COL,
    TARGET_RETURN,
    LABEL_COL,
    "pe_strike",
    "ce_strike",
    "ExpiryDate",
    "pair_credit",
    "pair_credit_pct_spot",
    "d_pair_credit_pct_entry",
    "entry_spot",
]
missing = [c for c in need_cols if c not in sim.columns]
if missing:
    raise KeyError(
        f"scored_oot1 missing {missing} — re-run score cell after loading recovery features "
        f"(need pair_credit / d_pair_credit_pct_entry / entry_spot on raw)"
    )

sim["TradeDate"] = pd.to_datetime(sim["TradeDate"]).dt.normalize()
sim["Datetime"] = pd.to_datetime(sim["Datetime"])
sim["entry_datetime"] = pd.to_datetime(sim["entry_datetime"])
sim["ExpiryDate"] = pd.to_datetime(sim["ExpiryDate"]).dt.normalize()

rows = []
for _, er in entry_log.iterrows():
    day = pd.Timestamp(er["TradeDate"]).normalize()
    base = {
        "TradeDate": day.date(),
        "weekday": er.get("weekday", day.day_name()),
        "entry_clock": er.get("entry_clock"),
        "signal_bar": er.get("signal_bar"),
        "entry_wing_k": er.get("wing_k"),
        "entry_pred_p_pos": er.get("pred_p_pos"),
        "entry_eod_return_pct": er.get("eod_return_pct"),
        "pe_strike": er.get("pe_strike"),
        "ce_strike": er.get("ce_strike"),
        "ExpiryDate": er.get("ExpiryDate"),
    }
    clock = _parse_hhmm(er.get("entry_clock"))
    sig = _parse_hhmm(er.get("signal_bar"))
    if clock is None or sig is None or pd.isna(er.get("wing_k")):
        rows.append(
            {
                **base,
                "entry_datetime": None,
                "exit_clock": None,
                "exit_reason": "no_entry",
                "stop_pred_p_pos": np.nan,
                "return_pct": np.nan,
                "held_to_eod": False,
                "n_monitor_bars": 0,
            }
        )
        continue

    entry_dt = pd.Timestamp.combine(day.date(), _floor_5m(sig))
    pe = float(er["pe_strike"])
    ce = float(er["ce_strike"])
    exp = pd.Timestamp(er["ExpiryDate"]).normalize()
    wing = int(er["wing_k"])

    path = sim.loc[
        (sim["TradeDate"] == day)
        & (sim["entry_datetime"] == entry_dt)
        & (sim["pe_strike"] == pe)
        & (sim["ce_strike"] == ce)
        & (sim["ExpiryDate"] == exp)
    ].sort_values("Datetime")
    # fallback: wing_k only (if strike mismatch vs 5m freeze)
    if path.empty:
        path = sim.loc[
            (sim["TradeDate"] == day)
            & (sim["entry_datetime"] == entry_dt)
            & (sim["wing_k"] == wing)
        ].sort_values("Datetime")
        if not path.empty:
            # prefer nearest expiry if multiple
            path = path.loc[path["ExpiryDate"] == path["ExpiryDate"].min()].copy()

    path = path.loc[
        (path["Datetime"].dt.time >= MONITOR_START_T)
        & (path["Datetime"].dt.time <= MONITOR_END_T)
    ].copy()

    if path.empty:
        rows.append(
            {
                **base,
                "entry_datetime": entry_dt.strftime("%Y-%m-%d %H:%M"),
                "exit_clock": None,
                "exit_reason": "no_recovery_path",
                "stop_pred_p_pos": np.nan,
                "return_pct": np.nan,
                "held_to_eod": False,
                "n_monitor_bars": 0,
            }
        )
        continue

    eod_ret = float(path[TARGET_RETURN].iloc[0])
    preds = path[PRED_COL].to_numpy(dtype=float)
    times = path["Datetime"].tolist()
    stopped = False
    exit_i = None
    exit_reason = "hold_to_eod"
    stop_pred = np.nan

    for i in range(len(path)):
        if EXIT_USE_LAG1:
            if i == 0:
                continue  # need prior bar
            signal_p = preds[i - 1]
            fill_i = i
        else:
            signal_p = preds[i]
            fill_i = i
        if not np.isfinite(signal_p):
            continue
        if signal_p < EXIT_PROB_THR:
            # stop only counts as early if fill is strictly before 14:00
            fill_t = times[fill_i].time()
            if fill_t < MONITOR_END_T:
                stopped = True
                exit_i = fill_i
                exit_reason = "stop_pred"
                stop_pred = float(signal_p)
                break

    if stopped and exit_i is not None:
        stop_row = path.iloc[exit_i]
        ret = _mtm_return_pct(stop_row)
        exit_clock = times[exit_i].strftime("%H:%M")
        held = False
    else:
        ret = eod_ret
        exit_clock = "EOD"
        held = True
        exit_reason = "hold_to_eod"
        stop_pred = float(preds[-1]) if len(preds) else np.nan

    rows.append(
        {
            **base,
            "entry_datetime": entry_dt.strftime("%Y-%m-%d %H:%M"),
            "exit_clock": exit_clock,
            "exit_reason": exit_reason,
            "stop_pred_p_pos": stop_pred,
            "return_pct": ret,
            "held_to_eod": held,
            "n_monitor_bars": int(len(path)),
            "path_wing_k": int(path["wing_k"].iloc[0]),
            "path_eod_return_pct": eod_ret,
        }
    )

recovery_exit_log = pd.DataFrame(rows)
display(
    Markdown(
        f"### OOT recovery exits (entry lag-1 → monitor 10:00–14:00, "
        f"exit thr={EXIT_PROB_THR:.3f}, lag1={EXIT_USE_LAG1})"
    )
)
display(recovery_exit_log)

taken = recovery_exit_log.loc[recovery_exit_log["exit_reason"] != "no_entry"].copy()
stopped = taken.loc[taken["exit_reason"] == "stop_pred"]
held = taken.loc[taken["exit_reason"] == "hold_to_eod"]
scored = taken.dropna(subset=["return_pct"])
display(
    Markdown(
        f"**Entries:** {len(taken)} | **Stopped before 14:00:** {len(stopped)} | "
        f"**Held to EOD:** {len(held)} | "
        f"**Mean return_pct:** {scored['return_pct'].mean() if len(scored) else float('nan'):+.4f} | "
        f"**Median return_pct:** {scored['return_pct'].median() if len(scored) else float('nan'):+.4f} | "
        f"**Winrate (return>0):** "
        f"{(scored['return_pct'] > 0).mean() if len(scored) else float('nan'):.3f}"
    )
)

if "out_sub" in globals():
    out_path = out_sub / (
        f"oot_recovery_exit_from_entry_lag1_thr{int(round(EXIT_PROB_THR * 100)):03d}.csv"
    )
    recovery_exit_log.to_csv(out_path, index=False)
    print("Saved", out_path)
else:
    print("out_sub not defined — run Save artifacts cell first to persist CSV")
'''


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def make_cell(cell_type: str, text: str) -> dict:
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": [],
    }
    if cell_type == "code":
        cell["outputs"] = []
        cell["execution_count"] = None
    set_src(cell, text)
    return cell


def patch_intro(text: str) -> str:
    text = text.replace(
        "Binary label threshold: **`eod_return_pct > 0.2`**. No OOT entry/backtest simulation.\n\n",
        "Binary label threshold: **`eod_return_pct > 0.2`**. "
        "OOT recovery exit sim uses paired `training_new` lag-1 entries.\n\n",
    )
    text = text.replace(
        "Binary label threshold: **`eod_return_pct > 0.2`**. No OOT entry/backtest simulation.",
        "Binary label threshold: **`eod_return_pct > 0.2`**. "
        "OOT recovery exit sim uses paired `training_new` lag-1 entries.",
    )
    return text


def patch_checklist(text: str) -> str:
    # drop old "no sim" note
    lines = []
    for ln in text.splitlines(keepends=True):
        if "No OOT entry/backtest simulation" in ln:
            continue
        lines.append(ln)
    text2 = "".join(lines).rstrip() + "\n"
    if "OOT recovery exit" not in text2:
        text2 += (
            "\n5. **OOT recovery exit sim**: load paired `training_new` lag-1 entries "
            "(signal bar → 5m `entry_datetime`); after 10:00 stop if "
            "`pred_p_pos < EXIT_PROB_THR`; return at stop if before 14:00 else `eod_return_pct`.\n"
        )
    return text2


def ensure_score_cols(text: str) -> str:
    """Make sure scored_oot frames keep pair_credit / entry fields for MTM."""
    if "pair_credit" in text and "d_pair_credit_pct_entry" in text:
        return text
    # Patch scored_oot1 construction if present
    old = 'scored_oot1 = oot_w1_df[[*JOIN_KEYS, "wing_k", TARGET_RETURN, LABEL_COL]].copy()'
    new = (
        'scored_oot1 = oot_w1_df[[c for c in [\n'
        '    *JOIN_KEYS, "TradeDate", "wing_k", TARGET_RETURN, LABEL_COL,\n'
        '    "pair_credit", "pair_credit_pct_spot", "d_pair_credit_pct_entry", "entry_spot",\n'
        '] if c in oot_w1_df.columns]].copy()'
    )
    if old in text:
        text = text.replace(old, new)
    # more general pattern used in notebooks
    pat = re.compile(
        r"scored_oot1\s*=\s*oot_w1_df\[\[(.*?)\]\]\.copy\(\)",
        re.S,
    )
    m = pat.search(text)
    if m and "pair_credit" not in m.group(0):
        text = pat.sub(
            'scored_oot1 = oot_w1_df[[c for c in [\n'
            '    *JOIN_KEYS, "TradeDate", "wing_k", TARGET_RETURN, LABEL_COL,\n'
            '    "pair_credit", "pair_credit_pct_spot", "d_pair_credit_pct_entry", "entry_spot",\n'
            '] if c in oot_w1_df.columns]].copy()',
            text,
            count=1,
        )
    return text


def already_has_recovery_sim(nb: dict) -> bool:
    for c in nb.get("cells", []):
        if "OOT recovery simulation" in src_text(c) or "recovery_exit_log" in src_text(c):
            return True
    return False


def patch_notebook(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    actions: list[str] = []

    if already_has_recovery_sim(nb):
        return ["already"]

    # intro + checklist + score cols
    for c in nb["cells"]:
        t = src_text(c)
        if c.get("cell_type") == "markdown" and t.lstrip().startswith("# Strangle"):
            nt = patch_intro(t)
            if nt != t:
                set_src(c, nt)
                actions.append("intro")
        if c.get("cell_type") == "markdown" and "Summary checklist" in t:
            nt = patch_checklist(t)
            if nt != t:
                set_src(c, nt)
                actions.append("checklist")
        if c.get("cell_type") == "code" and "scored_oot1" in t and "oot_w1_df" in t:
            nt = ensure_score_cols(t)
            if nt != t:
                set_src(c, nt)
                actions.append("score_cols")

    # insert sim cells before Summary checklist
    insert_at = None
    for i, c in enumerate(nb["cells"]):
        if c.get("cell_type") == "markdown" and "Summary checklist" in src_text(c):
            insert_at = i
            break
    if insert_at is None:
        insert_at = len(nb["cells"])

    nb["cells"][insert_at:insert_at] = [
        make_cell("markdown", MD_CELL),
        make_cell("code", CODE_CELL),
    ]
    actions.append("sim_cells")

    path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return actions


def main() -> None:
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_*_oot.ipynb"))
    assert len(nbs) == 12, len(nbs)
    for p in nbs:
        acts = patch_notebook(p)
        print(f"OK {p.name}: {acts}")
    # verify
    ok = 0
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        if already_has_recovery_sim(nb):
            ok += 1
    print(f"Verified {ok}/{len(nbs)} notebooks have recovery exit sim")


if __name__ == "__main__":
    main()
