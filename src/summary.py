"""Human-readable console summary of a run (printed by the CLI)."""

from __future__ import annotations

from typing import Any


def _fmt(v: Any) -> str:
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def print_summary(metrics: dict[str, Any], out_dir: str) -> None:
    """Print coverage/width table (model vs baseline), counts and timings."""
    print("=" * 72)
    print(f"Illiquid bond valuation run  (outputs in {out_dir}/)")
    inp = metrics.get("input", {})
    print(f"rows={inp.get('n_rows')} labelled={inp.get('n_labelled')} "
          f"unlabelled={inp.get('n_unlabelled')} invalid={inp.get('n_invalid_rows')} "
          f"dups_dropped={inp.get('n_duplicates_dropped')}")
    ev = metrics.get("evaluation", {})
    if "model" in ev:
        print(f"-- held-out evaluation: {ev.get('note')}  (calibration: {ev.get('calibration_mode')}, "
              f"n_cal={ev.get('n_calibration')})")
        print(f"{'level':>6} {'cov(model)':>11} {'cov(base)':>10} {'width(model)':>13} {'width(base)':>12}")
        base = ev.get("baseline", {}).get("levels", {})
        for lab, rec in ev["model"]["levels"].items():
            b = base.get(lab, {})
            print(f"{lab:>6} {_fmt(rec['coverage']):>11} {_fmt(b.get('coverage', '-')):>10} "
                  f"{_fmt(rec['mean_width']):>13} {_fmt(b.get('mean_width', '-')):>12}")
        mb = ev.get("baseline", {})
        print(f"MAE model={_fmt(ev['model']['mae'])} baseline={_fmt(mb.get('mae', '-'))} | "
              f"mean pinball model={_fmt(ev['model']['mean_pinball'])} baseline={_fmt(mb.get('mean_pinball', '-'))}")
    elif ev:
        print(f"-- held-out evaluation: {ev.get('note')}")
    pr = metrics.get("prediction")
    if pr:
        print(f"-- prediction: {pr['note']}  methods={pr['method_counts']} flags={pr['flag_counts']}")
    t = metrics.get("timings_seconds", {})
    print(f"total time {t.get('total', 0):.2f}s")
    print("=" * 72)
