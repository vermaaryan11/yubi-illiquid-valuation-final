"""Input schema validation and type coercion.

Policy (documented in docs/TECHNICAL_NOTES.md):
* Missing *required* column, empty file, header-only file -> :class:`DataValidationError`
  (the CLI turns it into a one-line message and exit code 2; no traceback).
* Missing *optional* column -> created empty (all-missing) with a warning.
* Unparseable numbers -> NaN (imputed later in ``features`` with a ``<col>_was_missing`` flag).
* Unparseable / missing ``as_of_date`` or id -> row kept but marked invalid => fallback output.
* Unknown rating string -> ``rating_ord`` NaN (imputed + flagged + treated as OOD).
* Categorical values are lower-cased/stripped; blanks become ``unknown_token``.
* Labels (``price``) that are missing, non-finite or <= 0 are *not* training labels;
  such rows are treated as bonds to be priced.
* Duplicates: see :func:`deduplicate`.
* Format tolerance for unseen files (all config-driven, all reported in metrics.json):
  case/space-insensitive headers and ``data.column_aliases``; dd/mm vs mm/dd inferred from
  unambiguous values (:func:`infer_dayfirst`); decimal coupons (:func:`coupon_scale`); prices on
  another face scale (:func:`price_scale`, outputs are returned in input units); staleness
  derived from a last-trade date when the staleness column is absent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from src.config import AppConfig

_PAREN = re.compile(r"\([^)]*\)")


class DataValidationError(ValueError):
    """Raised for input files that cannot be processed at all."""


class ValidationReport(BaseModel):
    """Counts of every repair applied to the input, written to metrics.json."""

    model_config = ConfigDict(extra="forbid")
    n_rows: int
    n_invalid_rows: int
    n_labelled: int
    n_unlabelled: int
    n_duplicates_dropped: int
    n_unknown_rating: int
    added_missing_columns: list[str]
    renamed_columns: dict[str, str]
    dates_dayfirst: bool
    coupon_scale: float
    price_scale: float  # input price x price_scale = price per face_value (outputs are divided back)


@dataclass
class CleanFrame:
    """A validated frame with canonical internal columns plus its report."""

    df: pd.DataFrame
    report: ValidationReport
    warnings: list[str] = field(default_factory=list)


def normalize_rating(raw: object, scale: list[str]) -> str | None:
    """Map a free-form rating string ("CRISIL AA+ (SO)", " aa+ ") to a scale token or None."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    text = _PAREN.sub(" ", str(raw)).upper().replace("/", " ")
    tokens = [t.strip() for t in text.split() if t.strip()]
    valid = set(scale)
    for tok in reversed(tokens):
        if tok in valid:
            return tok
    return None


def _canon(name: object) -> str:
    """Header normal form: lower-case, trimmed, spaces/hyphens -> underscores."""
    return re.sub(r"[\s\-]+", "_", str(name).strip().lower())


def resolve_columns(raw: pd.DataFrame, cfg: AppConfig) -> tuple[pd.DataFrame, dict[str, str]]:
    """Rename differently-cased or aliased headers to the configured column names.

    For every expected column not present verbatim, the first header whose normal form equals
    the column name or one of ``data.column_aliases[column]`` is used. Headers that are
    themselves expected names are never re-assigned. Returns the frame and {original: new}.
    """
    d = cfg.data
    targets = [*d.required, *d.optional_numeric, *d.categorical, d.last_trade_date_col, d.tenor_col]
    by_canon: dict[str, str] = {}
    for c in raw.columns:
        by_canon.setdefault(_canon(c), str(c))
    rename: dict[str, str] = {}
    for t in targets:
        if t in raw.columns:
            continue
        for cand in [t, *d.column_aliases.get(t, [])]:
            actual = by_canon.get(_canon(cand))
            if actual is not None and actual not in rename and actual not in targets:
                rename[actual] = t
                break
    return raw.rename(columns=rename), rename


_NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})")


def infer_dayfirst(cols: list[pd.Series], mode: str) -> bool:
    """Decide day-first parsing for dd/mm vs mm/dd strings (ISO dates are unaffected).

    ``auto`` counts unambiguous evidence (a first field > 12 means day-first, a second field
    > 12 means month-first) across the date columns; no or tied evidence -> day-first.
    """
    if mode != "auto":
        return mode == "dayfirst"
    day_ev = month_ev = 0
    for s in cols:
        parts = s.dropna().astype(str).str.extract(_NUMERIC_DATE.pattern)
        first = pd.to_numeric(parts[0], errors="coerce")
        second = pd.to_numeric(parts[1], errors="coerce")
        day_ev += int((first > 12).sum())
        month_ev += int((second > 12).sum())
    return not month_ev > day_ev


def coupon_scale(coupon: pd.Series, mode: str) -> float:
    """Multiplier turning the input coupon into percent (``auto``: all positive <= 1 => decimal)."""
    if mode == "percent":
        return 1.0
    if mode == "decimal":
        return 100.0
    pos = coupon[np.isfinite(coupon) & (coupon > 0)]
    return 100.0 if len(pos) and float(pos.max()) <= 1.0 else 1.0


def price_scale(price: pd.Series, face: float, mode: str, min_log10: float) -> float:
    """Power-of-10 multiplier bringing input prices to "per ``face``" units (1.0 = unchanged)."""
    pos = price[np.isfinite(price) & (price > 0)]
    if mode != "auto" or not len(pos):
        return 1.0
    gap = float(np.log10(face / float(np.median(pos))))
    return float(10.0 ** round(gap)) if abs(gap) >= min_log10 else 1.0


def _normalize_category(s: pd.Series, unknown: str) -> pd.Series:
    out = s.astype("string").str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    out = out.fillna(unknown).replace("", unknown)
    return out.astype(str)


def validate_frame(raw: pd.DataFrame, cfg: AppConfig) -> CleanFrame:
    """Validate ``raw`` and return a frame with canonical internal columns.

    Internal columns: ``_row`` (input position), ``bond_id`` (str), ``as_of`` / ``maturity``
    (datetime64), ``rating_ord`` (float, 0 = best), ``coupon``, ``price``, optional numerics,
    categoricals, ``row_valid`` and ``label_valid`` booleans.
    """
    d = cfg.data
    if raw.shape[1] == 0:
        raise DataValidationError("input file is empty (no header)")
    raw = raw.rename(columns={c: str(c).strip() for c in raw.columns})
    raw, renamed = resolve_columns(raw, cfg)
    warnings = [f"column '{a}' used as '{b}'" for a, b in sorted(renamed.items())]
    if d.date_col not in raw.columns and d.default_as_of_date:
        raw = raw.assign(**{d.date_col: d.default_as_of_date})
        warnings.append(f"no '{d.date_col}' column: every row valued as of {d.default_as_of_date}")
    has_tenor = d.tenor_col in raw.columns
    required = [c for c in d.required if not (c == d.maturity_col and has_tenor)]
    missing = [c for c in required if c not in raw.columns]
    if missing:
        hint = (f" (for a single-date file use --set data.default_as_of_date=YYYY-MM-DD)"
                if d.date_col in missing else "")
        raise DataValidationError(f"missing required column(s): {', '.join(missing)}{hint}")
    if len(raw) == 0:
        raise DataValidationError("input file has a header but no data rows")

    added: list[str] = []
    for col in d.optional_numeric + d.categorical:
        if col not in raw.columns:
            raw = raw.assign(**{col: np.nan})
            added.append(col)
            warnings.append(f"optional column '{col}' missing: treated as all-missing")

    out = pd.DataFrame(index=pd.RangeIndex(len(raw)))
    out["_row"] = np.arange(len(raw), dtype=np.int64)
    ids = raw[d.id_col].astype("string").str.strip()
    out["bond_id"] = ids.fillna("").astype(str)
    has_maturity = d.maturity_col in raw.columns
    has_last_trade = d.last_trade_date_col in raw.columns
    date_cols = [raw[c] for c in (d.date_col, d.maturity_col, d.last_trade_date_col) if c in raw.columns]
    dayfirst = infer_dayfirst(date_cols, d.date_order)

    def parse(s: pd.Series) -> pd.Series:
        return pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)

    out["as_of"] = parse(raw[d.date_col])
    out["maturity"] = parse(raw[d.maturity_col]) if has_maturity else pd.Series(pd.NaT, index=out.index)
    if has_tenor:  # fill missing maturities from a years-to-maturity column
        years = pd.to_numeric(raw[d.tenor_col], errors="coerce")
        from_tenor = out["as_of"] + pd.to_timedelta((years * 365.25).round(), unit="D")
        n_filled = int((out["maturity"].isna() & from_tenor.notna()).sum())
        out["maturity"] = out["maturity"].fillna(from_tenor)
        if n_filled:
            warnings.append(f"{n_filled} maturities derived from '{d.tenor_col}'")
    scale = d.rating_scale
    rmap = {r: float(i) for i, r in enumerate(scale)}
    ratings = raw[d.rating_col].fillna("").astype(str)
    cache = {v: normalize_rating(v, scale) for v in pd.unique(ratings)}  # few distinct strings
    norm = [cache[v] for v in ratings]
    out["rating"] = [r if r is not None else d.unknown_token for r in norm]
    out["rating_ord"] = np.array([rmap[r] if r is not None else np.nan for r in norm], dtype=np.float64)
    coupon = pd.to_numeric(raw[d.coupon_col], errors="coerce").astype(float)
    c_scale = coupon_scale(coupon, d.coupon_units)
    out["coupon"] = coupon * c_scale
    out.loc[~np.isfinite(out["coupon"]) | (out["coupon"] < 0), "coupon"] = np.nan
    price = pd.to_numeric(raw[d.target_col], errors="coerce").astype(float)
    p = cfg.pricing
    p_scale = price_scale(price, p.face_value, p.price_units, p.auto_scale_min_log10)
    out["price"] = price * p_scale
    if c_scale != 1.0:
        warnings.append(f"coupons look decimal: multiplied by {c_scale:g} to percent")
    if p_scale != 1.0:
        warnings.append(f"prices rescaled by {p_scale:g} to 'per {p.face_value:g} face'; outputs use input units")
    for col in d.optional_numeric:
        v = pd.to_numeric(raw[col], errors="coerce").astype(float)
        v[~np.isfinite(v) | (v < 0)] = np.nan
        out[col] = v
    if has_last_trade and out[d.staleness_col].isna().all():
        stale = (out["as_of"] - parse(raw[d.last_trade_date_col])).dt.days.astype(float)
        out[d.staleness_col] = stale.where(stale >= 0)
        warnings.append(f"'{d.staleness_col}' derived from '{d.last_trade_date_col}'")
    for col in d.categorical:
        out[col] = _normalize_category(raw[col], d.unknown_token)

    out["row_valid"] = out["as_of"].notna() & (out["bond_id"] != "")
    out["label_valid"] = (
        out["row_valid"]
        & out["maturity"].notna()
        & np.isfinite(out["price"])
        & (out["price"] > 0)
    )
    out, n_dup = deduplicate(out)
    report = ValidationReport(
        n_rows=int(len(raw)),
        n_invalid_rows=int((~out["row_valid"]).sum()),
        n_labelled=int(out["label_valid"].sum()),
        n_unlabelled=int((~out["label_valid"]).sum()),
        n_duplicates_dropped=n_dup,
        n_unknown_rating=int(out["rating_ord"].isna().sum()),
        added_missing_columns=added,
        renamed_columns=renamed,
        dates_dayfirst=dayfirst,
        coupon_scale=c_scale,
        price_scale=p_scale,
    )
    return CleanFrame(df=out.reset_index(drop=True), report=report, warnings=warnings)


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop duplicates deterministically and independently of input row order.

    * Labelled rows: one row per (bond_id, as_of); among conflicting duplicates the one with
      the smallest canonical sort key (all content columns, then price) is kept.
    * Unlabelled valid rows: one row per bond_id (we price each bond once), keeping the
      latest ``as_of`` with the same canonical tie-break. The kept row inherits the
      *earliest* input position of that bond so output order follows first appearance.
    * Invalid rows are never merged (each gets its own fallback output).
    """
    content = [c for c in df.columns if c not in ("_row", "row_valid", "label_valid")]
    key = df[content[0]].astype(str)
    for c in content[1:]:  # column-wise concatenation: no Python call per row
        key = key + "\x1f" + df[c].astype(str)
    work = df.assign(_key=key)
    lab = work[work["label_valid"]].sort_values(["bond_id", "as_of", "_key"], kind="mergesort")
    lab = lab.drop_duplicates(["bond_id", "as_of"], keep="first")
    unl = work[~work["label_valid"] & work["row_valid"]]
    first_pos = unl.groupby("bond_id")["_row"].min()
    unl = unl.sort_values(["bond_id", "as_of", "_key"], ascending=[True, False, True], kind="mergesort")
    unl = unl.drop_duplicates(["bond_id"], keep="first")
    unl = unl.assign(_row=unl["bond_id"].map(first_pos).astype(np.int64))
    bad = work[~work["row_valid"]]
    kept = pd.concat([lab, unl, bad]).sort_values("_row", kind="mergesort").drop(columns="_key")
    return kept, int(len(df) - len(kept))
