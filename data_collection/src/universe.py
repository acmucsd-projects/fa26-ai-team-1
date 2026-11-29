"""Point-in-time S&P 500 Information Technology universe from WRDS.

Tables (names and fields checked in the WRDS data dictionary 2026-11-29):
  crsp_a_indexes.dsp500list_v2  S&P 500 membership spells by PERMNO (mbrstartdt, mbrenddt)
  crsp_a_ccm.ccmxpf_lnkhist     CRSP PERMNO <-> Compustat GVKEY link history
  crsp_a_ccm.comphist           Compustat company header history: hgsector (GICS sector), hcik (CIK),
                                valid from hchgdt to hchgenddt
A firm is in the universe on day d if, on d, it is an S&P 500 member AND its historical GICS sector
is 45 (Information Technology). Each output row is one spell where all three tables agree.
Link filter linktype in (LU, LC) and linkprim in (P, C) follows Tidy Finance (CCM chapter).
NOTES: comphist starts in 2007 (earliest hchgdt 2007-04-14). hgsector is Compustat's GICS for the
company, which may differ on some days from the classification S&P uses inside the index.
CRSP updates dsp500list_v2 once a year; members still in the index carry the last update date as mbrenddt.
"""
import pandas as pd

IT_SECTOR = "45"

SPELLS_SQL = """
SELECT sp.permno, ch.gvkey, ch.hcik AS cik, ch.hconm AS company,
       GREATEST(sp.mbrstartdt, ln.linkdt, ch.hchgdt) AS start_date,
       LEAST(sp.mbrenddt, COALESCE(ln.linkenddt, CURRENT_DATE), COALESCE(ch.hchgenddt, CURRENT_DATE)) AS end_date
FROM crsp_a_indexes.dsp500list_v2 AS sp
JOIN crsp_a_ccm.ccmxpf_lnkhist AS ln
  ON ln.lpermno = sp.permno
 AND ln.linktype IN ('LU', 'LC') AND ln.linkprim IN ('P', 'C')
JOIN crsp_a_ccm.comphist AS ch
  ON ch.gvkey = ln.gvkey AND ch.hgsector = %(sector)s
WHERE GREATEST(sp.mbrstartdt, ln.linkdt, ch.hchgdt)
   <= LEAST(sp.mbrenddt, COALESCE(ln.linkenddt, CURRENT_DATE), COALESCE(ch.hchgenddt, CURRENT_DATE))
  AND sp.mbrenddt >= %(start)s AND sp.mbrstartdt <= %(end)s
"""


def it_spells(db, start, end, sector=IT_SECTOR):
    """One row per (permno, gvkey, cik) spell inside S&P 500 IT, overlapping [start, end]."""
    sp = db.raw_sql(SPELLS_SQL, params={"sector": sector, "start": start, "end": end})
    sp["cik"] = pd.to_numeric(sp["cik"], errors="coerce").astype("Int64")  # hcik is text
    for c in ["start_date", "end_date"]:
        sp[c] = pd.to_datetime(sp[c])
    return sp.sort_values(["permno", "start_date"]).reset_index(drop=True)


def last_ticker(db, permnos):
    """Latest CRSP ticker for each PERMNO (only used as a readable label and for EDGAR file names)."""
    q = ("SELECT permno, ticker, secinfoenddt FROM crsp_a_stock.stksecurityinfohist "
         "WHERE permno IN %(p)s AND ticker IS NOT NULL")
    t = db.raw_sql(q, params={"p": tuple(int(p) for p in permnos)})
    return t.sort_values("secinfoenddt").groupby("permno")["ticker"].last()


def in_spells(events, spells):
    """Keep events whose acceptance date (ET) falls inside a spell of the same CIK."""
    day = pd.to_datetime(events["accepted_et"].astype(str).str[:10])
    ev = events.assign(_day=day, _row=range(len(events)))
    m = ev.merge(spells[["cik", "start_date", "end_date"]], on="cik")
    keep = m.loc[(m["_day"] >= m["start_date"]) & (m["_day"] <= m["end_date"]), "_row"].unique()
    return events.iloc[sorted(keep)].reset_index(drop=True)
