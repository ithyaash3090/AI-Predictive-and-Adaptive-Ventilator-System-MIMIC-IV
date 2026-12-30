"""Read same-time ventilator observations for retrospective breath simulations."""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.data.extractor import MimicIvExtractor


# Engineering limits for rejecting corrupt chart entries, not clinical targets.
NUMERIC_ITEMS = {
    224685: ("tidal_ml", "mL", 100, 1500),
    224690: ("breaths_min", "insp/min", 4, 60),
    224689: ("spontaneous_breaths_min", "insp/min", 0, 60),
    224738: ("inspiration_s", "sec", 0.1, 5),
    224691: ("charted_flow_l_min", "L/min", 1, 200),
    220339: ("peep", "cmH2O", 0, 30),
    224700: ("total_peep", "cmH2O", 0, 30),
    224695: ("peak_pressure", "cmH2O", 5, 80),
    224696: ("plateau_pressure", "cmH2O", 5, 60),
}
TEXT_ITEMS = {223849: "mode", 229314: "hamilton_mode", 224735: "flow_type", 224692: "flow_shape"}


def pair_observations(rows: pd.DataFrame) -> dict[int, list[dict]]:
    """Keep a stay and chart timestamp together, without cross-filling different breaths."""
    fields = {}
    for item, group in rows.groupby("itemid"):
        group = group.sort_values("storetime", kind="stable").drop_duplicates(
            ["stay_id", "charttime"], keep="last"
        ).set_index(["stay_id", "charttime"])
        valid = group["warning"].fillna(0).eq(0)
        if item in NUMERIC_ITEMS:
            name, unit, low, high = NUMERIC_ITEMS[item]
            values = pd.to_numeric(group["valuenum"], errors="coerce")
            valid &= group["valueuom"].eq(unit) & values.between(low, high)
        else:
            name = TEXT_ITEMS[item]
            values = group["value"]
        fields[name] = values.where(valid)

    if not {"tidal_ml", "breaths_min"} <= fields.keys():
        return {}
    table = pd.DataFrame(fields).dropna(subset=["tidal_ml", "breaths_min"]).sort_index()
    index = {}
    for stay, frame in table.groupby(level="stay_id"):
        observations = []
        for (_, charttime), row in frame.iterrows():
            event = row.dropna().to_dict()
            if str(event.get("mode", "")).lower() == "standby":
                continue
            event["mode"] = event.get("mode") or event.pop("hamilton_mode", None)
            event["charttime"] = charttime
            observations.append(event)
        if observations:
            index[int(stay)] = observations
    return index


@lru_cache(maxsize=1)
def load_ventilator_events() -> dict[int, list[dict]]:
    """Cache the small observation index, discarding unrelated chart rows per chunk."""
    extractor = MimicIvExtractor()
    path = Path(extractor._csv_path(extractor.icu_dir, "chartevents"))
    items = NUMERIC_ITEMS.keys() | TEXT_ITEMS.keys()
    columns = ["stay_id", "charttime", "storetime", "itemid", "value", "valuenum", "valueuom", "warning"]
    with pd.read_csv(path, usecols=columns, chunksize=100_000, dtype={"value": str}) as reader:
        chunks = [chunk[chunk["itemid"].isin(items)] for chunk in reader]
    return pair_observations(pd.concat(chunks, ignore_index=True)) if chunks else {}
