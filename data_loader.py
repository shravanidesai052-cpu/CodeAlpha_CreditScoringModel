def load_german_credit():
    """Fetch UCI Statlog German Credit historical benchmark (UCI ID 144)."""
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=144)
    x = ds.data.features.copy()
    y = ds.data.targets.iloc[:, 0].astype(str).str.strip()
    x["class"] = (y == "1").astype(int)  # UCI: 1=good, 2=bad
    return x
