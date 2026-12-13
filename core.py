"""Data, machine learning, persistence and export logic (no GUI code)."""
import io, json, re, sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
import joblib, numpy as np, pandas as pd, seaborn as sns
from matplotlib.figure import Figure
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent
DATA, MODELS = ROOT / "data", ROOT / "models"
for folder in (DATA, MODELS):
    folder.mkdir(exist_ok=True)
GREENS = ["#16A36A", "#087443", "#7DD3A8", "#F59E0B", "#84918A", "#EF4444", "#B7E4CC", "#1F2937"]
NUM = pd.api.types.is_numeric_dtype

def norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())

def col(df, *keys, numeric=True):
    for key in keys:
        for c in df.columns:
            n = norm(c)
            if (n == key if key in ("age", "sex") else key in n) and (not numeric or NUM(df[c])):
                return c

def sample(n=600):
    """Synthetic sample data."""
    r = np.random.default_rng(42)
    g = r.integers(0, 4, n)
    pick = lambda means, sd: r.normal(np.array(means)[g], sd)
    freq = pick([30, 8, 18, 5], 3).clip(1).round()
    return pd.DataFrame({
        "CustomerID": [f"SYN{i:04}" for i in range(1, n + 1)],
        "Gender": r.choice(["Female", "Male"], n),
        "Age": pick([38, 46, 27, 54], 6).clip(18, 80).round(),
        "Annual Income": pick([95000, 85000, 40000, 32000], 7000).clip(12000).round(),
        "Spending Score": pick([82, 25, 70, 22], 8).clip(1, 100).round(),
        "Purchase Frequency": freq,
        "Total Purchase Amount": (freq * pick([220, 150, 70, 55], 12).clip(10)).round(2)})

def load(path):
    path = Path(path)
    if path.suffix.lower() not in (".csv", ".xlsx", ".xls"):
        raise ValueError("Choose a CSV, XLSX or XLS file.")
    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)
    if df.empty or len(df.columns) < 2:
        raise ValueError("The file needs at least 2 columns and 1 row.")
    df.columns = df.columns.astype(str)
    for c in df.select_dtypes(["datetime", "datetimetz"]):
        df[c] = df[c].astype(str)
    return df.drop(columns="Segment", errors="ignore")

def quality(df):
    num = df.select_dtypes("number")
    return (f"{len(df)} rows, {len(df.columns)} columns | missing {int(df.isna().sum().sum())} | "
            f"duplicates {int(df.duplicated().sum())} | negative/infinite {int(((num < 0) | np.isinf(num)).sum().sum())}")

def clean(df):
    df = df.drop_duplicates().reset_index(drop=True)
    for c in df.columns:
        if NUM(df[c]):
            s = df[c].mask((df[c] < 0) | np.isinf(df[c]))
            df[c] = s.fillna(s.median())
        else:
            mode = df[c].mode()
            df[c] = df[c].fillna(mode.iloc[0] if len(mode) else "Unknown")
    return df

def features(df):
    return [c for c in df.columns
            if not (norm(c).endswith("id") or norm(c) in ("name", "email", "phone", "segment"))
            and df[c].notna().any() and (NUM(df[c]) or df[c].nunique() <= 20)]

def frame(df, feats, num):
    X = df[feats].copy()
    for c in feats:
        if c in num:
            X[c] = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            X[c] = X[c].fillna("Unknown").astype(str)
    return X

def prepare(df, feats):
    if not feats:
        raise ValueError("Select at least one feature.")
    num = [c for c in feats if NUM(df[c])]
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [c for c in feats if c not in num])])
    X = prep.fit_transform(frame(df, feats, num))
    return prep, num, X

def scores(X, labels):
    m = labels != -1
    k = len(set(labels[m]))
    if not 2 <= k < m.sum():
        return {}
    return {"Silhouette": float(silhouette_score(X[m], labels[m])),
            "Davies-Bouldin": float(davies_bouldin_score(X[m], labels[m])),
            "Calinski-Harabasz": float(calinski_harabasz_score(X[m], labels[m]))}

def train(df, feats, algo, p):
    if len(df) > 20000 and algo != "K-Means":
        raise ValueError("Use K-Means above 20,000 rows.")
    prep, num, X = prepare(df, feats)
    distinct = len(np.unique(X, axis=0))
    if distinct < 3:
        raise ValueError("Need at least 3 distinct records.")
    if algo != "DBSCAN" and not 2 <= p["k"] < distinct:
        raise ValueError(f"Clusters must be between 2 and {distinct - 1}.")
    if algo == "K-Means":
        model = KMeans(p["k"], random_state=p["seed"], max_iter=p["iter"], n_init=10)
    elif algo == "Hierarchical":
        model = AgglomerativeClustering(n_clusters=p["k"], linkage=p["linkage"])
    else:
        model = DBSCAN(eps=p["eps"], min_samples=p["min"])
    labels = model.fit_predict(X)
    metrics = scores(X, labels)
    if algo == "K-Means":
        metrics["Inertia"] = float(model.inertia_)
    names, summary = profile(df, labels)
    result = df.copy()
    result["Segment"] = [names[x] for x in labels]
    centers = {names[x]: X[labels == x].mean(axis=0) for x in set(labels) if x != -1}
    if not centers:
        raise ValueError("DBSCAN marked everything as noise. Increase epsilon or lower min samples.")
    bundle = dict(prep=prep, num=num, feats=feats, centers=centers, algo=algo, params=p,
                  metrics=metrics, trained=f"{datetime.now():%Y-%m-%d %H:%M:%S}")
    return result, summary, bundle

def assign(bundle, df):
    """Nearest segment centre in the saved preprocessing space."""
    missing = set(bundle["feats"]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset lacks: {', '.join(missing)}")
    X = bundle["prep"].transform(frame(df, bundle["feats"], bundle["num"]))
    names = list(bundle["centers"])
    dist = np.stack([((X - bundle["centers"][n]) ** 2).sum(axis=1) for n in names], axis=1)
    return [names[i] for i in dist.argmin(axis=1)]

def elbow(df, feats, seed):
    X = prepare(df, feats)[2]
    out = []
    for k in range(2, min(11, len(np.unique(X, axis=0)))):
        m = KMeans(k, random_state=seed, n_init=10).fit(X)
        out.append((k, m.inertia_, silhouette_score(X, m.labels_)))
    return out

STRATEGY = {
    "Premium": "VIP tier, early access and premium bundles.",
    "Loyal": "Reward points, referrals and subscriptions.",
    "Potential": "Personalised offers and cross-selling to raise spend.",
    "Budget": "Value packs and seasonal discounts.",
    "At-Risk": "Win-back messages and limited-time incentives.",
    "Average": "Targeted campaigns to lift purchase frequency.",
    "Noise": "Review these outliers individually.",
    "Segment": "Explore this group further before targeting."}

def keycols(df):
    found = dict(age=col(df, "age"), income=col(df, "income"), score=col(df, "spendingscore"),
                 freq=col(df, "frequency"), amount=col(df, "totalpurchase", "totalspend"),
                 recency=col(df, "recency"), clv=col(df, "lifetimevalue"))
    return {k: v for k, v in found.items() if v}

def profile(df, labels):
    k, names, rows, used = keycols(df), {}, [], {}
    for i, x in enumerate(sorted(set(labels)), 1):
        part = df[labels == x]
        def z(key):
            if key not in k or not df[k[key]].std() > 0:
                return 0
            v = (part[k[key]].mean() - df[k[key]].mean()) / df[k[key]].std()
            return 0 if np.isnan(v) else v
        inc, sc, fr, am, rec = map(z, ("income", "score", "freq", "amount", "recency"))
        if x == -1: base = "Noise"
        elif rec > .5 and fr < 0: base = "At-Risk"
        elif inc > .4 and max(sc, am) > .4: base = "Premium"
        elif fr > .5: base = "Loyal"
        elif sc > .4 or inc > .4: base = "Potential"
        elif min(sc, am) < -.4: base = "Budget"
        elif any(c in k for c in ("income", "score", "amount")) and max(map(abs, (inc, sc, am))) <= .4: base = "Average"
        else: base = "Segment"
        used[base] = used.get(base, 0) + 1
        name = f"Segment {i}" if base == "Segment" else base + (" Customers" if base != "Noise" else " / Outliers")
        names[x] = name + (f" {used[base]}" if used[base] > 1 and base != "Segment" else "")
        row = {"Segment": names[x], "Customers": len(part)}
        row.update({f"Avg {c}": round(float(part[c].mean()), 1) for c in k.values()})
        traits = [f"{'high' if v > 0 else 'low'} {t}" for t, v in
                  (("income", inc), ("spending score", sc), ("frequency", fr), ("purchase amount", am), ("recency", rec))
                  if abs(v) > .4]
        row["Characteristics"] = ", ".join(traits) or "close to the overall average"
        row["Strategy"] = STRATEGY[base]
        rows.append(row)
    return names, pd.DataFrame(rows)

def db():
    con = sqlite3.connect(DATA / "customers.db")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS datasets(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS segmentation_runs(id INTEGER PRIMARY KEY, dataset_id INTEGER REFERENCES datasets(id),
      created TEXT, algorithm TEXT, model_path TEXT, metrics TEXT);
    CREATE TABLE IF NOT EXISTS customers(run_id INTEGER REFERENCES segmentation_runs(id), row_no INTEGER,
      data TEXT NOT NULL, PRIMARY KEY(run_id,row_no));""")
    return con

def save_customers(run_id, df):
    rows = json.loads(df.to_json(orient="records"))
    with closing(db()) as con, con:
        con.execute("DELETE FROM customers WHERE run_id=?", (run_id,))
        con.executemany("INSERT INTO customers VALUES(?,?,?)",
                        [(run_id, i, json.dumps(r)) for i, r in enumerate(rows)])

def save_run(name, result, bundle):
    path = MODELS / f"{bundle['algo']}_{datetime.now():%Y%m%d_%H%M%S_%f}.joblib"
    joblib.dump(bundle, path)
    with closing(db()) as con, con:
        ds = con.execute("INSERT INTO datasets(name) VALUES(?)", (name,)).lastrowid
        run = con.execute("INSERT INTO segmentation_runs(dataset_id,created,algorithm,model_path,metrics) VALUES(?,?,?,?,?)",
                          (ds, bundle["trained"], bundle["algo"], str(path), json.dumps(bundle["metrics"]))).lastrowid
    save_customers(run, result)
    return run

def last_run():
    with closing(db()) as con:
        run = con.execute("SELECT r.id,d.name,r.model_path FROM segmentation_runs r JOIN datasets d "
                          "ON d.id=r.dataset_id ORDER BY r.id DESC LIMIT 1").fetchone()
        if not run:
            return None
        rows = con.execute("SELECT data FROM customers WHERE run_id=? ORDER BY row_no", (run[0],)).fetchall()
    return run, pd.DataFrame([json.loads(r[0]) for r in rows])

def figure(df, kind, pca_data=None):
    """Charts built only from columns that exist."""
    k, g = keycols(df), col(df, "gender", "sex", numeric=False)
    seg = "Segment" if "Segment" in df else None
    plots = []
    def add(title, fn, ok=True, polar=False):
        if ok: plots.append((title, fn, polar))
    def scatter(a, b):
        return lambda ax: sns.scatterplot(data=df, x=k[a], y=k[b], hue=seg, palette=GREENS[:df[seg].nunique()] if seg and df[seg].nunique() <= 8 else None, s=14, ax=ax)
    def means(c):
        return lambda ax: df.groupby(seg)[c].mean().plot.barh(ax=ax, color=GREENS[0])
    if seg: add("Segment distribution", lambda ax: ax.pie(df[seg].value_counts(), labels=df[seg].value_counts().index, colors=GREENS, wedgeprops={"width": .4}, textprops={"fontsize": 7}))
    add("Income vs spending", scatter("income", "score") if "income" in k and "score" in k else None, "income" in k and "score" in k)
    if kind == "dashboard":
        if "age" in k: add("Age distribution", lambda ax: sns.histplot(df[k["age"]], ax=ax, color=GREENS[0]))
        spend = k.get("amount") or k.get("score")
        if spend:
            add("Spending analysis", lambda ax: sns.histplot(df[spend], bins=8, ax=ax, color=GREENS[1]))
            if seg: add("Segment comparison", means(spend))
        if g: add("Gender", lambda ax: df[g].value_counts().plot.bar(ax=ax, color=GREENS, rot=0))
    else:
        if "age" in k and "score" in k: add("Age vs spending", scatter("age", "score"))
        for key in ("income", "score", "freq", "clv"):
            if key in k: add(f"Average {k[key]}", means(k[key]))
        cols = list(k.values())
        if len(cols) >= 3:
            def radar(ax):
                m = df.groupby(seg)[cols].mean()
                m = (m - df[cols].min()) / (df[cols].max() - df[cols].min()).replace(0, 1)
                a = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
                for i, (n, v) in enumerate(m.iterrows()):
                    ax.plot(np.r_[a, a[0]], np.r_[v, v.iloc[0]], color=GREENS[i % 8], label=n)
                ax.set_xticks(a, cols, fontsize=6)
            add("Segment radar", radar, polar=True)
        if g: add("Demographics", lambda ax: pd.crosstab(df[seg], df[g]).plot.barh(ax=ax, color=GREENS))
        if pca_data is not None:
            add("PCA clusters", lambda ax: sns.scatterplot(x=pca_data[:, 0], y=pca_data[:, 1], hue=df[seg], s=14, ax=ax))
    rows = max(1, (len(plots) + 1) // 2)
    fig = Figure(figsize=(10, 3.4 * rows), layout="constrained")
    for i, (title, fn, polar) in enumerate(plots, 1):
        ax = fig.add_subplot(rows, 2, i, polar=polar)
        fn(ax)
        ax.set_title(title, color="#087443")
        if ax.get_legend(): ax.legend(fontsize=6)
    return fig

def pca(bundle, df):
    X = bundle["prep"].transform(frame(df, bundle["feats"], bundle["num"]))
    n = min(2, *X.shape)
    P = PCA(n).fit_transform(X)
    return P if n == 2 else np.c_[P, np.zeros(len(P))]

def export_excel(path, df, summary, metrics):
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Customers", index=False)
        summary.to_excel(w, sheet_name="Segment Summary", index=False)
        pd.DataFrame(metrics.items(), columns=["Metric", "Value"]).to_excel(w, sheet_name="Metrics", index=False)

def export_pdf(path, name, df, summary, bundle):
    from xml.sax.saxutils import escape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Image
    st = getSampleStyleSheet()
    P = lambda t, s="BodyText": Paragraph(escape(str(t)), st[s])
    story = [P("CustomerSeg AI Report", "Title"), P(f"Generated {datetime.now():%Y-%m-%d %H:%M}"),
             P("Executive summary", "Heading2"),
             P(f"{len(df)} customers from {name} form {df['Segment'].nunique()} segments. Largest: {df['Segment'].mode()[0]}."),
             P(f"Algorithm: {bundle['algo']}. Features: {', '.join(bundle['feats'])}."),
             P("; ".join(f"{k}: {v:.3f}" for k, v in bundle["metrics"].items()) or "Metrics unavailable.")]
    for _, r in summary.iterrows():
        story.append(P(r["Segment"], "Heading2"))
        story += [P(f"{k}: {v}") for k, v in r.items() if k != "Segment" and pd.notna(v)]
    fig, png = figure(df, "dashboard"), io.BytesIO()
    fig.savefig(png, format="png", dpi=120)
    w, h = fig.get_size_inches()
    scale = min(450 / w, 650 / h)
    story.append(Image(png, width=w * scale, height=h * scale))
    SimpleDocTemplate(str(path)).build(story)
