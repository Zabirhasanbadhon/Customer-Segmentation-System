"""CustomerSeg AI desktop interface."""
import logging, queue, threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import customtkinter as ctk
import joblib, pandas as pd
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import core

logging.basicConfig(filename=core.ROOT / "app.log", level=logging.ERROR, format="%(asctime)s %(message)s")
G, DARK, BG, WHITE, TEXT = "#16A36A", "#087443", "#F7FAF8", "#FFFFFF", "#1F2937"
ALGOS = ["K-Means", "Hierarchical", "DBSCAN"]

def button(parent, text, cmd, **kw):
    kw = {"fg_color": G, "hover_color": DARK, "corner_radius": 10, **kw}
    return ctk.CTkButton(parent, text=text, command=cmd, **kw)

def label(parent, text, size=13, bold=False, color=TEXT):
    w = ctk.CTkLabel(parent, text=text, text_color=color, justify="left", wraplength=850,
                     font=("Segoe UI", size, "bold" if bold else "normal"))
    w.pack(anchor="w", padx=12, pady=4)
    return w

def row(parent):
    f = ctk.CTkFrame(parent, fg_color="transparent")
    f.pack(fill="x", padx=6, pady=5)
    return f

class Table(ctk.CTkFrame):
    """Searchable, sortable, paginated table; item ids are DataFrame positions."""
    def __init__(self, parent, df, on_open=None):
        super().__init__(parent, fg_color=WHITE)
        self.pack(fill="x", padx=12, pady=8)
        self.df = self.view = df.reset_index(drop=True)
        self.page, self.asc = 0, True
        top = row(self)
        self.q = ctk.CTkEntry(top, placeholder_text="Search all columns", width=260)
        self.q.pack(side="left")
        self.q.bind("<KeyRelease>", lambda e: self.search())
        button(top, "Next", lambda: self.turn(1), width=70).pack(side="right", padx=3)
        button(top, "Previous", lambda: self.turn(-1), width=70).pack(side="right")
        self.info = ctk.CTkLabel(top, text="")
        self.info.pack(side="right", padx=10)
        ids = [str(i) for i in range(len(df.columns))]
        self.tree = ttk.Treeview(self, columns=ids, show="headings", height=15)
        for i, c in zip(ids, df.columns):
            self.tree.heading(i, text=c, command=lambda c=c: self.sort(c))
            self.tree.column(i, width=130, stretch=False)
        bar = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        self.tree.configure(xscrollcommand=bar.set)
        self.tree.pack(fill="x")
        bar.pack(fill="x")
        if on_open:
            self.tree.bind("<Double-1>", lambda e: self.selected() and on_open(self.selected()[0]))
        self.draw()

    def search(self):
        text = self.q.get().lower()
        mask = self.df.astype(str).apply(lambda s: s.str.lower().str.contains(text, regex=False)).any(axis=1)
        self.view, self.page = self.df[mask], 0
        self.draw()

    def sort(self, c):
        self.asc = not self.asc
        self.view = self.view.sort_values(c, ascending=self.asc, key=None if core.NUM(self.view[c]) else lambda s: s.astype(str))
        self.draw()

    def turn(self, d):
        self.page += d
        self.draw()

    def draw(self):
        pages = max(1, (len(self.view) + 49) // 50)
        self.page = min(max(self.page, 0), pages - 1)
        self.tree.delete(*self.tree.get_children())
        for i, values in self.view.iloc[self.page * 50:(self.page + 1) * 50].iterrows():
            self.tree.insert("", "end", iid=str(i), values=["" if pd.isna(v) else v for v in values])
        self.info.configure(text=f"{len(self.view)} records, page {self.page + 1}/{pages}")

    def selected(self):
        return [int(i) for i in self.tree.selection()]

class App(ctk.CTk):
    def __init__(self):
        super().__init__(fg_color=BG)
        self.title("Customer Segmentation System")
        self.geometry("1280x800")
        self.after(100, lambda: self.state("zoomed") if self.tk.call("tk", "windowingsystem") == "win32" else None)
        self.df = self.result = self.summary = self.bundle = self.run_id = None
        self.name, self.busy = "", False
        ttk.Style().theme_use("clam")
        ttk.Style().configure("Treeview", rowheight=28)
        side = ctk.CTkFrame(self, width=220, fg_color=WHITE, corner_radius=0)
        side.pack(side="left", fill="y")
        label(side, "      ZaBir HaSan", 21, True, DARK)
        self.nav = {}
        for n in ("Dashboard", "Dataset", "Segmentation", "Customers", "Analytics", "Reports"):
            self.nav[n] = button(side, n, lambda n=n: self.show(n), width=190, height=40, anchor="w")
            self.nav[n].pack(padx=15, pady=4)
        self.progress = ctk.CTkProgressBar(side, mode="indeterminate", progress_color=G, width=180)
        self.content = None
        try:
            saved = core.last_run()
            if saved:
                (self.run_id, self.name, path), self.result = saved
                self.df = self.result.drop(columns="Segment")
                self.summary = core.profile(self.df, pd.factorize(self.result["Segment"])[0])[1]
                self.summary["Segment"] = pd.factorize(self.result["Segment"])[1]
                self.summary["Strategy"] = [core.STRATEGY.get(s.split()[0], core.STRATEGY["Segment"]) for s in self.summary["Segment"]]
                self.bundle = joblib.load(path)
        except Exception as e:
            self.report_callback_exception(type(e), e, e.__traceback__)
        self.show("Dashboard")

    def report_callback_exception(self, kind, error, tb):
        logging.error("Error", exc_info=(kind, error, tb))
        messagebox.showerror("Customer Segmentation System", str(error))

    def show(self, name):
        if self.content:
            self.content.destroy()
        self.page = name
        for n, b in self.nav.items():
            b.configure(fg_color=G if n == name else WHITE, text_color=WHITE if n == name else TEXT)
        self.content = ctk.CTkScrollableFrame(self, fg_color=BG)
        self.content.pack(side="right", fill="both", expand=True, padx=12, pady=8)
        label(self.content, name, 28, True, DARK)
        if name != "Dashboard" and self.df is None:
            label(self.content, "No dataset yet. Load one from the Dashboard or here.")
            if name != "Dataset":
                return
        if name in ("Analytics", "Reports") and self.result is None:
            return label(self.content, "Train a model on the Segmentation page first.")
        getattr(self, name.lower())(self.content)

    def background(self, work, done):
        if self.busy:
            return messagebox.showinfo("Please wait", "Another task is running.")
        self.busy, q = True, queue.Queue()
        self.progress.pack(pady=20)
        self.progress.start()
        def job():
            try:
                q.put((True, work()))
            except Exception as e:
                q.put((False, e))
        def poll():
            if q.empty():
                return self.after(100, poll)
            self.busy = False
            self.progress.stop()
            self.progress.pack_forget()
            ok, value = q.get()
            if ok:
                done(value)
            else:
                self.report_callback_exception(type(value), value, value.__traceback__)
        threading.Thread(target=job, daemon=True).start()
        poll()

    def set_data(self, df, name):
        self.df, self.name = df, name
        self.result = self.summary = self.bundle = self.run_id = None
        self.show("Dataset")

    def upload(self):
        path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.xlsx *.xls")])
        if path:
            self.background(lambda: core.load(path), lambda d: self.set_data(d, Path(path).name))

    def sources(self, c):
        f = row(c)
        button(f, "Upload CSV / Excel", self.upload).pack(side="left", padx=5)
        button(f, "Load sample data", lambda: self.set_data(core.sample(), "Synthetic sample data")).pack(side="left")

    def chart(self, parent, fig):
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="x", padx=12, pady=8)

    def dashboard(self, c):
        label(c, f"Welcome. Dataset: {self.name or 'none loaded'}", color="#84918A")
        self.sources(c)
        df = self.result if self.result is not None else self.df
        if df is None:
            return label(c, "Load a dataset to see your customer figures.")
        k, cards = core.keycols(df), row(c)
        high = "-"
        if self.result is not None:
            high = int(df["Segment"].str.startswith("Premium").sum())
        mean = lambda key: f"{df[k[key]].mean():,.1f}" if key in k else "-"
        values = [("Customers", len(df)), ("Segments", df["Segment"].nunique() if self.result is not None else "-"),
                  ("Average income", mean("income")), ("Average spending score", mean("score")),
                  ("Premium customers", high), ("Active model", self.bundle["algo"] if self.bundle else "-")]
        for i, (title, value) in enumerate(values):
            cards.grid_columnconfigure(i % 3, weight=1)
            card = ctk.CTkFrame(cards, fg_color=WHITE, border_color="#E5EDE8", border_width=1, corner_radius=14)
            card.grid(row=i // 3, column=i % 3, sticky="nsew", padx=6, pady=6)
            label(card, str(value), 26, True, DARK)
            label(card, title, color="#84918A")
        if self.bundle:
            label(c, f"Latest training: {self.bundle['trained']}")
        self.chart(c, core.figure(df, "dashboard"))
        label(c, "Newest customer records", 16, True)
        Table(c, df.tail(10).iloc[::-1])

    def dataset(self, c):
        self.sources(c)
        if self.df is None:
            return
        label(c, core.quality(self.df))
        label(c, "Types: " + ", ".join(f"{n} ({t})" for n, t in self.df.dtypes.items()))
        f = row(c)
        button(f, "Clean (duplicates, missing, invalid)", lambda: self.set_data(core.clean(self.df), self.name)).pack(side="left", padx=5)
        button(f, "Download dataset", lambda: self.save(".csv", lambda p: self.df.to_csv(p, index=False))).pack(side="left")
        Table(c, self.df)

    def segmentation(self, c):
        label(c, "Features", 16, True)
        box, checks = row(c), {}
        for i, name in enumerate(core.features(self.df)):
            checks[name] = ctk.BooleanVar(value=core.NUM(self.df[name]))
            ctk.CTkCheckBox(box, text=name, variable=checks[name], fg_color=G).grid(row=i // 4, column=i % 4, sticky="w", padx=8, pady=4)
        f, g = row(c), row(c)
        algo = ctk.CTkOptionMenu(f, values=ALGOS, fg_color=G, button_color=DARK)
        algo.pack(side="left", padx=5)
        link = ctk.CTkOptionMenu(f, values=["ward", "complete", "average", "single"], fg_color=G, button_color=DARK)
        link.pack(side="left")
        entries = {}
        for key, text, default in (("k", "Clusters", 4), ("seed", "Seed", 42), ("iter", "Iterations", 300), ("eps", "Epsilon", .8), ("min", "Min samples", 5)):
            ctk.CTkLabel(g, text=text).pack(side="left", padx=4)
            entries[key] = ctk.CTkEntry(g, width=60)
            entries[key].insert(0, str(default))
            entries[key].pack(side="left")

        def inputs():
            p = {k: (float if k == "eps" else int)(e.get()) for k, e in entries.items()}
            p["linkage"] = link.get()
            return [n for n, v in checks.items() if v.get()], p

        def trained(out):
            result, summary, bundle = out
            self.run_id = core.save_run(self.name, result, bundle)
            self.result, self.summary, self.bundle = result, summary, bundle
            self.show("Segmentation")

        def run():
            feats, p = inputs()
            df, name = self.df.copy(), algo.get()
            self.background(lambda: core.train(df, feats, name, p), trained)

        def compare():
            feats, p = inputs()
            df = self.df.copy()
            def work():
                found, errors = [], []
                for a in ALGOS:
                    try:
                        out = core.train(df, feats, a, p)
                        noise = (out[0]["Segment"] == "Noise / Outliers").mean()
                        found.append((a, out[2]["metrics"], noise))
                    except ValueError as e:
                        errors.append(f"{a}: {e}")
                return found, errors
            def done(res):
                found, errors = res
                lines = [f"{a}: silhouette {m.get('Silhouette', float('nan')):.3f}, Davies-Bouldin "
                         f"{m.get('Davies-Bouldin', float('nan')):.3f}, noise {n:.0%}" for a, m, n in found]
                valid = [x for x in found if "Silhouette" in x[1]]
                if valid:
                    best = max(valid, key=lambda x: x[1]["Silhouette"] * (1 - x[2]))
                    lines.append(f"Suggested: {best[0]} (silhouette weighted by non-noise share)")
                    if self.page == "Segmentation":
                        algo.winfo_exists() and algo.set(best[0])
                messagebox.showinfo("Comparison", "\n".join(lines + errors))
            self.background(work, done)

        def elbow():
            feats, p = inputs()
            df = self.df.copy()
            def done(data):
                if not data:
                    raise ValueError("Not enough distinct records.")
                win = ctk.CTkToplevel(self)
                win.title("Elbow and silhouette analysis")
                ks, inertia, sil = zip(*data)
                fig = Figure(figsize=(9, 4), layout="constrained")
                for i, (title, values) in enumerate((("Elbow (inertia)", inertia), ("Silhouette", sil)), 1):
                    ax = fig.add_subplot(1, 2, i)
                    ax.plot(ks, values, "o-", color=G)
                    ax.set_title(title)
                self.chart(win, fig)
            self.background(lambda: core.elbow(df, feats, p["seed"]), done)

        def load_model():
            path = filedialog.askopenfilename(initialdir=core.MODELS, filetypes=[("Model", "*.joblib")])
            if not path:
                return
            bundle = joblib.load(path)
            result = self.df.copy()
            result["Segment"] = core.assign(bundle, self.df)
            summary = core.profile(self.df, pd.factorize(result["Segment"])[0])[1]
            names = pd.factorize(result["Segment"])[1]
            summary["Segment"] = names
            summary["Strategy"] = [core.STRATEGY.get(s.split()[0], core.STRATEGY["Segment"]) for s in names]
            self.run_id = core.save_run(self.name, result, bundle)
            self.result, self.summary, self.bundle = result, summary, bundle
            self.show("Segmentation")

        def delete_model():
            path = filedialog.askopenfilename(initialdir=core.MODELS, filetypes=[("Model", "*.joblib")])
            if path and messagebox.askyesno("Delete model", f"Delete {Path(path).name}?"):
                Path(path).unlink()

        h = row(c)
        for text, cmd in (("Train", run), ("Compare algorithms", compare), ("Elbow analysis", elbow),
                          ("Load model", load_model), ("Delete model", delete_model)):
            button(h, text, cmd).pack(side="left", padx=5)
        if self.result is None:
            return
        b = self.bundle
        if b:
            label(c, f"{b['algo']}, trained {b['trained']}\nFeatures: {', '.join(b['feats'])}\n"
                     f"Preprocessing: median imputation, StandardScaler, one-hot encoding\nParameters: {b['params']}", bold=True)
            label(c, " | ".join(f"{k}: {v:,.3f}" for k, v in b["metrics"].items()) or "Metrics need at least 2 clusters.", 15, True, DARK)
        for _, r in self.summary.iterrows():
            card = ctk.CTkFrame(c, fg_color=WHITE, corner_radius=14)
            card.pack(fill="x", padx=12, pady=5)
            label(card, f"{r['Segment']} ({r['Customers']} customers)", 17, True, DARK)
            label(card, "\n".join(f"{k}: {v}" for k, v in r.items() if k not in ("Segment", "Customers") and pd.notna(v)))

    def customers(self, c):
        data = self.result if self.result is not None else self.df
        f, g = row(c), row(c)
        segs = ["All segments"] + (sorted(data["Segment"].unique()) if "Segment" in data else [])
        seg = ctk.CTkOptionMenu(f, values=segs, fg_color=G, button_color=DARK)
        seg.pack(side="left", padx=5)
        nums = list(data.select_dtypes("number").columns) or ["-"]
        column = ctk.CTkOptionMenu(f, values=nums, fg_color=G, button_color=DARK)
        column.pack(side="left")
        low, high = (ctk.CTkEntry(f, placeholder_text=t, width=80) for t in ("Min", "Max"))
        low.pack(side="left", padx=5)
        high.pack(side="left")
        holder = ctk.CTkFrame(c, fg_color="transparent")
        table = None

        def apply():
            nonlocal table
            d = data.reset_index(drop=True)
            if seg.get() != segs[0]:
                d = d[d["Segment"] == seg.get()]
            if column.get() != "-":
                if low.get(): d = d[d[column.get()] >= float(low.get())]
                if high.get(): d = d[d[column.get()] <= float(high.get())]
            if table: table.destroy()
            table = Table(holder, d, lambda i: self.customer(data, d.index[i]))
            table.keys = d.index

        def chosen():
            ids = [int(table.keys[i]) for i in table.selected()]
            if not ids:
                raise ValueError("Select a customer row first.")
            return ids

        def delete():
            ids = chosen()
            if messagebox.askyesno("Delete", f"Delete {len(ids)} customer(s)?"):
                self.commit(data.reset_index(drop=True).drop(ids))

        def export():
            ids = table.selected()
            out = table.view.loc[ids] if ids else table.view
            self.save(".csv", lambda p: out.to_csv(p, index=False))

        button(f, "Apply filter", apply, width=100).pack(side="left", padx=5)
        for text, cmd in (("Add", lambda: self.editor(data, None)), ("Edit", lambda: self.editor(data, chosen()[0])),
                          ("View profile", lambda: self.customer(data, chosen()[0])), ("Delete", delete), ("Export", export)):
            button(g, text, cmd, width=110, **({"fg_color": "#EF4444"} if text == "Delete" else {})).pack(side="left", padx=5)
        holder.pack(fill="x")
        apply()

    def commit(self, df):
        df = pd.DataFrame(df.to_dict("records"), columns=df.columns)
        if df.empty:
            raise ValueError("At least one customer must remain.")
        if self.result is not None:
            core.save_customers(self.run_id, df)
            self.result, self.df = df, df.drop(columns="Segment")
            names = df["Segment"].unique()
            self.summary = core.profile(self.df, pd.factorize(df["Segment"])[0])[1]
            self.summary["Segment"] = names
            self.summary["Strategy"] = [core.STRATEGY.get(s.split()[0], core.STRATEGY["Segment"]) for s in names]
        else:
            self.df = df
        self.show("Customers")

    def editor(self, data, index):
        win = ctk.CTkToplevel(self)
        win.title("Customer")
        win.geometry("420x600")
        win.after(100, win.grab_set)
        box = ctk.CTkScrollableFrame(win)
        box.pack(fill="both", expand=True)
        entries = {}
        for name in self.df.columns:
            label(box, name)
            entries[name] = ctk.CTkEntry(box, width=300)
            entries[name].pack(padx=12)
            if index is not None and pd.notna(data.iloc[index][name]):
                entries[name].insert(0, str(data.iloc[index][name]))

        def save():
            record = {}
            for name, e in entries.items():
                v = e.get().strip()
                if v and core.NUM(self.df[name]):
                    v = float(v)
                    if not 0 <= v < float("inf"):
                        raise ValueError(f"{name} must be a non-negative number.")
                record[name] = None if v == "" else v
                if norm_id(name) and (not v or ((self.df[name].astype(str) == str(v)) & (self.df.reset_index(drop=True).index != index)).any()):
                    raise ValueError(f"{name} is required and must be unique.")
            if self.bundle and self.result is not None:
                record["Segment"] = core.assign(self.bundle, pd.DataFrame([record]))[0]
            records = data.to_dict("records")
            if index is None:
                records.append(record)
            else:
                records[index] = record
            win.destroy()
            self.commit(pd.DataFrame(records, columns=data.columns))

        norm_id = lambda n: core.norm(n) in ("customerid", "id")
        button(win, "Save customer", save).pack(pady=10)

    def customer(self, data, index):
        r = data.iloc[index]
        win = ctk.CTkToplevel(self)
        win.title("Customer profile")
        win.geometry("850x700")
        box = ctk.CTkScrollableFrame(win, fg_color=BG)
        box.pack(fill="both", expand=True)
        label(box, "\n".join(f"{k}: {'unavailable' if pd.isna(v) else v}" for k, v in r.items()), 14)
        k = core.keycols(data)
        missing = [n for n in ("age", "income", "score", "freq", "amount", "recency", "clv") if n not in k]
        if missing:
            label(box, "Unavailable in this dataset: " + ", ".join(missing), color="#84918A")
        if "Segment" not in data:
            return
        label(box, "Recommendation: " + core.STRATEGY.get(r["Segment"].split()[0], core.STRATEGY["Segment"]), 14, True, DARK)
        if k:
            fig = Figure(figsize=(8, 2.6 * ((len(k) + 2) // 3)), layout="constrained")
            peers = data[data["Segment"] == r["Segment"]]
            for i, c in enumerate(k.values(), 1):
                ax = fig.add_subplot((len(k) + 2) // 3, 3, i)
                ax.bar(["Customer", "Segment", "All"], [r[c], peers[c].mean(), data[c].mean()], color=core.GREENS[:3])
                ax.set_title(c, fontsize=9)
            self.chart(box, fig)

    def analytics(self, c):
        holder = ctk.CTkFrame(c, fg_color="transparent")
        def draw(choice):
            for w in holder.winfo_children():
                w.destroy()
            d = self.result if choice == "All segments" else self.result[self.result["Segment"] == choice]
            points = core.pca(self.bundle, d) if self.bundle and len(d) > 1 else None
            self.chart(holder, core.figure(d, "analytics", points))
        ctk.CTkOptionMenu(c, values=["All segments"] + sorted(self.result["Segment"].unique()),
                          command=draw, fg_color=G, button_color=DARK).pack(anchor="w", padx=12)
        holder.pack(fill="x")
        draw("All segments")

    def save(self, ext, writer):
        path = filedialog.asksaveasfilename(defaultextension=ext, filetypes=[(ext, "*" + ext)])
        if path:
            writer(path)
            messagebox.showinfo("Saved", f"Saved to {path}")

    def reports(self, c):
        label(c, f"Export the segmentation of {self.name}.")
        metrics = self.bundle["metrics"] if self.bundle else {}
        def pdf():
            if not self.bundle:
                raise ValueError("The model file is missing. Train again before exporting a PDF.")
            self.save(".pdf", lambda p: core.export_pdf(p, self.name, self.result, self.summary, self.bundle))
        for text, cmd in (("Export PDF report", pdf),
                          ("Export Excel workbook", lambda: self.save(".xlsx", lambda p: core.export_excel(p, self.result, self.summary, metrics))),
                          ("Export CSV results", lambda: self.save(".csv", lambda p: self.result.to_csv(p, index=False)))):
            button(c, text, cmd, width=260, height=42).pack(anchor="w", padx=12, pady=6)
        label(c, "For one segment's CSV, filter it on the Customers page and choose Export.")

if __name__ == "__main__":
    ctk.set_appearance_mode("light")
    App().mainloop()
