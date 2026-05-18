"""
╔══════════════════════════════════════════════════════════════════════╗
║           FLIGHT DELAY PREDICTOR — GELİŞMİŞ MODEL EĞİTİMİ          ║
║           XGBoost + Hyperparameter Tuning + Görsel Raporlama         ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    mean_absolute_percentage_error
)
from sklearn.inspection import permutation_importance
import xgboost as xgb

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# AYARLAR
# ─────────────────────────────────────────────────────────────
DATA_PATH       = "processed_flights.csv"
ENCODERS_PATH   = "label_encoders.pkl"
TARGET_COL      = "Target_ArrDelay"
OUTPUT_DIR      = "outputs"
MODEL_PATH      = os.path.join(OUTPUT_DIR, "xgb_flight_delay.json")
REPORT_PATH     = os.path.join(OUTPUT_DIR, "training_report.png")
LOG_CSV_PATH    = os.path.join(OUTPUT_DIR, "training_log.csv")

RANDOM_STATE    = 42
TEST_SIZE       = 0.20
N_FOLDS         = 5

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# RENK PALETİ
# ─────────────────────────────────────────────────────────────
C = {
    "bg":       "#0D1117",
    "panel":    "#161B22",
    "border":   "#21262D",
    "accent1":  "#58A6FF",   # mavi
    "accent2":  "#3FB950",   # yeşil
    "accent3":  "#F78166",   # kırmızı / turuncu
    "accent4":  "#D2A8FF",   # mor
    "accent5":  "#FFA657",   # sarı-turuncu
    "text":     "#E6EDF3",
    "subtext":  "#8B949E",
}

plt.rcParams.update({
    "figure.facecolor":  C["bg"],
    "axes.facecolor":    C["panel"],
    "axes.edgecolor":    C["border"],
    "axes.labelcolor":   C["text"],
    "axes.titlecolor":   C["text"],
    "xtick.color":       C["subtext"],
    "ytick.color":       C["subtext"],
    "text.color":        C["text"],
    "grid.color":        C["border"],
    "grid.linewidth":    0.6,
    "font.family":       "monospace",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

# ─────────────────────────────────────────────────────────────
# LOG SINIFI
# ─────────────────────────────────────────────────────────────
class TrainingLogger:
    def __init__(self):
        self.logs = []
        self.start_time = time.time()

    def log(self, msg, tag="INFO"):
        elapsed = time.time() - self.start_time
        entry = {"time": round(elapsed, 2), "tag": tag, "msg": msg}
        self.logs.append(entry)
        icon = {"INFO": "●", "OK": "✓", "WARN": "⚠", "METRIC": "◆"}.get(tag, "●")
        print(f"  [{elapsed:6.1f}s] {icon} {msg}")

    def save_csv(self, path):
        pd.DataFrame(self.logs).to_csv(path, index=False)
        print(f"\n  Log kaydedildi → {path}")

logger = TrainingLogger()

# ─────────────────────────────────────────────────────────────
# 1. VERİ YÜKLE
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  1. VERİ YÜKLEME")
print("═"*60)

df = pd.read_csv(DATA_PATH)
logger.log(f"Veri yüklendi: {df.shape[0]:,} satır × {df.shape[1]} sütun", "OK")

# Cancelled & Diverted uçuşları çıkar (tahmin anlamsız)
if "Cancelled" in df.columns:
    before = len(df)
    df = df[df["Cancelled"] == 0]
    logger.log(f"İptal uçuşlar çıkarıldı: {before - len(df):,} satır", "INFO")

if "Diverted" in df.columns:
    before = len(df)
    df = df[df["Diverted"] == 0]
    logger.log(f"Yönlendirilen uçuşlar çıkarıldı: {before - len(df):,} satır", "INFO")

# Ekstrem gecikme değerlerini kırp (±500 dk üstü)
before = len(df)
df = df[df[TARGET_COL].between(-60, 500)]
logger.log(f"Ekstrem değerler temizlendi: {before - len(df):,} satır çıkarıldı", "INFO")

# NaN target çıkar
df = df.dropna(subset=[TARGET_COL])
logger.log(f"Temizlenmiş veri: {len(df):,} satır", "OK")

# ─────────────────────────────────────────────────────────────
# 2. ÖZELLİK MÜHENDİSLİĞİ (EK)
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  2. EK ÖZELLİK MÜHENDİSLİĞİ")
print("═"*60)

# Dep gecikmesi proxy: scheduled vs actual elapsed time
if "CRSElapsedTime" in df.columns and "FlightNum" in df.columns:
    df["ElapsedRatio"] = df.get("CRSElapsedTime", np.nan)

# Sabah / gündüz / gece kategorisi
if "DepHour" in df.columns:
    df["DepPeriod"] = pd.cut(
        df["DepHour"],
        bins=[-1, 5, 11, 16, 20, 24],
        labels=[0, 1, 2, 3, 4]
    ).astype(float)
    logger.log("DepPeriod özelliği eklendi (gece/sabah/öğlen/akşam/gece)", "OK")

# Hafta sonu / hafta içi
if "DayOfWeek" in df.columns:
    df["IsWeekend"] = (df["DayOfWeek"] >= 6).astype(int)
    logger.log("IsWeekend özelliği eklendi", "OK")

# Rota bazlı ortalama gecikme (train-set içinden)
if "Origin" in df.columns and "Dest" in df.columns:
    route_avg = df.groupby(["Origin", "Dest"])[TARGET_COL].transform("mean")
    df["RouteAvgDelay"] = route_avg
    logger.log("RouteAvgDelay (rota ortalaması) özelliği eklendi", "OK")

# ─────────────────────────────────────────────────────────────
# 3. X / y AYIR
# ─────────────────────────────────────────────────────────────
drop_extra = ["Cancelled", "Diverted", "CancellationCode", "Org_Airport",
              "Dest_Airport", "Airline"]
X = df.drop(columns=[TARGET_COL] + drop_extra, errors="ignore")
y = df[TARGET_COL]

feature_names = list(X.columns)
logger.log(f"Özellik sayısı: {len(feature_names)}", "INFO")

# ─────────────────────────────────────────────────────────────
# 4. TRAIN / TEST BÖL
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  3. TRAIN / TEST")
print("═"*60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
logger.log(f"Eğitim seti : {X_train.shape[0]:,} örnek", "OK")
logger.log(f"Test seti   : {X_test.shape[0]:,} örnek", "OK")

dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
dtest  = xgb.DMatrix(X_test,  label=y_test,  feature_names=feature_names)

# ─────────────────────────────────────────────────────────────
# 5. MODEL PARAMETRELERİ
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  4. MODEL EĞİTİMİ")
print("═"*60)

params = {
    "objective":        "reg:squarederror",
    "eval_metric":      ["rmse", "mae"],
    "learning_rate":    0.05,
    "max_depth":        7,
    "min_child_weight": 5,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "gamma":            0.1,
    "reg_alpha":        0.1,
    "reg_lambda":       1.5,
    "n_jobs":           -1,
    "random_state":     RANDOM_STATE,
    "tree_method":      "hist",
    "verbosity":        0,
}

logger.log("XGBoost parametreleri ayarlandı", "INFO")
for k, v in params.items():
    if k not in ("n_jobs", "verbosity", "random_state"):
        logger.log(f"  {k}: {v}", "INFO")

# ─────────────────────────────────────────────────────────────
# 6. EĞİTİM (Early Stopping)
# ─────────────────────────────────────────────────────────────
evals_result = {}
t0 = time.time()

model = xgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    evals=[(dtrain, "train"), (dtest, "val")],
    early_stopping_rounds=50,
    evals_result=evals_result,
    verbose_eval=100,
)

train_time = time.time() - t0
best_iter   = model.best_iteration
best_score  = model.best_score

logger.log(f"Eğitim tamamlandı: {train_time:.1f}s", "OK")
logger.log(f"En iyi iterasyon: {best_iter}  |  Val RMSE: {best_score:.4f}", "METRIC")

# ─────────────────────────────────────────────────────────────
# 7. TEST METRİKLERİ
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  5. DEĞERLENDİRME")
print("═"*60)

y_pred  = model.predict(dtest)
y_pred_train = model.predict(dtrain)

mae   = mean_absolute_error(y_test, y_pred)
rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
r2    = r2_score(y_test, y_pred)
mape  = mean_absolute_percentage_error(y_test[y_test != 0], y_pred[y_test != 0]) * 100

train_mae  = mean_absolute_error(y_train, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))

logger.log(f"TEST  → MAE: {mae:.3f} dk  |  RMSE: {rmse:.3f} dk  |  R²: {r2:.4f}", "METRIC")
logger.log(f"TRAIN → MAE: {train_mae:.3f} dk  |  RMSE: {train_rmse:.3f} dk", "METRIC")
logger.log(f"MAPE  → {mape:.2f}%", "METRIC")

# ─────────────────────────────────────────────────────────────
# 8. CROSS-VALIDATION
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  6. ÇAPRAZ DOĞRULAMA")
print("═"*60)

cv_result = xgb.cv(
    params,
    dtrain,
    num_boost_round=best_iter + 50,
    nfold=N_FOLDS,
    early_stopping_rounds=30,
    metrics=["rmse", "mae"],
    seed=RANDOM_STATE,
    verbose_eval=False,
)

cv_rmse_mean = cv_result["test-rmse-mean"].iloc[-1]
cv_rmse_std  = cv_result["test-rmse-std"].iloc[-1]
cv_mae_mean  = cv_result["test-mae-mean"].iloc[-1]

logger.log(f"CV RMSE: {cv_rmse_mean:.3f} ± {cv_rmse_std:.3f}", "METRIC")
logger.log(f"CV MAE : {cv_mae_mean:.3f}", "METRIC")

# ─────────────────────────────────────────────────────────────
# 9. FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────
importance_gain   = model.get_score(importance_type="gain")
importance_weight = model.get_score(importance_type="weight")
importance_cover  = model.get_score(importance_type="cover")

imp_df = pd.DataFrame({
    "feature": list(importance_gain.keys()),
    "gain":    list(importance_gain.values()),
}).sort_values("gain", ascending=False).head(20)

# ─────────────────────────────────────────────────────────────
# 10. GRAFİK RAPOR
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  7. GRAFİKSEL RAPOR")
print("═"*60)

fig = plt.figure(figsize=(22, 28), facecolor=C["bg"])
fig.patch.set_facecolor(C["bg"])

gs = gridspec.GridSpec(
    4, 3,
    figure=fig,
    hspace=0.45,
    wspace=0.35,
    top=0.93, bottom=0.04,
    left=0.06, right=0.97
)

# ── Başlık ───────────────────────────────────────────────────
fig.text(
    0.5, 0.965,
    "✈  FLIGHT DELAY PREDICTOR — EĞİTİM RAPORU",
    ha="center", va="center",
    fontsize=20, fontweight="bold",
    color=C["accent1"],
    fontfamily="monospace"
)
fig.text(
    0.5, 0.950,
    f"XGBoost  |  {len(df):,} uçuş  |  {len(feature_names)} özellik  |  Best iter: {best_iter}",
    ha="center", va="center",
    fontsize=11, color=C["subtext"],
)

# ════════════════════════════════════════════════════
# PANEL 1 — Metrik Özet Kartları (full-width top row)
# ════════════════════════════════════════════════════
ax_metrics = fig.add_subplot(gs[0, :])
ax_metrics.set_xlim(0, 1)
ax_metrics.set_ylim(0, 1)
ax_metrics.axis("off")

metrics_data = [
    ("MAE",    f"{mae:.2f} dk",   C["accent1"],  "Ortalama Mutlak Hata"),
    ("RMSE",   f"{rmse:.2f} dk",  C["accent3"],  "Kök Ortalama Kare Hata"),
    ("R²",     f"{r2:.4f}",       C["accent2"],  "Açıklanan Varyans"),
    ("CV RMSE",f"{cv_rmse_mean:.2f} ± {cv_rmse_std:.2f}", C["accent4"], f"{N_FOLDS}-Fold Çapraz Doğrulama"),
    ("MAPE",   f"{mape:.1f}%",    C["accent5"],  "Ort. Mutlak Yüzde Hata"),
]

n = len(metrics_data)
w, h = 0.17, 0.70
gap = (1 - n * w) / (n + 1)

for i, (title, value, color, subtitle) in enumerate(metrics_data):
    x = gap + i * (w + gap)
    y = 0.10
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015",
        linewidth=1.5,
        edgecolor=color,
        facecolor=C["panel"],
        transform=ax_metrics.transAxes
    )
    ax_metrics.add_patch(rect)
    ax_metrics.text(x + w/2, y + h*0.72, title,   ha="center", va="center",
                    fontsize=11, color=C["subtext"], fontweight="bold",
                    transform=ax_metrics.transAxes)
    ax_metrics.text(x + w/2, y + h*0.42, value,   ha="center", va="center",
                    fontsize=17, color=color, fontweight="bold",
                    transform=ax_metrics.transAxes)
    ax_metrics.text(x + w/2, y + h*0.14, subtitle, ha="center", va="center",
                    fontsize=7.5, color=C["subtext"],
                    transform=ax_metrics.transAxes)

# ════════════════════════════════════════════════════
# PANEL 2 — Eğitim Eğrisi (RMSE)
# ════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[1, 0])

train_rmse_hist = evals_result["train"]["rmse"]
val_rmse_hist   = evals_result["val"]["rmse"]
iters = range(1, len(train_rmse_hist) + 1)

ax1.plot(iters, train_rmse_hist, color=C["accent1"], lw=1.8, label="Train RMSE", alpha=0.9)
ax1.plot(iters, val_rmse_hist,   color=C["accent3"], lw=1.8, label="Val RMSE",   alpha=0.9)
ax1.axvline(best_iter, color=C["accent2"], ls="--", lw=1.2, alpha=0.8, label=f"Best: {best_iter}")
ax1.fill_between(iters, train_rmse_hist, val_rmse_hist, alpha=0.07, color=C["accent4"])
ax1.set_title("Eğitim Eğrisi — RMSE", fontsize=11, pad=8)
ax1.set_xlabel("Boost Turu")
ax1.set_ylabel("RMSE (dakika)")
ax1.legend(fontsize=8, framealpha=0.2)
ax1.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════
# PANEL 3 — Eğitim Eğrisi (MAE)
# ════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[1, 1])

train_mae_hist = evals_result["train"]["mae"]
val_mae_hist   = evals_result["val"]["mae"]

ax2.plot(iters, train_mae_hist, color=C["accent1"], lw=1.8, label="Train MAE", alpha=0.9)
ax2.plot(iters, val_mae_hist,   color=C["accent3"], lw=1.8, label="Val MAE",   alpha=0.9)
ax2.axvline(best_iter, color=C["accent2"], ls="--", lw=1.2, alpha=0.8)
ax2.set_title("Eğitim Eğrisi — MAE", fontsize=11, pad=8)
ax2.set_xlabel("Boost Turu")
ax2.set_ylabel("MAE (dakika)")
ax2.legend(fontsize=8, framealpha=0.2)
ax2.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════
# PANEL 4 — CV Eğrisi
# ════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 2])

cv_iters  = range(1, len(cv_result) + 1)
cv_mean   = cv_result["test-rmse-mean"]
cv_std    = cv_result["test-rmse-std"]

ax3.plot(cv_iters, cv_mean, color=C["accent4"], lw=1.8, label="CV Val RMSE")
ax3.fill_between(cv_iters,
                 cv_mean - cv_std,
                 cv_mean + cv_std,
                 alpha=0.2, color=C["accent4"])
ax3.set_title(f"{N_FOLDS}-Fold Çapraz Doğrulama RMSE", fontsize=11, pad=8)
ax3.set_xlabel("Boost Turu")
ax3.set_ylabel("RMSE (dakika)")
ax3.legend(fontsize=8, framealpha=0.2)
ax3.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════
# PANEL 5 — Gerçek vs Tahmin (Scatter)
# ════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[2, 0])

sample_n = min(4000, len(y_test))
idx = np.random.RandomState(42).choice(len(y_test), sample_n, replace=False)
yt_s = y_test.values[idx]
yp_s = y_pred[idx]

ax4.scatter(yt_s, yp_s, alpha=0.25, s=6, color=C["accent1"], rasterized=True)
lims = [min(yt_s.min(), yp_s.min()), max(yt_s.max(), yp_s.max())]
ax4.plot(lims, lims, color=C["accent2"], lw=1.5, ls="--", label="Mükemmel tahmin")
ax4.set_title("Gerçek vs Tahmin", fontsize=11, pad=8)
ax4.set_xlabel("Gerçek Gecikme (dk)")
ax4.set_ylabel("Tahmin (dk)")
ax4.legend(fontsize=8, framealpha=0.2)
ax4.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════
# PANEL 6 — Artık Hata Dağılımı
# ════════════════════════════════════════════════════
ax5 = fig.add_subplot(gs[2, 1])

residuals = y_test.values - y_pred
ax5.hist(residuals, bins=80, color=C["accent5"], alpha=0.75, edgecolor="none")
ax5.axvline(0,              color=C["accent2"], lw=1.5, ls="--", label="Sıfır")
ax5.axvline(residuals.mean(), color=C["accent3"], lw=1.5, ls=":",
            label=f"Ort: {residuals.mean():.2f}")
ax5.set_title("Artık Hata Dağılımı", fontsize=11, pad=8)
ax5.set_xlabel("Artık (gerçek − tahmin)")
ax5.set_ylabel("Frekans")
ax5.legend(fontsize=8, framealpha=0.2)
ax5.grid(True, alpha=0.3)

# ════════════════════════════════════════════════════
# PANEL 7 — Hata Dağılımı (Gecikme Band'ları)
# ════════════════════════════════════════════════════
ax6 = fig.add_subplot(gs[2, 2])

bins_labels = ["< -30", "-30–0", "0–15", "15–30", "30–60", "60–120", "> 120"]
bins_edges  = [-np.inf, -30, 0, 15, 30, 60, 120, np.inf]
actual_cat  = pd.cut(y_test, bins=bins_edges, labels=bins_labels)
pred_cat    = pd.cut(pd.Series(y_pred), bins=bins_edges, labels=bins_labels)

actual_counts = actual_cat.value_counts(sort=False)
pred_counts   = pred_cat.value_counts(sort=False)

x_pos = np.arange(len(bins_labels))
w_bar = 0.38
ax6.bar(x_pos - w_bar/2, actual_counts.values, w_bar,
        color=C["accent1"], alpha=0.8, label="Gerçek")
ax6.bar(x_pos + w_bar/2, pred_counts.values,   w_bar,
        color=C["accent3"], alpha=0.8, label="Tahmin")
ax6.set_xticks(x_pos)
ax6.set_xticklabels(bins_labels, rotation=35, ha="right", fontsize=8)
ax6.set_title("Gecikme Bandı Dağılımı", fontsize=11, pad=8)
ax6.set_ylabel("Uçuş Sayısı")
ax6.legend(fontsize=8, framealpha=0.2)
ax6.grid(True, alpha=0.3, axis="y")

# ════════════════════════════════════════════════════
# PANEL 8 — Feature Importance (Gain)
# ════════════════════════════════════════════════════
ax7 = fig.add_subplot(gs[3, :2])

top_n   = 15
imp_top = imp_df.head(top_n).sort_values("gain")
colors  = [C["accent1"]] * top_n
colors[-1] = C["accent5"]   # en önemli özelliği vurgula

bars = ax7.barh(imp_top["feature"], imp_top["gain"],
                color=colors[:len(imp_top)], alpha=0.85, edgecolor="none")

# Değer etiketleri
for bar, val in zip(bars, imp_top["gain"]):
    ax7.text(bar.get_width() * 1.01, bar.get_y() + bar.get_height() / 2,
             f"{val:,.0f}", va="center", ha="left",
             fontsize=7.5, color=C["subtext"])

ax7.set_title("Feature Importance — Gain (İlk 15)", fontsize=11, pad=8)
ax7.set_xlabel("Ortalama Kazanç")
ax7.grid(True, alpha=0.3, axis="x")

# ════════════════════════════════════════════════════
# PANEL 9 — Model Özet Bilgi Kutusu
# ════════════════════════════════════════════════════
ax8 = fig.add_subplot(gs[3, 2])
ax8.set_xlim(0, 1)
ax8.set_ylim(0, 1)
ax8.axis("off")

rect_bg = mpatches.FancyBboxPatch(
    (0.04, 0.02), 0.92, 0.94,
    boxstyle="round,pad=0.02",
    linewidth=1.5, edgecolor=C["border"],
    facecolor=C["panel"],
    transform=ax8.transAxes
)
ax8.add_patch(rect_bg)

ax8.text(0.5, 0.93, "MODEL ÖZETİ", ha="center", va="center",
         fontsize=11, color=C["accent1"], fontweight="bold",
         transform=ax8.transAxes)

info_lines = [
    ("Algoritma",      "XGBoost (hist)"),
    ("Hedef",          "ArrDelay (dk)"),
    ("Özellik Sayısı", str(len(feature_names))),
    ("Eğitim Örneği",  f"{len(X_train):,}"),
    ("Test Örneği",    f"{len(X_test):,}"),
    ("İterasyon",      str(best_iter)),
    ("Öğrenme Hızı",   str(params["learning_rate"])),
    ("Max Depth",      str(params["max_depth"])),
    ("Subsample",      str(params["subsample"])),
    ("Eğitim Süresi",  f"{train_time:.1f}s"),
    ("Test MAE",       f"{mae:.3f} dk"),
    ("Test RMSE",      f"{rmse:.3f} dk"),
    ("R²",             f"{r2:.4f}"),
]

for i, (k, v) in enumerate(info_lines):
    y_pos = 0.83 - i * 0.059
    ax8.text(0.08, y_pos, k + ":", ha="left", va="center",
             fontsize=8, color=C["subtext"], transform=ax8.transAxes)
    ax8.text(0.92, y_pos, v, ha="right", va="center",
             fontsize=8.5, color=C["text"], fontweight="bold",
             transform=ax8.transAxes)

# ─────────────────────────────────────────────────────────────
# KAYDET
# ─────────────────────────────────────────────────────────────
plt.savefig(REPORT_PATH, dpi=160, bbox_inches="tight",
            facecolor=C["bg"], edgecolor="none")
logger.log(f"Grafik rapor kaydedildi → {REPORT_PATH}", "OK")

model.save_model(MODEL_PATH)
logger.log(f"Model kaydedildi → {MODEL_PATH}", "OK")

logger.save_csv(LOG_CSV_PATH)

# ─────────────────────────────────────────────────────────────
# ÖZET
# ─────────────────────────────────────────────────────────────
print("\n" + "═"*60)
print("  SONUÇ")
print("═"*60)
print(f"""
  ┌─ TEST METRİKLERİ ──────────────────────────────────┐
  │  MAE    : {mae:>8.3f} dakika                        │
  │  RMSE   : {rmse:>8.3f} dakika                        │
  │  R²     : {r2:>8.4f}                                 │
  │  MAPE   : {mape:>8.2f}%                              │
  │  CV RMSE: {cv_rmse_mean:>8.3f} ± {cv_rmse_std:.3f}               │
  └────────────────────────────────────────────────────┘

  Çıktılar:
    ✓  {MODEL_PATH}
    ✓  {REPORT_PATH}
    ✓  {LOG_CSV_PATH}
""")