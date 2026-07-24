import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ==========================================
# CONFIGURAZIONE STILE ACCADEMICO
# ==========================================
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["figure.dpi"] = 300

os.makedirs("thesis_plots", exist_ok=True)


def load_dataset():
  csv_path = "data/thesis_master_dataset.csv"
  if not os.path.exists(csv_path):
    raise FileNotFoundError(f"[ERRORE] File non trovato: {csv_path}")
  return pd.read_csv(csv_path)


def print_statistical_summary(df):
  print("=" * 60)
  print("STATISTICHE DESCRITTIVE GLOBALI PER LA TESI")
  print("=" * 60)
  total_tasks = len(df)
  accurate_tasks = df["is_accurate"].sum()
  global_accuracy = (accurate_tasks / total_tasks) * 100

  print(f"• Task Totali Valutati: {total_tasks}")
  print(f"• Task Accurati: {accurate_tasks} ({global_accuracy:.2f}%)")
  print("\n--- Distribuzione per Stadio della Pipeline ---")
  print(df["stadio_risoluzione"].value_counts())
  print("=" * 60)


def generate_charts(df):
  # ----------------------------------------------------
  # 1. Distribuzione del Delta Iniziale (Disaccordo Giuria)
  # ----------------------------------------------------
  plt.figure(figsize=(8, 5))
  ax = sns.countplot(
      data=df, x="delta_iniziale", palette="Blues_r", hue="delta_iniziale"
  )
  plt.title("Distribuzione del Delta Iniziale (Round 0)")
  plt.xlabel("Delta Iniziale (Max Voto - Min Voto)")
  plt.ylabel("Numero di Task")
  plt.legend([], [], frameon=False)

  for p in ax.patches:
    height = p.get_height()
    if height > 0:
      ax.annotate(
          f"{int(height)}",
          (p.get_x() + p.get_width() / 2.0, height),
          ha="center",
          va="bottom",
          fontsize=10,
          xytext=(0, 3),
          textcoords="offset points",
      )

  plt.tight_layout()
  plt.savefig("thesis_plots/01_delta_distribution.png")
  plt.close()
  print("[OK] Generato: 01_delta_distribution.png")

  # ----------------------------------------------------
  # 2. Distribuzione dei Task per Stadio (Individual, Debate, Auditor)
  # ----------------------------------------------------
  plt.figure(figsize=(8, 5))
  stage_counts = df["stadio_risoluzione"].value_counts()
  # Rimappiamo le etichette per l'asse X come richiesto
  stage_labels_map = {
      "Round_0": "Individual Analysis",
      "Post_Debate": "Debate",
      "Auditor": "Auditor",
  }
  df["stadio_label"] = df["stadio_risoluzione"].map(stage_labels_map)
  stage_counts_mapped = df["stadio_label"].value_counts()

  palette = sns.color_palette("muted")
  ax = sns.barplot(
      x=stage_counts_mapped.index,
      y=stage_counts_mapped.values,
      palette=palette,
      hue=stage_counts_mapped.index,
  )
  plt.title("Risoluzione dei Task per Stadio della Pipeline")
  plt.xlabel("Stadio della Pipeline")
  plt.ylabel("Numero di Task")
  plt.legend([], [], frameon=False)

  for p in ax.patches:
    height = p.get_height()
    if height > 0:
      ax.annotate(
          f"{int(height)} ({height/len(df)*100:.1f}%)",
          (p.get_x() + p.get_width() / 2.0, height),
          ha="center",
          va="bottom",
          fontsize=10,
          xytext=(0, 3),
          textcoords="offset points",
      )

  plt.tight_layout()
  plt.savefig("thesis_plots/02_pipeline_stages.png")
  plt.close()
  print("[OK] Generato: 02_pipeline_stages.png")

  # ----------------------------------------------------
  # 3. Matrice di Confusione / Categorie di Errore (Senza commenti)
  # ----------------------------------------------------
  plt.figure(figsize=(8, 6))
  error_order = [
      "True_Positive",
      "True_Negative",
      "False_Positive",
      "False_Negative",
  ]
  error_counts = df["categoria_errore"].value_counts().reindex(
      error_order, fill_value=0
  )

  colors = ["#2ecc71", "#3498db", "#e74c3c", "#f39c12"]
  ax = sns.barplot(
      x=error_counts.index,
      y=error_counts.values,
      palette=colors,
      hue=error_counts.index,
  )
  plt.title("Analisi della Performance: Categorie di Classificazione")
  plt.xlabel("Categoria di Esito")
  plt.ylabel("Numero di Task")
  plt.xticks(
      ticks=[0, 1, 2, 3],
      labels=[
          "True Positive",
          "True Negative",
          "False Positive",
          "False Negative",
      ],
  )
  plt.legend([], [], frameon=False)

  for p in ax.patches:
    height = p.get_height()
    if height > 0:
      ax.annotate(
          f"{int(height)}",
          (p.get_x() + p.get_width() / 2.0, height),
          ha="center",
          va="bottom",
          fontsize=10,
          xytext=(0, 3),
          textcoords="offset points",
      )

  plt.tight_layout()
  plt.savefig("thesis_plots/03_error_categories.png")
  plt.close()
  print("[OK] Generato: 03_error_categories.png")

  # ----------------------------------------------------
  # 4. Impatto dei Round di Dibattito sul Voto Medio
  # ----------------------------------------------------
  plt.figure(figsize=(8, 5))
  sns.boxplot(
      data=df,
      x="round_impiegati",
      y="voto_medio",
      palette="Set2",
      hue="round_impiegati",
  )
  plt.title("Voto Medio della Giuria in Base ai Round Impiegati")
  plt.xlabel("Numero di Round di Dibattito")
  plt.ylabel("Voto Medio (Scala 1-5)")
  plt.legend([], [], frameon=False)

  plt.tight_layout()
  plt.savefig("thesis_plots/04_rounds_vs_score.png")
  plt.close()
  print("[OK] Generato: 04_rounds_vs_score.png")

  # ----------------------------------------------------
  # 5. Nuovo Grafico: Efficacia Correttiva (Debate & Auditor Resolution)
  # ----------------------------------------------------
  plt.figure(figsize=(9, 5))
  # Filtriamo i task che hanno richiesto intervento oltre il round 0
  correction_df = df[df["stadio_risoluzione"] != "Round_0"]

  if not correction_df.empty:
    ax = sns.countplot(
        data=correction_df,
        x="stadio_risoluzione",
        hue="is_accurate",
        palette={True: "#2ecc71", False: "#e74c3c"},
    )
    plt.title(
        "Accuratezza dei Task Risolti tramite Dibattito e Arbitrato (Auditor)"
    )
    plt.xlabel("Stadio di Risoluzione del Conflitto")
    plt.ylabel("Numero di Task")
    plt.legend(
        title="Esito Finale",
        labels=["Inaccurato (Errato)", "Accurato (Corretto)"],
        frameon=True,
    )

    for p in ax.patches:
      height = p.get_height()
      if height > 0:
        ax.annotate(
            f"{int(height)}",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=10,
            xytext=(0, 3),
            textcoords="offset points",
        )
  else:
    plt.text(
        0.5,
        0.5,
        "Nessun task passato per dibattito/auditor",
        ha="center",
        va="center",
    )

  plt.tight_layout()
  plt.savefig("thesis_plots/05_correction_efficacy.png")
  plt.close()
  print("[OK] Generato: 05_correction_efficacy.png")

  # ----------------------------------------------------
  # 6. Accuratezza Globale (Donut Chart)
  # ----------------------------------------------------
  plt.figure(figsize=(6, 6))
  acc_counts = df["is_accurate"].value_counts()
  labels = ["Accurate (Coerenti)", "Inaccurate (Disallineate)"]
  colors = ["#2ecc71", "#e74c3c"]

  plt.pie(
      acc_counts.values,
      labels=labels,
      autopct="%1.1f%%",
      startangle=140,
      colors=colors,
      wedgeprops=dict(width=0.4, edgecolor="w"),
  )
  plt.title("Accuratezza Globale del Sistema Multi-Agente")

  plt.tight_layout()
  plt.savefig("thesis_plots/06_global_accuracy_donut.png")
  plt.close()
  print("[OK] Generato: 06_global_accuracy_donut.png")


if __name__ == "__main__":
  print("Caricamento dataset...")
  df = load_dataset()
  print_statistical_summary(df)
  print("\nGenerazione grafici ad alta risoluzione...")
  generate_charts(df)
  print(
      "\nTutti i grafici corretti sono stati salvati nella cartella"
      " 'thesis_plots/'!"
  )