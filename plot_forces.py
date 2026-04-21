import matplotlib
# Questa riga è FONDAMENTALE sui server remoti: dice a matplotlib di 
# non cercare uno schermo per mostrare il grafico, ma di generarlo in background
matplotlib.use('Agg') 

import pandas as pd
import matplotlib.pyplot as plt

def plot_coefficients(csv_filename):
    try:
        # Carica il dataset
        df = pd.read_csv(csv_filename)
    except FileNotFoundError:
        print(f"Errore: Il file {csv_filename} non è stato trovato.")
        return

    # Pulisce i nomi delle colonne
    df.columns = df.columns.str.strip()

    # Creazione della figura
    plt.figure(figsize=(10, 6))

    # Tracciamento dei dati
    plt.plot(df['time'], df['C_L'], label='Coefficiente di Portanza ($C_L$)', color='blue', linewidth=2)
    plt.plot(df['time'], df['C_D'], label='Coefficiente di Resistenza ($C_D$)', color='red', linewidth=2)

    # Personalizzazione del grafico
    plt.title('Andamento dei Coefficienti Aerodinamici nel Tempo', fontsize=14, fontweight='bold')
    plt.xlabel('Tempo [s]', fontsize=12)
    plt.ylabel('Coefficienti', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(loc='best', fontsize=11, framealpha=0.9)
    plt.tight_layout()

    # SALVATAGGIO DELL'IMMAGINE
    output_filename = 'andamento_coefficienti.png'
    plt.savefig(output_filename, dpi=300)
    print(f"Grafico generato con successo e salvato come: {output_filename}")

if __name__ == "__main__":
    plot_coefficients('force.csv')