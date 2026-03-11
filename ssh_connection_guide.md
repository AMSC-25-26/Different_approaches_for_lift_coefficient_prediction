# Guida accesso ai server HPC — lifex & OpenFOAM

Questa guida ti permette di connetterti ai container di calcolo remoti tramite SSH attraverso il tunnel Cloudflare.
Sono disponibili due ambienti separati:

| Ambiente | Host | Utente | Password |
|---|---|---|---|
| **lifex** (deal.II, FEM) | `lifex.verriserver.work` | `lifex` | `lifex` |
| **OpenFOAM** (CFD) | `openfoam.verriserver.work` | `foam` | `foam` |

---

## 1. Installa cloudflared

È necessario per fare SSH attraverso il tunnel Cloudflare.

### Linux (Debian/Ubuntu)
```bash
curl -L https://pkg.cloudflare.com/cloudflare-main.gpg | sudo tee /usr/share/keyrings/cloudflare-main.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/cloudflare-main.gpg] https://pkg.cloudflare.com/cloudflared any main" | sudo tee /etc/apt/sources.list.d/cloudflared.list
sudo apt update && sudo apt install cloudflared
```

### macOS
```bash
brew install cloudflare/cloudflare/cloudflared
```

### Windows
Scarica l'installer da:
https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/

Dopo l'installazione apri **PowerShell** e verifica con:
```powershell
cloudflared --version
```

---

## 2. Configura SSH

Aggiungi queste righe al file di configurazione SSH sul tuo computer.

### Linux / macOS
Il file si trova in `~/.ssh/config` (crealo se non esiste):
```bash
nano ~/.ssh/config
```
Incolla:
```
Host lifex
  HostName lifex.verriserver.work
  User lifex
  Port 22
  ProxyCommand cloudflared access ssh --hostname %h

Host openfoam
  HostName openfoam.verriserver.work
  User foam
  Port 22
  ProxyCommand cloudflared access ssh --hostname %h
```

### Windows (PowerShell)
Il file si trova in `C:\Users\<tuonome>\.ssh\config` (crealo se non esiste):
```powershell
notepad $env:USERPROFILE\.ssh\config
```
Incolla lo stesso contenuto di sopra, sostituendo `ProxyCommand` con:
```
ProxyCommand cloudflared.exe access ssh --hostname %h
```

---

## 3. Connettiti

```bash
# Ambiente lifex
ssh lifex

# Ambiente OpenFOAM
ssh openfoam
```

La prima volta il browser si aprirà automaticamente per autenticarti con Cloudflare. Dopo il login la connessione si completa nel terminale.

---

## 4. Usare lifex

Una volta connesso al container lifex:

```bash
# L'ambiente deal.II è già caricato nel bashrc
# Verifica che sia attivo
echo $DEAL_II_DIR
mpirun --version
cmake --version

# La tua cartella di lavoro è
cd ~/workspace

# Clona la tua repo
git clone <url-della-tua-repo>
cd <repo>

# Configura e compila
mkdir build && cd build
cmake .. -DMPIEXEC_PREFLAGS="--allow-run-as-root"
make -j4
```

---

## 5. Usare OpenFOAM

Una volta connesso al container OpenFOAM:

```bash
# Carica l'ambiente OpenFOAM (già nel bashrc, ma puoi ricaricarlo)
source /opt/openfoam11/etc/bashrc

# Verifica versione
foamVersion

# La tua cartella di lavoro è
cd ~/workspace

# Esempio: esegui il tutorial cavity
cp -r $FOAM_TUTORIALS/incompressibleFluid/cavity .
cd cavity
sudo chown -R foam:foam .
blockMesh
foamRun
```

---

## 6. Trasferire file da/verso i container

### Copiare un file dal tuo PC al server
```bash
# verso lifex
scp miofile.txt lifex:~/workspace/

# verso openfoam
scp miofile.txt openfoam:~/workspace/
```

### Copiare una cartella intera
```bash
scp -r miacartella/ lifex:~/workspace/
```

### Scaricare risultati dal server al tuo PC
```bash
scp -r lifex:~/workspace/risultati/ ./
```

---

## Note

- I dati nella cartella `~/workspace` sono **persistenti**: rimangono anche se il container viene riavviato.
- Se la connessione cade durante una simulazione lunga, usa `tmux` o `screen` per mantenere il processo attivo:
  ```bash
  tmux new -s sim        # crea sessione
  foamRun                # lancia la simulazione
  # premi Ctrl+B poi D per staccarti senza fermare il processo
  tmux attach -t sim     # per riconnetterti
  ```
- Per problemi di accesso contatta l'amministratore del server.
