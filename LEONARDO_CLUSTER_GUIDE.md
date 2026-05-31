# CINECA Leonardo Cluster

This document describes the complete step-by-step process of downloading/syncing the neural network repository, setting up the dataset, configuring the compilation environment, and submitting Slurm jobs for training once you are connected to the CINECA Leonardo Cluster.

---

## 1. Downloading & Syncing the Neural Network

Once you are on the cluster, you need to get the repository code onto Leonardo. There are two primary methods to achieve this:

### Option A: Clone the Git Repository Directly on the Cluster (Recommended)
You can clone the project directly from GitHub onto the cluster's filesystem:

```bash
cd ~
git clone https://github.com/AleVerri-03/Ice_acceleration_model_on_airplane_wing.git
cd Ice_acceleration_model_on_airplane_wing
```

### Option B: Sync Local Changes via Rsync (From Local Terminal)
If you are developing locally and want to upload your latest `CNN/` directory modifications to the cluster, run this command from your **local terminal** inside the project folder:

```bash
rsync -avz ./CNN <username>@login.leonardo.cineca.it:~/
```
> [!NOTE]
> `rsync` is highly efficient as it only copies files that have changed. Replace `<username>` with your Leonardo cluster username.

---

## 2. Dataset Setup

The C++ code calls Python to read `.npz` arrays. Since duplicating massive datasets takes up valuable storage, you should symlink the dataset directory to your execution folder on Leonardo:

```bash
cd /leonardo/home/userexternal/<username>/CNN/Ice_acceleration_model_on_airplane_wing/CNN
ln -s ../dataset ./dataset
```
*(Replace `<username>` with your actual cluster username).*

---

## 3. Environment Setup & Compilation

You cannot compile modern C++20 MPI code with Leonardo's default system compiler. Additionally, to avoid runtime errors such as `GLIBCXX_3.4.29 not found`, you must load Python prior to the C++ compilers and link the C++ standard library statically.

Execute the following commands on the **login node** before compiling or running any code:

```bash
module purge
module load python/3.11.7
module load gcc/11.3.0
module load intel-oneapi-compilers
module load intel-oneapi-mpi

mpicxx -cxx=g++ -std=c++20 -O3 -static-libstdc++ *.cpp -o cnn_mpi_executable
```

---

## 4. Submitting & Monitoring Slurm Jobs

You **must not** run heavy computations or training loops directly on the login node. You need to submit a batch job to Leonardo's CPU partition (`dcgp_usr_prod`) using the Slurm Workload Manager.

### Step 1: Create the Job Script
Create a script named `run_cnn.sh` (e.g., using `nano run_cnn.sh`) in your execution directory:

```bash
#!/bin/bash
#SBATCH --job-name=cnn_training
#SBATCH --account=<project_account>
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=112
#SBATCH --time=01:00:00
#SBATCH --output=cnn_%j.out
#SBATCH --error=cnn_%j.err

cd /leonardo/home/userexternal/<username>/CNN/Ice_acceleration_model_on_airplane_wing/CNN

module purge
module load python/3.11.7
module load gcc/11.3.0
module load intel-oneapi-compilers
module load intel-oneapi-mpi

srun ./cnn_mpi_executable
```
*(Replace `<project_account>` and `<username>` with your actual project account code and username).*

### Step 2: Slurm Commands
Manage and monitor your job submission with these commands on the cluster terminal:

* **Submit the job:**
  ```bash
  sbatch run_cnn.sh
  ```
* **Check job queue status:**
  ```bash
  squeue -u <username>
  ```
  *(Look under the `ST` column: `R` = Running, `PD` = Pending).*
* **Monitor real-time training output (live logs):**
  ```bash
  tail -f cnn_*.out
  ```
* **Check for errors:**
  ```bash
  cat cnn_*.err
  ```
* **Cancel/terminate a job:**
  ```bash
  scancel <JOB_ID>
  ```

---

## 5. Budget & Storage Quota

* **Checking Remaining Budget:**
  Verify your project account's core-hour balance by running:
  ```bash
  saldo -u <username> -b --dcgp
  ```
* **Cost Calculation:**
  Running jobs deducts core-hours from your budget based on:
  $$\text{Budget Cost} = \text{Nodes} \times \text{Cores Requested} \times \text{Hours Run}$$
  *Example:* 1 node running 64 tasks for 1 hour deducts **64 core-hours**.
* **Storage Limits:**
  Your `$HOME` directory (`~/`) has strict quota limits. If your datasets or model weights grow into gigabytes, move the project to your directory in `$SCRATCH`.
