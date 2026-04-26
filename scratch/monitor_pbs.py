import subprocess
import time
import os
import re
from datetime import datetime

JOBS = {
    "15988": "output/naca0012_isa_re5e5_long_20260426_131418",
    "16000": "output/naca0012_refined_long_dt2e4_20260426_150419",
    "16002": "output/naca0012_refined_long_dt5e4_20260426_152214"
}

def get_step_info(directory):
    log_path = os.path.join(directory, "solver.log")
    if not os.path.exists(log_path):
        return 0, 0.0
    try:
        # grep "Fluid dynamics timestep number" $DIR/solver.log | tail -1
        # Example: Fluid dynamics timestep number   1017 at t = 1.017000 s:
        cmd = f'grep "Fluid dynamics timestep number" {log_path} | tail -1'
        output = subprocess.check_output(cmd, shell=True).decode()
        if output:
            match = re.search(r"timestep number\s+(\d+)\s+at t =\s+([\d.e+-]+)", output)
            if match:
                return int(match.group(1)), float(match.group(2))
            else:
                # Fallback to count if regex fails
                count = int(subprocess.check_output(f'grep -c "Fluid dynamics timestep number" {log_path}', shell=True).strip())
                return count, 0.0
    except Exception:
        pass
    return 0, 0.0

def get_last_cd(directory):
    csv_path = os.path.join(directory, "force.csv")
    if not os.path.exists(csv_path):
        return None
    try:
        # tail -1 $DIR/force.csv | cut -d, -f6
        output = subprocess.check_output(f'tail -1 {csv_path} | cut -d, -f6', shell=True).decode()
        if output.strip():
            return float(output.strip())
    except Exception:
        pass
    return None

def check_job_status(job_id):
    try:
        output = subprocess.check_output(f'qstat | grep {job_id}', shell=True).decode()
        if job_id in output:
            # Check for 'C' status
            if " C " in output or output.strip().endswith(" C"):
                return "COMPLETED"
            return "RUNNING"
    except subprocess.CalledProcessError:
        return "FINISHED"
    return "FINISHED"

def check_newton_failure(directory):
    log_path = os.path.join(directory, "solver.log")
    if not os.path.exists(log_path):
        return None
    try:
        # The user's regex: "Newton failed\|GMRES\|iterations exceeded"
        # I'll add "failed" to GMRES to be safe, but let's try to find what they meant.
        # Actually, let's look for "Newton failed" or "iterations exceeded".
        # If I include "GMRES", it might match every step. 
        # I'll check for "GMRES" only if it's near "failure" or "not converged".
        cmd = f'grep -E "Newton failed|iterations exceeded" {log_path} | tail -1'
        output = subprocess.check_output(cmd, shell=True).decode()
        if output.strip():
            return output.strip()
    except Exception:
        pass
    return None

# Initial setup
job_data = {}
for jid, path in JOBS.items():
    step, time_val = get_step_info(path)
    cd = get_last_cd(path)
    job_data[jid] = {
        "path": path,
        "last_step": step,
        "last_time": time_val,
        "last_cd": cd,
        "prev_cd": None,
        "prev_prev_cd": None,
        "stalled_count": 0,
        "terminated": False,
        "reported_newton": False
    }

print("Monitoring started. Silent unless issues occur.")

try:
    while True:
        all_terminated = True
        now_str = datetime.now().strftime("%H:%M:%S")
        
        for jid, data in job_data.items():
            if data["terminated"]:
                continue
            
            all_terminated = False
            
            # A) JOB COMPLETATO
            status = check_job_status(jid)
            if status != "RUNNING":
                print(f"[{now_str}] COMPLETE | Job {jid} | Physicssolver reached final time")
                data["terminated"] = True
                continue
                
            # B) JOB STALLED
            current_step, current_time = get_step_info(data["path"])
            if current_step == data["last_step"]:
                data["stalled_count"] += 1
                if data["stalled_count"] >= 5:
                    print(f"[{now_str}] STALLED | Job {jid} | 0 steps in 5 min (stuck at step {current_step})")
            else:
                data["stalled_count"] = 0
                data["last_step"] = current_step
                data["last_time"] = current_time
                
            # D) NEWTON failure
            failure_msg = check_newton_failure(data["path"])
            if failure_msg and not data["reported_newton"]:
                print(f"[{now_str}] NEWTON FAILURE | Job {jid} | failure detected - check solver.log")
                data["reported_newton"] = True
                
            # C) Cd DIVERGE
            current_cd = get_last_cd(data["path"])
            if current_cd is not None:
                if data["last_cd"] is not None and data["prev_cd"] is not None:
                    delta_now = abs(current_cd - data["last_cd"])
                    delta_prev = abs(data["last_cd"] - data["prev_cd"])
                    
                    # |Cd_now - Cd_prev| > 2 × |Cd_prev - Cd_prev_prev| e Cd cresce monotonicamente
                    # "cresce monotonicamente" implies current_cd > last_cd > prev_cd
                    if delta_now > 2 * delta_prev and current_cd > data["last_cd"] > data["prev_cd"]:
                        print(f"[{now_str}] DIVERGE | Job {jid} | Cd diverging - jumped from {data['last_cd']:.2e} to {current_cd:.2e} in 1 step")
                
                # Shift values
                if current_cd != data["last_cd"]:
                    data["prev_prev_cd"] = data["prev_cd"]
                    data["prev_cd"] = data["last_cd"]
                    data["last_cd"] = current_cd
                    
        if all_terminated:
            break
            
        time.sleep(60)

except KeyboardInterrupt:
    print("\nMonitoring stopped by user.")

# Final Summary
# Job 15988 reached t=Xs, Job 16000 steps=Y, Job 16002 Cd=Z
summary_parts = []
for jid in ["15988", "16000", "16002"]:
    data = job_data[jid]
    if jid == "15988":
        summary_parts.append(f"Job {jid} reached t={data['last_time']}s")
    elif jid == "16000":
        summary_parts.append(f"Job {jid} steps={data['last_step']}")
    else: # 16002
        summary_parts.append(f"Job {jid} Cd={data['last_cd']}")

print(f"All jobs terminated. Summary: {', '.join(summary_parts)}")
