# ==============================================================================
# PASTE THIS ENTIRE CELL INTO A GOOGLE COLAB NOTEBOOK (A100 Runtime) AND RUN IT
# ==============================================================================
# Before running:
#   On your Mac, copy your SSH public key:
#     cat ~/.ssh/id_ed25519.pub | pbcopy
#   (If you don't have one yet: ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519)
#   Then paste the single line below into MAC_SSH_PUBKEY.
# ==============================================================================

import os
import re
import subprocess
import time
from pathlib import Path

MAC_SSH_PUBKEY = "PASTE_YOUR_MAC_SSH_PUBKEY_HERE"  # e.g. "ssh-ed25519 AAAA... user@mac"

assert MAC_SSH_PUBKEY.startswith(("ssh-ed25519 ", "ssh-rsa ", "ecdsa-sha2-")), (
    "Replace MAC_SSH_PUBKEY with your Mac's public key (run: cat ~/.ssh/id_ed25519.pub)"
)

def run(cmd: str) -> None:
    print(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True)

# 1. Install openssh-server and tmux if not already installed
run("apt-get update -qq && apt-get install -y -qq openssh-server tmux >/dev/null")

# 2. Download cloudflared static binary (free quick tunnel, no account needed)
cf_bin = Path("/usr/local/bin/cloudflared")
if not cf_bin.exists():
    run(
        "curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/"
        "cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"
    )

# 3. Configure SSH authorized_keys (key-only auth)
ssh_dir = Path("/root/.ssh")
ssh_dir.mkdir(mode=0o700, exist_ok=True)
auth_keys = ssh_dir / "authorized_keys"
existing = auth_keys.read_text() if auth_keys.exists() else ""
if MAC_SSH_PUBKEY.strip() not in existing:
    with auth_keys.open("a") as f:
        f.write(MAC_SSH_PUBKEY.strip() + "\n")
os.chmod(auth_keys, 0o600)

# 4. Harden sshd and explicitly enable reverse port forwarding + keepalives
sshd_override = Path("/etc/ssh/sshd_config.d/99-colab-rlvr.conf")
sshd_override.parent.mkdir(parents=True, exist_ok=True)
sshd_override.write_text(
    "PermitRootLogin prohibit-password\n"
    "PubkeyAuthentication yes\n"
    "PasswordAuthentication no\n"
    "AllowTcpForwarding yes\n"
    "GatewayPorts no\n"
    "ClientAliveInterval 30\n"
    "ClientAliveCountMax 3\n"
)

# Preserve Colab CUDA/Python env vars for SSH shells
env_keep = [
    f"export {k}={v!r}"
    for k, v in os.environ.items()
    if k in {"PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH", "PYTHONPATH", "COLAB_GPU"}
]
Path("/etc/profile.d/colab_env.sh").write_text("\n".join(env_keep) + "\n")

run("mkdir -p /run/sshd && chmod 0755 /run/sshd && ssh-keygen -A")
subprocess.run(["pkill", "-x", "sshd"], check=False)
SSH_PORT = 2222
sshd_log = Path("/tmp/sshd.log")
sshd_cmd = [
    "/usr/sbin/sshd",
    "-D",
    "-e",
    "-p",
    str(SSH_PORT),
    "-o",
    "ListenAddress=127.0.0.1",
    "-o",
    "AllowTcpForwarding=yes",
    "-o",
    "PermitRootLogin=prohibit-password",
    "-o",
    "PubkeyAuthentication=yes",
    "-o",
    "PasswordAuthentication=no",
]
# Validate config before launching
subprocess.run([*sshd_cmd, "-t"], check=True)
subprocess.Popen(
    sshd_cmd,
    stdout=sshd_log.open("w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

# Verify sshd is actually accepting TCP connections on 127.0.0.1:2222
import socket
banner = None
for _ in range(20):
    try:
        with socket.create_connection(("127.0.0.1", SSH_PORT), timeout=1) as s:
            banner = s.recv(64).decode(errors="replace").strip()
            break
    except OSError:
        time.sleep(0.25)
if not banner:
    print(sshd_log.read_text(errors="replace"))
    raise RuntimeError(f"sshd failed to listen on 127.0.0.1:{SSH_PORT}")
print(f"[ok] sshd listening on 127.0.0.1:{SSH_PORT} ({banner})")

# 5. Start cloudflared SSH quick tunnel in background (--protocol http2 avoids UDP/QUIC blocks)
log_path = Path("/tmp/cloudflared_ssh.log")
subprocess.run(["pkill", "-x", "cloudflared"], check=False)
log_file = log_path.open("w")
subprocess.Popen(
    [
        "/usr/local/bin/cloudflared",
        "tunnel",
        "--protocol",
        "http2",
        "--url",
        f"ssh://127.0.0.1:{SSH_PORT}",
        "--no-autoupdate",
    ],
    stdout=log_file,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

# 6. Wait for both trycloudflare.com hostname AND Registered tunnel connection
hostname = None
registered = False
pattern = re.compile(r"https://([a-z0-9-]+\.trycloudflare\.com)")
for _ in range(60):
    time.sleep(0.5)
    txt = log_path.read_text(errors="replace")
    m = pattern.search(txt)
    if m:
        hostname = m.group(1)
    if "Registered tunnel connection" in txt:
        registered = True
    if hostname and registered:
        break

if not hostname or not registered:
    print(log_path.read_text(errors="replace"))
    raise RuntimeError(f"Tunnel not ready (hostname={hostname}, registered={registered})")

print("\n" + "=" * 76)
print("COLAB SSH + REVERSE TUNNEL READY!")
print(f"Hostname: {hostname}")
print("=" * 76)
print("\nRun this on your Mac (make sure start_mac_sandbox.sh is already running):\n")
print(
    f'ssh -o ProxyCommand="cloudflared access ssh --hostname {hostname}" \\\n'
    f"    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \\\n"
    f"    -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \\\n"
    f"    -R 8000:localhost:8000 \\\n"
    f"    root@{hostname}"
)
print("\nOnce connected inside Colab:")
print("  1. Start tmux:     tmux new -s check")
print("  2. Test survive:   detach (Ctrl-b d), exit SSH, reconnect, run: tmux attach -t check")
print("  3. Run checks 1-2: SANDBOX_TOKEN=<token> python3 step1_2_verify.py")
