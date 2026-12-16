#!/usr/bin/env bash
set -euo pipefail

# Easy Google Cloud Compute Engine deployment helper for Presum AI.
#
# Usage:
#   1. Easiest 1-command deploy from GCP Cloud Shell (creates VM + deploys everything):
#        ./deploy/gcp-deploy.sh --one-click
#
#   2. Or create the VM only (from local machine or Cloud Shell):
#        ./deploy/gcp-deploy.sh --create-vm
#
#   3. Or run on an existing VM inside the cloned repo:
#        ./deploy/gcp-deploy.sh --up
#      Optional env overrides for non-interactive setup:
#        DOMAIN=app.example.com GROQ_API_KEY=... GEMINI_API_KEY=... ./deploy/gcp-deploy.sh --up

MODE="up"
if [[ "${1:-}" == "--one-click" ]]; then
  MODE="one-click"
elif [[ "${1:-}" == "--create-vm" ]]; then
  MODE="create-vm"
elif [[ "${1:-}" == "--up" || -z "${1:-}" ]]; then
  MODE="up"
elif [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  sed -n '4,16p' "$0"
  exit 0
else
  echo "Unknown option: $1 (use --one-click, --create-vm, or --up)" >&2
  exit 1
fi

ensure_gcp_vm() {
  command -v gcloud >/dev/null 2>&1 || {
    echo "gcloud CLI not found. Install Google Cloud SDK or run this in GCP Cloud Shell." >&2
    exit 1
  }

  VM_NAME="${GCP_VM_NAME:-presum-ai-vm}"
  ZONE="${GCP_ZONE:-us-central1-a}"
  MACHINE_TYPE="${GCP_MACHINE_TYPE:-e2-standard-2}"
  DISK_SIZE="${GCP_DISK_SIZE:-50GB}"

  echo "Checking firewall rules for HTTP (80) and HTTPS (443)..."
  gcloud compute firewall-rules describe default-allow-http >/dev/null 2>&1 || \
    gcloud compute firewall-rules create default-allow-http --allow=tcp:80 --target-tags=http-server --source-ranges=0.0.0.0/0 --quiet
  gcloud compute firewall-rules describe default-allow-https >/dev/null 2>&1 || \
    gcloud compute firewall-rules create default-allow-https --allow=tcp:443 --target-tags=https-server --source-ranges=0.0.0.0/0 --quiet

  if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" >/dev/null 2>&1; then
    echo "VM '$VM_NAME' already exists in $ZONE (reusing it)."
  else
    echo "Creating Compute Engine VM '$VM_NAME' ($MACHINE_TYPE, $DISK_SIZE) in $ZONE..."
    gcloud compute instances create "$VM_NAME" \
      --zone="$ZONE" \
      --machine-type="$MACHINE_TYPE" \
      --image-family=ubuntu-2404-lts-amd64 \
      --image-project=ubuntu-os-cloud \
      --boot-disk-size="$DISK_SIZE" \
      --boot-disk-type=pd-balanced \
      --tags=http-server,https-server \
      --quiet
  fi
}

if [[ "$MODE" == "create-vm" ]]; then
  ensure_gcp_vm
  echo ""
  echo "VM ready. Next, SSH into it and run --up:"
  echo "  gcloud compute ssh $VM_NAME --zone=$ZONE"
  echo "  git clone https://github.com/prachyasuman2396-arch/student_assistant.git && cd student_assistant"
  echo "  ./deploy/gcp-deploy.sh --up"
  exit 0
fi

if [[ "$MODE" == "one-click" ]]; then
  ensure_gcp_vm

  GROQ_VAL="${GROQ_API_KEY:-}"
  GEMINI_VAL="${GEMINI_API_KEY:-}"
  TAVILY_VAL="${TAVILY_API_KEY:-}"
  if [[ -z "$GROQ_VAL" && -t 0 ]]; then
    read -r -p "Enter GROQ_API_KEY: " GROQ_VAL
  fi
  if [[ -z "$GEMINI_VAL" && -t 0 ]]; then
    read -r -p "Enter GEMINI_API_KEY: " GEMINI_VAL
  fi
  if [[ -z "$TAVILY_VAL" && -t 0 ]]; then
    read -r -p "Enter TAVILY_API_KEY (optional, press Enter to skip): " TAVILY_VAL
  fi

  echo "Waiting for SSH on $VM_NAME..."
  SSH_READY=0
  for _ in $(seq 1 24); do
    if gcloud compute ssh "$VM_NAME" --zone="$ZONE" --quiet --command="true" >/dev/null 2>&1; then
      SSH_READY=1
      break
    fi
    sleep 5
  done
  if [[ "$SSH_READY" -ne 1 ]]; then
    echo "Timed out waiting for SSH on $VM_NAME. Run: gcloud compute ssh $VM_NAME --zone=$ZONE" >&2
    exit 1
  fi

  REMOTE_REPO_DIR="student_assistant"
  REPO_URL="${REPO_URL:-https://github.com/prachyasuman2396-arch/student_assistant.git}"
  echo "Deploying Presum AI onto $VM_NAME..."
  {
    printf 'export GROQ_API_KEY=%q\n' "$GROQ_VAL"
    printf 'export GEMINI_API_KEY=%q\n' "$GEMINI_VAL"
    printf 'export TAVILY_API_KEY=%q\n' "$TAVILY_VAL"
    [[ -n "${DOMAIN:-}" ]] && printf 'export DOMAIN=%q\n' "$DOMAIN"
    cat <<EOF
set -euo pipefail
command -v git >/dev/null 2>&1 || (sudo apt-get update && sudo apt-get install -y git)
if [ ! -d "$REMOTE_REPO_DIR" ]; then
  git clone "$REPO_URL" "$REMOTE_REPO_DIR"
fi
cd "$REMOTE_REPO_DIR"
git pull --ff-only || true
chmod +x deploy/gcp-deploy.sh
./deploy/gcp-deploy.sh --up
EOF
  } | gcloud compute ssh "$VM_NAME" --zone="$ZONE" --quiet --command="bash -s"
  exit 0
fi

# --- VM Setup & Launch (--up) ---
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v docker >/dev/null 2>&1; then
  echo "Installing Docker Engine and Compose plugin..."
  sudo apt-get update
  sudo apt-get install -y ca-certificates curl openssl
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER" || true
fi

DOCKER_CMD="docker"
if ! docker info >/dev/null 2>&1; then
  DOCKER_CMD="sudo docker"
fi

detect_domain() {
  if [[ -n "${DOMAIN:-}" ]]; then
    echo "$DOMAIN"
    return
  fi
  local gcp_ip
  gcp_ip="$(curl -fsS --max-time 2 -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip 2>/dev/null || true)"
  if [[ -n "$gcp_ip" ]]; then
    echo "${gcp_ip}.sslip.io"
    return
  fi
  local pub_ip
  pub_ip="$(curl -fsS --max-time 3 https://api.ipify.org 2>/dev/null || true)"
  if [[ -n "$pub_ip" ]]; then
    echo "${pub_ip}.sslip.io"
    return
  fi
  echo "localhost"
}

gen_secret() {
  local bytes="${1:-24}"
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -base64 "$bytes" | tr -d '\n/+=' | cut -c1-"$((bytes * 4 / 3))"
  else
    python3 -c "import secrets; print(secrets.token_urlsafe($bytes))"
  fi
}

upsert_env() {
  local file="$1" key="$2" val="$3"
  python3 - "$file" "$key" "$val" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
key, val = sys.argv[2], sys.argv[3]
lines = path.read_text().splitlines() if path.exists() else []
prefix = f"{key}="
out = []
replaced = False
for line in lines:
    if line.startswith(prefix):
        out.append(f"{key}={val}")
        replaced = True
    else:
        out.append(line)
if not replaced:
    out.append(f"{key}={val}")
path.write_text("\n".join(out) + "\n")
PY
}

if [[ ! -f .env ]]; then
  echo "Generating production .env from .env.example..."
  cp .env.example .env

  SITE_HOST="$(detect_domain)"
  if [[ "$SITE_HOST" == "localhost" ]]; then
    PUBLIC_URL="http://localhost"
    SITE_ADDR=":80"
  else
    PUBLIC_URL="https://${SITE_HOST}"
    SITE_ADDR="$SITE_HOST"
  fi

  PG_PASS="$(gen_secret 24)"
  RD_PASS="$(gen_secret 24)"
  JWT_KEY="$(gen_secret 48)"

  GROQ_VAL="${GROQ_API_KEY:-}"
  GEMINI_VAL="${GEMINI_API_KEY:-}"
  TAVILY_VAL="${TAVILY_API_KEY:-}"
  if [[ -z "$GROQ_VAL" && -t 0 ]]; then
    read -r -p "Enter GROQ_API_KEY: " GROQ_VAL
  fi
  if [[ -z "$GEMINI_VAL" && -t 0 ]]; then
    read -r -p "Enter GEMINI_API_KEY: " GEMINI_VAL
  fi
  if [[ -z "$TAVILY_VAL" && -t 0 ]]; then
    read -r -p "Enter TAVILY_API_KEY (optional, press Enter to skip): " TAVILY_VAL
  fi

  upsert_env .env "ENVIRONMENT" "production"
  upsert_env .env "DEBUG" "false"
  upsert_env .env "WEB_CONCURRENCY" "${WEB_CONCURRENCY:-1}"
  upsert_env .env "POSTGRES_USER" "student_app"
  upsert_env .env "POSTGRES_PASSWORD" "$PG_PASS"
  upsert_env .env "REDIS_PASSWORD" "$RD_PASS"
  upsert_env .env "JWT_SECRET_KEY" "$JWT_KEY"
  upsert_env .env "CORS_ORIGINS" "[\"${PUBLIC_URL}\"]"
  upsert_env .env "PUBLIC_SITE_ADDRESS" "$SITE_ADDR"
  upsert_env .env "PUBLIC_URL" "$PUBLIC_URL"
  upsert_env .env "REFRESH_COOKIE_SAMESITE" "strict"
  upsert_env .env "TRUST_PROXY_HEADERS" "true"
  upsert_env .env "FORWARDED_ALLOW_IPS" "*"
  upsert_env .env "LANGSMITH_TRACING" "false"
  upsert_env .env "GUEST_CHAT_ENABLED" "true"
  [[ -n "$GROQ_VAL" ]] && upsert_env .env "GROQ_API_KEY" "$GROQ_VAL"
  [[ -n "$GEMINI_VAL" ]] && upsert_env .env "GEMINI_API_KEY" "$GEMINI_VAL"
  [[ -n "$TAVILY_VAL" ]] && upsert_env .env "TAVILY_API_KEY" "$TAVILY_VAL"
else
  echo "Using existing .env (keeping configured secrets/variables)."
fi

echo "Building and starting Presum AI stack..."
$DOCKER_CMD compose -f docker-compose.yml -f docker-compose.prod.yml up --build -d

SITE_URL="$(grep -E '^PUBLIC_URL=' .env | head -n1 | cut -d= -f2- | tr -d '"')"
echo ""
echo "Deployment launched!"
echo "URL: ${SITE_URL:-http://<vm-ip>}"
echo "Watch first-boot model download logs with:"
echo "  $DOCKER_CMD compose -f docker-compose.yml -f docker-compose.prod.yml logs -f backend"
