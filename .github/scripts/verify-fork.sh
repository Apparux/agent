#!/usr/bin/env bash
set -euo pipefail

fail() {
  echo "::error::[fork-guard] $*" >&2
  exit 1
}

echo "[fork-guard] Verifying Apparux/agent invariants..."

# 1. No leftover Git conflict markers in tracked files (excluding sync helper scripts)
if git grep -nE '^(<<<<<<< |>>>>>>> |\|\|\|\|\|\|\| )' -- . ':!.github/scripts/' >/dev/null 2>&1; then
  git grep -nE '^(<<<<<<< |>>>>>>> |\|\|\|\|\|\|\| )' -- . ':!.github/scripts/' >&2
  fail "Found unresolved Git conflict markers"
fi

# 2. Cargo.toml fork metadata
grep -Fq 'repository = "https://github.com/Apparux/agent"' Cargo.toml \
  || fail "Cargo.toml lost repository = https://github.com/Apparux/agent"

# 3. release.yml custom Ed25519 PUBLIC_KEY matching Apparux/monitor AGENT_SIGNING_KEY
grep -Fq 'MCowBQYDK2VwAyEAUGVqo0O8jLQGOv6eGKCoNN2S1H7HGOCDZf76JPgeblU=' .github/workflows/release.yml \
  || fail ".github/workflows/release.yml lost custom fork Ed25519 PUBLIC_KEY"

# 4. CI fork E2E gates intact
grep -Fq 'repository: Apparux/monitor' .github/workflows/ci.yml \
  || fail ".github/workflows/ci.yml lost Apparux/monitor E2E checkout"
grep -Fq 'ROUTE_E2E=1' .github/workflows/ci.yml \
  || fail ".github/workflows/ci.yml lost ROUTE_E2E=1 check"

# 5. Core fork feature files still present
[[ -f src/route.rs ]] || fail "Required fork file missing: src/route.rs"
[[ -d src/route ]] || fail "Required fork directory missing: src/route"

echo "[fork-guard] All Apparux/agent invariants verified."
