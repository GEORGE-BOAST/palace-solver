#!/usr/bin/env bash
# Build the site and publish it. Run from anywhere; needs AWS credentials (AWS_PROFILE)
# and an applied Terraform state in this folder.
set -euo pipefail
cd "$(dirname "$0")"
bucket=$(terraform output -raw bucket)
dist=$(terraform output -raw distribution_id)
(cd ../web && pnpm install --frozen-lockfile && pnpm build)
# Hashed files never change, so browsers may keep them for a year; index.html is always rechecked.
aws s3 sync ../web/dist "s3://$bucket" --delete --exclude index.html \
  --cache-control "public,max-age=31536000,immutable"
aws s3 cp ../web/dist/index.html "s3://$bucket/index.html" \
  --cache-control "no-cache" --content-type "text/html; charset=utf-8"
aws cloudfront create-invalidation --distribution-id "$dist" --paths "/index.html" "/" >/dev/null
terraform output -raw url; echo
