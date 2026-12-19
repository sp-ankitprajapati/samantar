#!/usr/bin/env bash
# Connect this GitHub repository to your AWS account so GitHub Actions can
# deploy Samantar. Run it once in AWS CloudShell, in the region you deploy to.
#
# It creates:
#   1. GitHub's OpenID Connect identity provider in IAM (if it is missing)
#   2. an IAM role that only workflows on this repo's main branch can assume
# No access keys are created, printed or stored anywhere.
#
# Usage: bash bootstrap-aws.sh [owner/repo]
set -euo pipefail

REPO="${1:-sp-ankitprajapati/samantar}"
ROLE_NAME="samantar-github-deploy"
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
PROVIDER_ARN="arn:aws:iam::${ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com"

if aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$PROVIDER_ARN" >/dev/null 2>&1; then
  echo "GitHub identity provider already exists."
else
  aws iam create-open-id-connect-provider \
    --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com >/dev/null
  echo "Created the GitHub identity provider."
fi

# GitHub's OIDC subject may name the repository with its numeric IDs
# (repo:owner@OWNER_ID/name@REPO_ID:...), so trust both forms.
IDS=$(curl -fsS "https://api.github.com/repos/${REPO}" \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r["owner"]["id"], r["id"])')
read -r OWNER_ID REPO_ID <<< "$IDS"
SUB_NAMES="repo:${REPO}:ref:refs/heads/main"
SUB_IDS="repo:${REPO%%/*}@${OWNER_ID}/${REPO##*/}@${REPO_ID}:ref:refs/heads/main"

TRUST=$(mktemp)
cat > "$TRUST" <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "${PROVIDER_ARN}"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {
        "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
        "token.actions.githubusercontent.com:sub": ["${SUB_NAMES}", "${SUB_IDS}"]
      }
    }
  }]
}
EOF

if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$ROLE_NAME" --policy-document "file://$TRUST"
  echo "Updated role $ROLE_NAME."
else
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document "file://$TRUST" \
    --description "GitHub Actions deploys Samantar from ${REPO} main" >/dev/null
  echo "Created role $ROLE_NAME."
fi
# Deploying creates IAM roles, Lambda functions, a VPC and more, so the role
# needs broad rights. Only the main branch of this one repository can use it.
aws iam attach-role-policy --role-name "$ROLE_NAME" \
  --policy-arn arn:aws:iam::aws:policy/AdministratorAccess
rm -f "$TRUST"

ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}"
cat <<EOF

Done. Last step, in GitHub:
  1. Open https://github.com/${REPO}/settings/variables/actions/new
  2. Name: AWS_ROLE_ARN
  3. Value: ${ROLE_ARN}
  4. Click "Add variable", then re-run the latest workflow (or push a commit).
EOF
