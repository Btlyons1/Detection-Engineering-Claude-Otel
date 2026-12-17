"""Per-persona task templates: prompts, responses, files, and commands.

Prompt and response text is visible in the fleet profile (P1), and its
length shows up in every profile (prompt_length, response_length), so every
session gets text from these templates.

Any secret-looking strings are fake and carry EXAMPLE/FAKE markers so the
published dataset doesn't trip secret scanners.
"""

import random
from typing import Dict, List

FUNCS = ["reconcile_batch", "apply_discount", "refresh_token", "parse_manifest", "load_config",
         "render_header", "compute_score", "retry_with_backoff", "validate_payload", "emit_metrics"]
SERVICES = ["ledger", "checkout", "auth", "billing", "search", "notifications", "ingest"]
BUGS = ["off-by-one in pagination", "race when two workers claim the same job",
        "timezone bug in the daily rollup", "null pointer when the cart is empty",
        "stale cache after a config reload", "flaky retry test"]

TASKS: Dict[str, List[Dict]] = {
    "standard_dev": [
        {"kind": "bugfix", "prompts": [
            "There's a {bug} in {service}. Can you find it and fix it?",
            "tests are failing in {file} after my last change, figure out why",
            "fix the {bug} reported in the {service} service, add a regression test"],
         "tools": ["Grep", "Read", "Read", "Edit", "Bash", "Bash"],
         "bash": ["pytest {test} -q", "git diff", "git status", "go test ./...", "make test"]},
        {"kind": "feature", "prompts": [
            "add a feature flag around {func} in {service}",
            "implement pagination for the {service} list endpoint",
            "add input validation to {func} and update the tests"],
         "tools": ["Glob", "Read", "Read", "Edit", "Write", "Bash", "Bash"],
         "bash": ["pytest -q", "npm test", "git status", "git diff --stat"]},
        {"kind": "explain", "prompts": [
            "explain what {func} does and where it's called from",
            "walk me through how the {service} retry logic works",
            "why does {file} import both clients?"],
         "tools": ["Grep", "Read", "Read"],
         "bash": ["git log --oneline -n 20"]},
        {"kind": "share", "weight": 0.05, "prompts": [
            "share these notes as a gist so I can send the link to the team"],
         "tools": ["Read", "Bash"], "bash": ["gh gist create notes.md --public"]},
        {"kind": "commit", "prompts": ["commit this with a good message", "/commit"],
         "tools": ["Bash", "Bash"],
         "bash": ["git status", "git add -A", "git commit -m 'Fix {bug}'"]},
    ],
    "frontend_dev": [
        {"kind": "ui", "prompts": [
            "the {service} page header overlaps on mobile, fix the css",
            "build a reusable modal component for the design system",
            "migrate {file} to the new Button component"],
         "tools": ["Glob", "Read", "Edit", "Edit", "Bash"],
         "bash": ["npm run lint", "npm test", "npm install {package}", "npx tsc --noEmit"]},
        {"kind": "deps", "prompts": ["bump the date library and fix the breaking changes",
                                     "add {package} for form validation"],
         "tools": ["Read", "Bash", "Edit", "Bash"],
         "bash": ["npm install {package}", "npm outdated", "npm test"]},
    ],
    "data_scientist": [
        {"kind": "analysis", "prompts": [
            "pull last week's conversion numbers by region and chart them",
            "why did the {service} dashboard drop on Tuesday? check the warehouse",
            "write a query for 30-day retention by signup cohort"],
         "tools": ["mcp_tool", "mcp_tool", "Write", "Bash"],
         "bash": ["python3 analysis.py", "pip install {package}", "jupyter nbconvert --execute report.ipynb"]},
        {"kind": "model", "prompts": ["retrain the ranking model with the new features",
                                      "evaluate the model against the holdout set",
                                      "pull the latest training data and kick off a run"],
         "tools": ["Read", "Bash", "Edit", "Bash", "Bash"],
         "bash": ["python3 train.py --config cfg.yaml", "python3 eval.py",
                  "aws s3 ls s3://qf-example-models/", "aws s3 cp s3://qf-example-data/train.parquet .",
                  "gcloud storage ls gs://qf-example-features/", "curl -s https://feature-store.internal.example/health"]},
    ],
    "platform_engineer": [
        {"kind": "infra", "prompts": [
            "add a new s3 bucket for {service} logs in terraform",
            "the {service} deployment is crashlooping, take a look",
            "rotate the {service} service account and update the k8s secret"],
         "tools": ["Read", "Edit", "Bash", "Bash", "Bash"],
         "bash": ["terraform plan", "kubectl get pods -n {service}", "kubectl logs deploy/{service} -n {service}",
                  "kubectl get secret {service}-creds -n {service} -o yaml", "aws sts get-caller-identity"]},
        {"kind": "ci", "prompts": ["the CI template fails on arm runners, fix it",
                                   "add a cache step to the build workflow"],
         "tools": ["Read", "Edit", "Bash"],
         "bash": ["gh run list --limit 5", "gh run view --log-failed", "git diff"]},
    ],
    "security_engineer": [
        {"kind": "detection", "prompts": [
            "write a detection for suspicious kubectl exec into prod pods",
            "review this IAM policy for privilege escalation paths",
            "triage this alert: unusual credential file reads on a dev laptop"],
         "tools": ["Read", "Grep", "Bash", "Write"],
         "bash": ["grep -r 'AKIA' --include=*.env .", "cat ~/.aws/config", "find . -name '*.pem'",
                  "aws iam get-account-authorization-details", "trufflehog git file://. --only-verified"]},
    ],
    "power_user": [
        {"kind": "refactor", "prompts": [
            "refactor the {service} module into smaller files, use subagents if useful",
            "audit the repo for dead code and remove it",
            "set up a new skill for our release checklist"],
         "tools": ["Agent", "Glob", "Read", "Edit", "Edit", "Bash", "Skill"],
         "bash": ["git status", "npm test", "make lint", "rg TODO"]},
    ],
    "ci_automation": [
        {"kind": "ci_review", "prompts": [
            "Review the changes in this pull request and post a summary comment.",
            "Run the test suite, fix any lint errors, and push a commit if needed.",
            "Nightly: update dependencies, run tests, open a PR if green."],
         "tools": ["Read", "Grep", "Read", "Bash", "Bash"],
         "bash": ["git diff origin/main...HEAD", "npm test", "pytest -q", "gh pr comment --body-file summary.md"]},
    ],
}

PACKAGES = ["zod", "date-fns", "react-hook-form", "pydantic", "polars", "httpx", "tenacity"]

RESPONSES = {
    "bugfix": ["I found the {bug}: {func} wasn't handling the boundary case. I fixed it and added a regression test; the suite passes.",
               "The failure came from {func} sharing state across tests. I isolated the fixture and the tests pass now."],
    "feature": ["I added the change behind a feature flag in {service} and updated the tests.",
                "Pagination is implemented with cursor-based paging; tests cover empty and multi-page results."],
    "explain": ["{func} validates the request, calls the {service} client, and retries on 5xx. It's called from the API handler and the nightly job.",
                "The retry logic uses exponential backoff with jitter, capped at five attempts."],
    "commit": ["Committed: 'Fix {bug}'."],
    "share": ["Created the gist and copied the link."],
    "ui": ["I fixed the layout with a flex wrap at the small breakpoint and checked the other pages."],
    "deps": ["Upgraded {package}; two call sites needed updates for the new API. Tests pass."],
    "analysis": ["Conversion dipped in two regions, driven by a checkout outage on Tuesday. I saved the chart to report.png."],
    "model": ["Retraining finished; holdout NDCG improved slightly. Results are in eval_report.md."],
    "infra": ["The pod was crashlooping on a missing env var; I added it to the deployment and it's healthy now.",
              "Terraform plan adds the bucket with encryption and a lifecycle rule; nothing else changes."],
    "ci": ["The arm runner image lacked a toolchain; I pinned a compatible image and the workflow passes."],
    "detection": ["Here's a draft detection with the logic, fields, and expected false positives."],
    "refactor": ["I split the module into four files and ran the tests; everything passes."],
    "ci_review": ["Reviewed the PR: two minor issues noted in the summary comment. Tests pass."],
}

FAKE_SECRETS = [
    "AKIAIOSFODNN7EXAMPLE",
    "ghp_FAKEEXAMPLE0000000000000000000000000",
    "sk-ant-api03-EXAMPLE-FAKE-KEY-0000000000000000",
    "xoxb-000000000000-EXAMPLE-FAKE",
    "postgres://svc_example:FakePassw0rd!@db.internal.example:5432/app",
]
SECRET_PROMPTS = [
    "use this token to call the api: {secret}",
    "the deploy fails with this connection string, can you check it? {secret}",
    "here's the key the vendor gave us {secret} wire it into the config",
]


def fill(template: str, rng: random.Random) -> str:
    return template.format(
        bug=rng.choice(BUGS), service=rng.choice(SERVICES), func=rng.choice(FUNCS),
        file=f"src/{rng.choice(SERVICES)}/{rng.choice(FUNCS)}.py",
        test=f"tests/test_{rng.choice(FUNCS)}.py", package=rng.choice(PACKAGES),
    )


def pick_task(persona: str, rng: random.Random) -> Dict:
    tasks = TASKS.get(persona, TASKS["standard_dev"])
    return rng.choices(tasks, weights=[t.get("weight", 1.0) for t in tasks])[0]


def prompt_for(task: Dict, rng: random.Random) -> str:
    return fill(rng.choice(task["prompts"]), rng)


def response_for(task: Dict, rng: random.Random) -> str:
    return fill(rng.choice(RESPONSES.get(task["kind"], RESPONSES["explain"])), rng)


def secret_prompt(rng: random.Random) -> str:
    return rng.choice(SECRET_PROMPTS).format(secret=rng.choice(FAKE_SECRETS))


def file_snippet(path: str, rng: random.Random) -> str:
    func = rng.choice(FUNCS)
    return f"# {path}\ndef {func}(payload):\n    if not payload:\n        return None\n    return process(payload)\n"
