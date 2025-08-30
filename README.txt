
HF Orchestrator — Agent Mode (Drop22)

What’s new
- The Agent writes a **visible activity feed** into the **target Space repo** at `.agent/activity.jsonl`, so you can see exactly what it did: pushes, restarts, stage transitions, and which playbooks were applied.
- You can view it in the target Space: **Files and versions → .agent/activity.jsonl**.

How to use
1) Create/open a Docker Space for the **Agent** and upload these files.
2) Add `HF_TOKEN` in Settings → Variables and secrets.
3) Open the Agent UI, fill Target Namespace/Space/Git URL, click **Run Agent**.
4) Watch the on-page logs and, in the target Space, open `.agent/activity.jsonl` for the persistent timeline.
