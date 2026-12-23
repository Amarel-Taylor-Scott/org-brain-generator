# What is in this repository, and what Teleion Labs runs

This repository is an open-source engine under the MIT License. It builds an Org Brain workspace on your own machine or your own cloud account. You run it, and you own everything it makes.

The [Teleion Org Brain](https://teleionlabs.com/brain) is the service that Teleion Labs runs. Your Org Brain is a combined graph and vector database that supercharges your bots and agents. More value, faster answers, smarter responses, from the first day. No engineers needed.

| | This repository | Teleion Org Brain |
| :--- | :--- | :--- |
| Who runs it | You | Teleion Labs |
| Where it runs | Your machine or your own cloud account | At one address that your assistants connect to |
| Who it is for | People who write programs | Businesses that use bots and have no engineers |
| License or price | MIT License | $49 a month, customer support, 30-day refund, no questions asked |

## In this repository

- A generator for complete workspaces: `7` presets over `6` axes that can be combined.
- A scoring engine from `0` to `100` that keeps support and contradiction apart.
- `12` sets of questions with `96` questions, and `24` labels in `5` groups.
- Vectors that are worked out on your machine without any service, and slots for a service of your choice.
- Checks that stop a build: secrets, separation of tenants, and values written into the code.

## Quickstart

```bash
# See the scoring dimensions and the question sets
org-brain-generator analog-dimensions
org-brain-generator analog-question-sets

# Make a workspace with SQLite and test it
org-brain-generator generate --preset solo_local_sqlite --out-dir ./my_org_brain
org-brain-generator smoke-test ./my_org_brain

# Label a record
org-brain-generator analog-tag record.json --regime strict_audit
```

The formats are plain JSON and are named in each file, so you can take what you made to another place at any time.
