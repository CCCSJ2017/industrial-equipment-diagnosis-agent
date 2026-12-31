# Project audit and evidence boundary

## What this project demonstrates

This repository is an industrial knowledge-base and fault-assistance prototype. It demonstrates document ingestion, metadata-preserving chunking, hybrid retrieval, rule-based fault ranking, conflict handling, evidence citations, safety-oriented abstention, offline evaluation and a separate public sensor-failure benchmark.

## Evidence classification

| Result | Classification | How to describe it |
| --- | --- | --- |
| Recall, MRR and Top-k accuracy | Offline evaluation result | Measured on the bundled synthetic or manually authored cases |
| Safety precision and recall | Regression result | It is not a certification of real maintenance safety |
| Latency | Local process benchmark | It excludes network, model-serving and plant-system latency |
| AI4I sensor metrics | Public holdout result | It evaluates failure risk on the public AI4I dataset, not the text diagnosis rules |
| Diagnostic answer | Assistance output | It must not authorize maintenance or bypass a site procedure |

The knowledge documents, fault rules and evaluation cases are self-built de-identified examples. The current version does not call an external large language model and does not connect to PLC, MES, CMMS or sensor streams.

## Reproducible workflow

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python run_project.py
    python -m pytest -q

The startup validation checks document IDs, chunk references, fault-rule references, evaluation labels and evidence annotations before evaluation begins.

## Before using plant data

Require equipment-engineer review of the documents and rules. Add equipment model and controller version, access control, audit logging, approval workflow, escalation rules and a validated source for each cited maintenance instruction.

## Resume wording

Use “industrial equipment knowledge-base and fault-assistance prototype”. Describe metrics as results on the bundled evaluation sets, not as real maintenance accuracy.
