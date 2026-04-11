# INCIDENT RESPONSE PLAYBOOK: DATABASE CLUSTER FAILURE

## SEVERITY: P0 (CRITICAL)

### SYMPTOMS
- API latency > 5 seconds
- 5xx errors across all microservices
- Database connection pool exhaustion

### IMMEDIATE ACTIONS (FIRST 5 MINUTES)
1.  **Declare Incident**: Post in `#war-room-incidents` and page the On-Call DBA.
2.  **Redirect Traffic**: Route all non-essential traffic to the static "Maintenance" page via Cloudflare Workers.
3.  **Check Replica Lag**: Run `SELECT now() - pg_last_xact_replay_timestamp() AS replication_lag;` on the standby node.

### RECOVERY STEPS
1.  **Failover**: If the Primary node is unresponsive for > 60 seconds, initiate the Patroni failover sequence.
2.  **Drain Connections**: Use `pg_terminate_backend()` to clear ghost sessions if the connection pool is locked.
3.  **Scale Up**: Trigger the Auto-Scaling Group (ASG) for the Read-Replica cluster to handle the re-indexing load.

### COMMUNICATION PLAN
-   **T+15 min**: Internal status update to Engineering Leadership.
-   **T+30 min**: Public status page update (status.globaltech.io).
-   **T+60 min**: Post-mortem drafting begins.

## CONTACTS
- Primary DBA: @dba_pro_max
- SRE Lead: @sre_ninja
- Infrastructure: @aws_wizard
