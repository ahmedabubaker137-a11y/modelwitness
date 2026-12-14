# Dataset lifecycle and retention

The API owns one local state directory. SQLite metadata, credential hashes, uploaded
datasets, reviewed model artifacts, jobs, reviews and monitoring records live there.
Owner/role checks protect reads, downloads, predictions and deletion. Raw datasets
are not pushed to GitHub or automatically transferred to another service.

An owner or administrator can delete an owned dataset through the API/dashboard.
Active jobs cause a conflict rather than racing a worker. Deletion removes the
dataset and related model/job/review artifacts and monitoring stream data. The
monitoring error-budget ledger retains anti-reuse state as described in
[monitoring.md](monitoring.md); deleting a window must not reset statistical spending.
Tests exercise ownership, active-job conflicts, model cleanup, recovery and ledger
persistence.

Reports may contain feature values. Exporting creates an operator-owned copy;
deletion cannot recall downloaded files or copies retained in snapshots or by a
third party. Operators set access, retention and deletion policies for those copies.

Persistent hosts must preserve the volume across deploys and test service restart.
Back up SQLite with its supported online backup mechanism or stop the service
before snapshotting the complete volume. Copying a live main database without its
WAL is unsafe. Backups need access controls and encryption appropriate to the actual
host. Do not restore an old monitoring ledger and treat spent error budgets as
unused; retain the latest ledger or use a new independently justified allocation.

Section 13 requires protected access and dataset deletion, not a new backup hosting
or key-management service. No provider encryption/retention configuration is claimed
before an actual deployment verifies it.
