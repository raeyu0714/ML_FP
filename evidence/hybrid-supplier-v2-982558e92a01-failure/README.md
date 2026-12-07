# Supplier V2 failed launch

- Job `cv-hybrid-v2-982558e92a01`: FAILED; commit `3c4e6acf7b93e7d550faadfcc928633deba3b8b5`.
- Resume D run `hybrid-sweep-94f0c8da10d0-d`: prelaunch four cells 72 updates, cursor 90595, five checkpoint hashes verified.
- Supplier V2 failed before first new window: `hybrid_persistent_supplier.py:176` `NameError: name 'pools' is not defined`. No V2 performance comparison is available.
- `ray-driver.log` is full Ray Jobs API driver output. `prelaunch-checkpoint-readback.log` records prelaunch verification. No source was modified.
