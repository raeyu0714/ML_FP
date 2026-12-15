"""Engineering bounds for a full Hybrid run; not part of the training recipe."""
from dataclasses import dataclass
import os

MIB=2**20
GIB=2**30
DAY=86400
DATA_CHECKPOINT_BYTES=MIB
SHARED_RESERVE_BYTES=5*GIB
DEFAULT_DATA_STORE_BYTES=8*GIB
MAX_RUN_WALL_SECONDS=23*3600
DEFAULT_RUN_WALL_SECONDS=MAX_RUN_WALL_SECONDS
CHECKPOINT_RESERVE_SECONDS=900
DEFAULT_RPC_TIMEOUT_SECONDS=3600

@dataclass(frozen=True)
class LongRunPolicy:
    data_store_bytes: int
    wall_seconds: int
    rpc_timeout_seconds: int

    def __post_init__(self):
        for name,low,high in (
            ('data_store_bytes',64*MIB,128*GIB),
            ('wall_seconds',CHECKPOINT_RESERVE_SECONDS+1,MAX_RUN_WALL_SECONDS),
            ('rpc_timeout_seconds',1,DAY)):
            value=getattr(self,name)
            if type(value) is not int or not low<=value<=high:
                raise ValueError(f'Invalid long-run engineering bound: {name}')

def training_cutoff(started,policy):
    """Do not admit a new window in the final 15 minutes of the allocation."""
    return started+policy.wall_seconds-CHECKPOINT_RESERVE_SECONDS

def resolve_long_run_policy(args, env=None):
    env=os.environ if env is None else env
    def read(name,key,default):
        value=getattr(args,name,None)
        return int(env.get(key,default) if value is None else value)
    return LongRunPolicy(
        read('data_store_bytes','HYBRID_DATA_STORE_BYTES',DEFAULT_DATA_STORE_BYTES),
        read('run_wall_seconds','HYBRID_RUN_WALL_SECONDS',DEFAULT_RUN_WALL_SECONDS),
        read('rpc_timeout_seconds','HYBRID_RPC_TIMEOUT_SECONDS',DEFAULT_RPC_TIMEOUT_SECONDS))
