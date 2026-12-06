"""Local explicit dependency injection for NativeWindowDecoder test fixtures.

Production implementation is the untouched `shared_window_native_data.py`;
this module only substitutes its builder dependency when the test env flag is set.
"""
import os

def build_native_decoder(*args, **kwargs):
    if os.environ.get('HYBRID_MOCK_PRODUCER')!='1':
        from shared_window_native_data import build_native_decoder as real
        return real(*args,**kwargs)
    from shared_window_native_data import NativeWindowDecoder
    class Dataset:
        def __getitem__(self,index):
            import torch
            return {'im_A':torch.randn(3,768,1024),'im_B':torch.randn(3,768,1024),
                'im_A_depth':torch.ones(1,768,1024),'im_B_depth':torch.ones(1,768,1024),
                'K1':torch.eye(3),'K2':torch.eye(3),'T_1to2':torch.eye(4),
                'im_A_path':'fixture-a','im_B_path':'fixture-b'}
    class Stream:
        def scope(self):
            from contextlib import nullcontext
            return nullcontext()
        def digest(self): return 'mock-stream'
        def state_dict(self): return {'mock':True}
    manifest=args[1]; manifest['rows']=[{'concat_index':i,'scene':'mock','pool':'mock','position':i,'endpoints':[{'image_path':'a'},{'image_path':'b'}]} for i in range(8)]
    return NativeWindowDecoder(Dataset(),manifest,args[2],stream=Stream(),collate=lambda xs:__collate(xs),check=kwargs.get('check',args[4]),start_update=kwargs.get('start_update',0),state=None)

def __collate(rows):
    import torch
    keys=rows[0].keys(); out={}
    for key in keys:
        values=[r[key] for r in rows]
        out[key]=torch.stack(values) if torch.is_tensor(values[0]) else values
    return out
