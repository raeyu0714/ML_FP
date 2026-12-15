"""Load exact pinned author model definitions without executing its CLI imports.

No edits to third-party classes, architecture, loss or forward methods. The
training script imports an unavailable optional benchmark at module scope.
Only its exact kde/BasicLayer/XFeatModel definitions are compiled unchanged.
"""
import ast
import hashlib
from pathlib import Path

TRAIN_SOURCE_SHA256 = '967934d11ef2f4732cb9274b80714d107f78ea38a3bbf8b6bb66150f96d0108e'
DEFINITIONS = ('kde', 'BasicLayer', 'XFeatModel')


def definition_tree(source, names=DEFINITIONS):
    tree = ast.parse(source)
    selected = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
                and node.name in names]
    if tuple(node.name for node in selected) != tuple(names):
        raise ValueError('Author model definitions missing, duplicated or reordered')
    return ast.Module(body=selected, type_ignores=[])


def verified_source(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Pinned training source must be a regular file')
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TRAIN_SOURCE_SHA256:
        raise ValueError('Author training source differs from pinned exact bytes')
    return raw.decode('utf-8')


def training_model_class(path):
    # Called only after native repo/runtime provenance checks by the Ray entry.
    # Deferred imports also keep the driver/worker bootstrap Torch-independent.
    import math
    import numpy as np
    import torch
    from PIL import Image
    from torchvision.transforms import ToTensor
    source = verified_source(path)
    namespace = {'__name__': 'g2l_pinned_author_tiny', '__file__': str(path),
                 'torch': torch, 'nn': torch.nn, 'F': torch.nn.functional,
                 'np': np, 'math': math, 'Path': Path, 'Image': Image,
                 'ToTensor': ToTensor}
    exec(compile(definition_tree(source), str(path), 'exec'), namespace)
    return namespace['XFeatModel']


def strict_transfer(source_model, destination_model):
    """No key rewriting, fallback initializations or silent partial loads."""
    import torch
    source = source_model.state_dict()
    destination = destination_model.state_dict()
    if set(source) != set(destination):
        raise ValueError('Training/public runtime state keys differ')
    for key, value in source.items():
        if value.shape != destination[key].shape or value.dtype != destination[key].dtype:
            raise ValueError('Training/public runtime state shape/dtype differs: '+key)
    outcome = destination_model.load_state_dict(source, strict=True)
    if outcome.missing_keys or outcome.unexpected_keys:
        raise ValueError('Native strict weight transfer was incomplete')
    transferred = destination_model.state_dict()
    if any(not torch.equal(value, transferred[key]) for key, value in source.items()):
        raise ValueError('Transferred model state bytes differ')
    return {'strict': True, 'state_entries': len(source), 'keys_rewritten': 0,
            'all_tensors_equal': True}


def qualify_public_runtime(training_model, full_backbone, check=lambda: None):
    """Real Torch/CUDA qualification on synthetic images, not benchmark/AUC.

    Uses separate copies; exact training branch and exact-softmax eval compare
    all scale outputs, while approximate public inference is only shape/finite
    checked. Explicitly reproduces the training-script amax indexing failure.
    Does not claim approximate and exact-softmax outputs should be identical.
    """
    import copy
    import torch
    from romatch.models.tiny import TinyRoMa
    device = training_model.device
    if device.type != 'cuda':
        raise ValueError('Native public-runtime qualification requires CUDA')
    devices = [device.index if device.index is not None else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(53)
        torch.cuda.manual_seed_all(53)
        native = copy.deepcopy(training_model).to(device)
        public = TinyRoMa(xfeat=copy.deepcopy(full_backbone), freeze_xfeat=False,
                          exact_softmax=False).to(device)
        evidence = {'schema': 'tiny-public-runtime-qualification-v1',
                    'model_updates': 0, 'AUC_measured': False, 'seed': 53,
                    'data': 'synthetic_uniform_RGB', 'transfer': strict_transfer(native, public),
                    'training_sample_thresh': native.sample_thresh,
                    'public_sample_thresh': public.sample_thresh, 'comparisons': []}
        for height, width in [(64, 64), (128, 160)]:
            check()
            batch = {'im_A': torch.rand(1, 3, height, width, device=device),
                     'im_B': torch.rand(1, 3, height, width, device=device)}
            for mode in ('training_branch', 'exact_softmax_eval'):
                strict_transfer(native, public)
                native.train(mode == 'training_branch')
                public.train(mode == 'training_branch')
                native.exact_softmax = public.exact_softmax = True
                with torch.no_grad():
                    first, second = native(batch), public(batch)
                maximum = 0.
                if set(first) != {4, 8} or set(second) != {4, 8}:
                    raise ValueError('Native scales changed')
                for scale in (4, 8):
                    for key in ('flow', 'certainty'):
                        a, b = first[scale][key], second[scale][key]
                        if (a.shape != b.shape or not torch.isfinite(a).all()
                                or not torch.isfinite(b).all()
                                or not torch.allclose(a, b, rtol=1e-5, atol=1e-6)):
                            raise ValueError('Training/public branch output mismatch')
                        maximum = max(maximum, float((a-b).abs().max()))
                evidence['comparisons'].append({'input_hw': [height, width], 'mode': mode,
                                               'max_abs_difference': maximum,
                                               'rtol': 1e-5, 'atol': 1e-6})
                del first, second
            native.eval()
            public.eval()
            native.exact_softmax = public.exact_softmax = False
            with torch.no_grad():
                warp, certainty = public.match(batch['im_A'], batch['im_B'])
            if (warp.shape != (1, height, width, 4) or certainty.shape != (1, height, width)
                    or not torch.isfinite(warp).all() or not torch.isfinite(certainty).all()):
                raise ValueError('Public approximate runtime returned invalid dense output')
            try:
                with torch.no_grad():
                    native(batch)
            except IndexError as exc:
                if 'indices' not in str(exc):
                    raise
                evidence.setdefault('author_approximate_failure_reproduced', []).append(
                    {'input_hw': [height, width], 'type': type(exc).__name__, 'error': str(exc)})
            else:
                raise ValueError('Expected pinned amax indexing difference not reproduced')
            del batch, warp, certainty
            check()
        evidence['status'] = 'completed_synthetic_CUDA_runtime_qualification'
        return evidence
