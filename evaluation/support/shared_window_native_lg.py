"""LG ladder updates on shared author-augmented MegaDepth inputs.

This is the controlled final-assignment ladder objective, NOT the complete
official LightGlue training recipe/auxiliary losses. The detector is fixed.
Eight single-pair backwards form one effective batch8 optimizer update; live
unfrozen descriptors are recomputed, never substituted with frozen cache.
"""
import copy
import hashlib
from pathlib import Path

from shared_window_plan import LG_ARMS, canonical_sha
from shared_window_rng import IndependentRNG, RNGBackend


def native_lg_recipe(arm,state):
    if arm not in LG_ARMS or state not in ('frozen','unfrozen'):
        raise ValueError('Exact LG rung/state required')
    from ray_cv_official_tiny import XFEAT_PIN,XFEAT_SHA,ROMA_PIN
    return dict(schema='shared-lg-cell-v1',arm=arm,feature_state=state,seed=53,
        physical_pair_batch=1,effective_batch_pairs=8,input_hw=[768,1024],
        full_updates=250000,pair_exposures=2000000,descriptor_dim=96,num_heads=1,
        depth=dict(lg_head=0,lg_self1=1,lg_pair1=1,lg_pair2=2,lg_pair6=6)[arm],
        top_k=4096,detection_threshold=.05,flash=False,mp=False,
        loss='final log assignment category-balanced bidirectional NLL',
        auxiliary_losses=False,official_lg_training_reproduction=False,
        optimizer='AdamW',matcher_lr=1e-4,backbone_lr=1e-5,weight_decay=.01,
        betas=[.9,.999],eps=1e-8,clip_norm=.01,lr_schedule='constant controlled ladder',
        bn_policy='heads train; live backbone evalBN; original detector eval/frozen',
        geometry=dict(coordinates='zero-based augmented input pixels',positive_radius_px=3.,
            negative_radius_px=5.,cycle_radius_px=3.,relative_depth_tolerance=.1,
            unknown='ignore, never dustbin',projection='pinned author warp_kpts half-pixel convention'),
        initialization='original XFeat; fresh common seed53 LG heads; no pretrained LG',
        source_identity=dict(xfeat=XFEAT_PIN,xfeat_sha256=XFEAT_SHA,geometry_roma=ROMA_PIN,
                             kornia='0.7.2'))


def build_reference(g2l_root):
    import torch
    from modules.xfeat import XFeat
    from ray_cv_official_tiny import XFEAT_SHA
    path=Path(g2l_root)/'third_party/accelerated_features/weights/xfeat.pt'
    if path.is_symlink(): raise ValueError('Pinned reference weights cannot be symlink')
    with path.open('rb') as handle:
        if hashlib.file_digest(handle,'sha256').hexdigest()!=XFEAT_SHA:
            raise ValueError('Original detector weight SHA changed')
    # Pass the validated state, not a hub constructor that could download.
    state=torch.load(path,map_location='cpu',weights_only=True)
    initializer=IndependentRNG(RNGBackend(torch=torch,cuda=True),seed=53)
    with initializer.scope():
        reference=XFeat(weights=state,top_k=4096,detection_threshold=.05).cuda().eval()
    for p in reference.parameters(): p.requires_grad_(False)
    return reference


def shared_lg_support(reference,batch,*,pair_observer=None,supervision_policy='strict-v1'):
    """Detect once per augmented image; geometry labels shared by all LG arms.

    Geometry operates on updated depths/K/T, not pre-augmentation cameras. Radii
    are explicitly in augmented input pixels, not the old pilot raw pixels.
    """
    import torch
    from romatch.utils.utils import warp_kpts
    from ladder_training_ops import sparse_labels
    if supervision_policy not in ('strict-v1','method-v2-preserve-ignore'):
        raise ValueError('Explicit versioned LG supervision policy required')
    if pair_observer is not None and not callable(pair_observer):
        raise ValueError('Diagnostic observer must be callable; supervision rules stay strict')
    h,w=batch['im_A'].shape[-2:]
    with torch.no_grad():
        detected=reference.detectAndCompute(torch.cat((batch['im_A'],batch['im_B'])),
                                            top_k=4096,detection_threshold=.05)
        if len(detected)!=16: raise ValueError('Reference detector must return16 image supports')
        # detectAndCompute is inference_mode: clone outside it for head autograd.
        features=[dict(xy=d['keypoints'].detach().clone(),
                       desc=d['descriptors'].detach().clone()) for d in detected]
        result=[]
        for index in range(8):
            a,b=features[index],features[index+8]
            xy=[a['xy'],b['xy']]
            if any(not len(p) for p in xy):
                raise ValueError('Empty detector support: preserve pair, do not silently resample')
            d=[batch['im_A_depth'][index:index+1],batch['im_B_depth'][index:index+1]]
            k=[batch['K1'][index:index+1],batch['K2'][index:index+1]]
            t=batch['T_1to2'][index:index+1]
            if t.shape[-2:]!=(4,4): raise ValueError('Native homogeneous T required')
            transforms=[t,torch.linalg.inv(t)]
            scale=xy[0].new_tensor((w,h))
            targets=[]; known=[]; diagnostic_sides=[]
            for side in (0,1):
                # XFeat points are zero-indexed; author K/depth grid uses .5.
                normalized=(2*(xy[side]+.5)/scale-1)[None].double()
                mask,warp=warp_kpts(normalized,d[side].double(),d[1-side].double(),
                    transforms[side].double(),k[side].double(),k[1-side].double(),
                    depth_interpolation_mode='bilinear',relative_depth_error_threshold=.1)
                backmask,back=warp_kpts(warp,d[1-side].double(),d[side].double(),
                    transforms[1-side].double(),k[1-side].double(),k[side].double(),
                    depth_interpolation_mode='bilinear',relative_depth_error_threshold=.1)
                projected=(warp[0]+1)*scale/2-.5
                cycle=((back[0]-normalized[0])*scale/2).norm(dim=-1)
                visible=mask[0].bool() & backmask[0].bool() & (cycle<=3.)
                visible &= torch.isfinite(projected).all(-1) & torch.isfinite(cycle)
                if pair_observer is not None:
                    diagnostic_sides.append(dict(detected_points=len(xy[side]),
                        forward_depth_visible=int(mask[0].bool().sum()),
                        backward_depth_visible=int(backmask[0].bool().sum()),
                        cycle_within_3px=int((cycle<=3.).sum()),
                        projected_finite=int(torch.isfinite(projected).all(-1).sum()),
                        joint_visible=int(visible.sum())))
                # Invalid NaN locations must not contaminate chunked NN distances.
                targets.append(torch.nan_to_num(projected)); known.append(visible)
            labels=sparse_labels(xy,targets,known,positive=3.,negative=5.)
            counts=dict(matched=[int((v>=0).sum()) for v in labels],
                        unmatched=[int((v==-1).sum()) for v in labels],
                        ignored=[int((v==-2).sum()) for v in labels])
            if pair_observer is not None:
                pair_observer(dict(pair_index=index,sides=diagnostic_sides,label_counts=counts,
                    image_paths=[batch['im_A_path'][index],batch['im_B_path'][index]],
                    depth_positive_pixels=[int((v>0).sum()) for v in d],
                    intrinsic_matrices=[v[0].detach().cpu().tolist() for v in k],
                    relative_pose=t[0].detach().cpu().tolist()))
            if (supervision_policy=='strict-v1'
                    and not sum(counts['matched'])+sum(counts['unmatched'])):
                raise ValueError('No supervised LG support: stop qualification, not reject architecture')
            result.append(dict(features=[a,b],labels=labels,counts=counts,hw=(h,w)))
    return result


def balanced_assignment_loss(scores,labels):
    """Keep the established category-balanced ladder loss, not rename official."""
    import torch
    parts=[]
    for side,y in enumerate(labels):
        matrix=scores[0] if side==0 else scores[0].T
        if y.shape!=(matrix.shape[0]-1,) or bool((y < -2).any()) or bool((y>=matrix.shape[1]-1).any()):
            raise ValueError('LG label/support mismatch')
        categories=[]
        for mask in (y>=0,y==-1):
            if bool(mask.any()):
                ids=torch.where(mask)[0]
                target=torch.where(y==-1,matrix.shape[1]-1,y)
                categories.append(-matrix[ids,target[mask]].mean())
        if categories: parts.append(torch.stack(categories).mean())
    if not parts: raise ValueError('No known labels; do not substitute easier pairs')
    return torch.stack(parts).mean()


class LGCellRuntime:
    def __init__(self,model,arm,state,*,rng_state):
        import torch
        import kornia
        if kornia.__version__!='0.7.2': raise ValueError('Pinned Kornia0.7.2 required')
        self.torch=torch; self.model=model; self.recipe=native_lg_recipe(arm,state)
        self.recipe['torch_version']=str(torch.__version__)
        self.recipe_sha=canonical_sha(self.recipe); self.cell_id=arm+'__'+state
        self.updates=0; self.failed=False; self.trainable=True
        self.rng=IndependentRNG(RNGBackend(torch=torch,cuda=True),state=rng_state)
        self.groups=model.optimizer_parameter_groups()
        wanted={'matcher'} | ({'xfeat_backbone_fusion'} if state=='unfrozen' else set())
        if set(self.groups)!=wanted: raise ValueError('LG optimizer ownership changed')
        self.parameters=[p for group in self.groups.values() for p in group]
        if len({id(p) for p in self.parameters})!=len(self.parameters):
            raise ValueError('Duplicate LG optimizer parameter')
        specs=[dict(params=list(ps),lr=1e-5 if name=='xfeat_backbone_fusion' else 1e-4,
                    group_name=name) for name,ps in self.groups.items()]
        self.optimizer=torch.optim.AdamW(specs,betas=(.9,.999),eps=1e-8,weight_decay=.01)

    def step(self,batch,*,cached):
        if self.failed: raise RuntimeError('Failed LG cell needs checkpoint restore')
        if len(cached)!=8 or batch['im_A'].shape[:2]!=(8,3):
            raise ValueError('Exact8 original paired inputs and common supports required')
        torch=self.torch
        try:
            with self.rng.scope():
                self.model.train(True); self.optimizer.zero_grad(set_to_none=True)
                losses=[]
                for index,support in enumerate(cached):
                    a,b=support['features']; xy=[a['xy'][None],b['xy'][None]]
                    if self.recipe['feature_state']=='unfrozen':
                        out=self.model.forward_lg(
                            [batch['im_A'][index:index+1],batch['im_B'][index:index+1]],xy)
                    else:
                        out=self.model.forward_cached(a['desc'][None],b['desc'][None],
                                                      *xy,support['hw'],support['hw'])
                    loss=balanced_assignment_loss(out,support['labels'])
                    if not bool(torch.isfinite(loss)): raise ValueError('Nonfinite LG loss')
                    (loss/8).backward(); losses.append(float(loss.detach()))
                    del out,loss  # One single-pair graph at a time, no retain_graph.
                norms={}
                for name,parameters in self.groups.items():
                    grads=[p.grad for p in parameters if p.grad is not None]
                    if (not grads or any(not bool(torch.isfinite(g).all()) for g in grads)
                            or not any(bool(torch.count_nonzero(g)) for g in grads)):
                        raise ValueError('Missing/zero/nonfinite LG gradients: '+name)
                    norms[name]=float(torch.stack([g.detach().norm() for g in grads]).norm())
                torch.nn.utils.clip_grad_norm_(self.parameters,.01); self.optimizer.step()
                if any(not bool(torch.isfinite(p).all()) for p in self.parameters):
                    raise ValueError('Nonfinite learned LG parameters')
                self.updates+=1; self.optimizer.zero_grad(set_to_none=True)
                return dict(loss=sum(losses)/8,optimizer_updates=1,parameters_validated=True,
                            group_grad_norms=norms,pair_losses=losses)
        except Exception:
            self.failed=True
            raise

    def state_dict(self):
        if self.failed: raise RuntimeError('Failed LG cannot publish advanced state')
        return dict(schema='shared-lg-checkpoint-v1',cell_id=self.cell_id,
            recipe=copy.deepcopy(self.recipe),recipe_sha256=self.recipe_sha,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict(),
            rng=self.rng.state_dict(),updates=self.updates,pair_exposures=self.updates*8)

    def load_state_dict(self,state):
        self._load_state_dict(state)

    def _load_state_dict(self,state,*,schema='shared-lg-checkpoint-v1',extra_keys=(),rng_backend=None):
        """Shared numeric/ownership validator; public v1 entry remains strict.

        A versioned subclass must validate its extra fields BEFORE this helper.
        This does not migrate or allow old checkpoints into a new recipe.
        """
        wanted={'schema','cell_id','recipe','recipe_sha256','model','optimizer','rng','updates','pair_exposures'}
        wanted.update(extra_keys)
        if (not isinstance(state,dict) or set(state)!=wanted or state['schema']!=schema
                or state['cell_id']!=self.cell_id or state['recipe']!=self.recipe
                or state['recipe_sha256']!=self.recipe_sha or type(state['updates']) is not int
                or not 0<=state['updates']<=250000 or state['pair_exposures']!=state['updates']*8):
            raise ValueError('LG checkpoint source/recipe/owner/progress drift')
        saved=state['optimizer']; current_opt=self.optimizer.state_dict()
        if not isinstance(saved,dict) or set(saved)!={'state','param_groups'}:
            raise ValueError('Invalid LG optimizer state')
        if saved['param_groups']!=current_opt['param_groups']:
            raise ValueError('LG optimizer ownership/order/settings changed')
        ids=[key for group in saved['param_groups'] for key in group['params']]
        if len(ids)!=len(set(ids)) or not set(saved['state'])<=set(ids):
            raise ValueError('Unowned or repeated LG moments')
        if state['updates']==0 and saved['state']:
            raise ValueError('Initial LG state cannot contain moments')
        for group,live_group in zip(saved['param_groups'],self.optimizer.param_groups):
            endpoint=False
            for key,p in zip(group['params'],live_group['params']):
                moment=saved['state'].get(key)
                if moment is None: continue
                if (set(moment)!={'step','exp_avg','exp_avg_sq'} or
                        not 1<=float(moment['step'])<=state['updates']):
                    raise ValueError('LG moment keys/progress changed')
                endpoint |= float(moment['step'])==state['updates']
                for name in ('exp_avg','exp_avg_sq'):
                    value=moment[name]
                    if (value.shape!=p.shape or value.dtype!=p.dtype
                            or not bool(self.torch.isfinite(value).all())):
                        raise ValueError('LG moment shape/dtype/finite changed')
            if state['updates'] and not endpoint:
                raise ValueError('No LG group moment at declared endpoint')
        current=self.model.state_dict()
        if set(state['model'])!=set(current): raise ValueError('LG state keys changed')
        for key,value in state['model'].items():
            if value.shape!=current[key].shape or value.dtype!=current[key].dtype:
                raise ValueError('LG state shape/dtype drift')
            if value.is_floating_point() and not bool(self.torch.isfinite(value).all()):
                raise ValueError('Nonfinite LG checkpoint')
        self.failed=True
        self.model.load_state_dict(state['model'],strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        backend=RNGBackend(torch=self.torch,cuda=True) if rng_backend is None else rng_backend
        self.rng=IndependentRNG(backend,state=state['rng'])
        self.updates=state['updates']; self.failed=False


def build_lg_runtime(reference,arm,state):
    import torch
    from matcher_ladder import lg_template,LGLadder
    from matcher_ladder_matrix import LadderMatrixCell
    initializer=IndependentRNG(RNGBackend(torch=torch,cuda=True),seed=53)
    with initializer.scope():
        template=lg_template(seed=53,flash=False)
        matcher=LGLadder(template,arm,detach_features=state=='frozen')
        model=LadderMatrixCell(arm,state,matcher,
                              xfeat_net=reference.net if state=='unfrozen' else None).cuda()
    return LGCellRuntime(model,arm,state,rng_state=initializer.state_dict())
