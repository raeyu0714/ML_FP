"""Author Tiny rungs and actual official loss/update adapter, imported lazily.

Complete unfrozen forward delegates unchanged to the verified author class.
Reduced rungs remove heads, not substitute a pilot geometry objective. Frozen
features may be shared; every unfrozen cell recomputes its own backbone graph.
"""
import copy
import hashlib
import os
from pathlib import Path

from shared_window_plan import canonical_sha,TINY_ARMS
from shared_window_rng import IndependentRNG,RNGBackend,rng_digest


def native_tiny_recipe(arm,state):
    if arm not in TINY_ARMS or state not in ('frozen','unfrozen'):
        raise ValueError('Exact native Tiny rung/state required')
    from ray_cv_official_tiny import ROMA_PIN,XFEAT_PIN,XFEAT_SHA,ARCHIVE_SHA
    from tiny_official_model import TRAIN_SOURCE_SHA256
    return dict(schema='native-shared-tiny-cell-v1',arm=arm,feature_state=state,seed=53,
        batch_pairs=8,input_hw=[768,1024],full_updates=250000,pair_exposures=2000000,
        optimizer='AdamW',lr=1e-4,weight_decay=.01,milestone=225000,gamma=.1,
        grad_clip_norm=.01,grad_scaler_growth_interval=1000000,autocast=False,
        loss='author RobustLosses ce.01 local_dist{4:4} alpha{4:.15,8:.15} c1e-4 epe_mask.001',
        scale_outputs=([8,4] if arm=='tiny_full' else [8]),
        bn_policy='author train heads; unfrozen backbone train; frozen backbone eval',
        initialization='pinned original XFeat plus fresh seed53 author heads',
        gradient_policy='author coarse-to-fine detached warp; live unfrozen backbone',
        numeric_runtime=dict(cudnn_allow_tf32=True,cudnn_deterministic=True,cudnn_benchmark=False,
                             matmul_allow_tf32=False,cublas_workspace_config=':4096:8'),
        frozen_feature_policy='only common original eval XFeat; detached no inference tensors',
        sampling='shared official full-universe pair stream; isolated saved augmentation RNG',
        source_identity=dict(roma=ROMA_PIN,xfeat=XFEAT_PIN,initial_xfeat_sha256=XFEAT_SHA,
                             author_definition_sha256=TRAIN_SOURCE_SHA256,metadata_sha256=ARCHIVE_SHA))


def native_rung_class(author_class):
    import torch
    from torch.nn import functional as F

    class NativeTinyRung(author_class):
        def __init__(self,backbone,arm,state):
            if arm not in TINY_ARMS or state not in ('frozen','unfrozen'):
                raise ValueError('Unknown native Tiny arm/state')
            # Construct ALL heads before removing some: same common seed53
            # initialization at every rung, without extra pretrained head load.
            super().__init__(xfeat=backbone,freeze_xfeat=state=='frozen',exact_softmax=True)
            self.arm=arm; self.feature_state=state
            if arm!='tiny_full': del self.fine_matcher
            if arm=='tiny_corr': del self.coarse_matcher

        @property
        def device(self): return next(self.xfeat[0].parameters()).device

        def train(self,mode=True):
            super().train(mode)
            if self.freeze_xfeat: self.xfeat[0].eval()
            return self

        def forward(self,batch,*,cached=None):
            if cached is not None and not self.freeze_xfeat:
                raise ValueError('Unfrozen Tiny cannot consume detached cached features')
            if cached is None and self.arm=='tiny_full':
                # Preserve exact author full forward, BN, interpolation, detach.
                return super().forward(batch)
            im0,im1=batch['im_A'],batch['im_B']
            if im0.shape!=im1.shape or im0.ndim!=4 or im0.shape[1]!=3:
                raise ValueError('Equal native RGB batch inputs required')
            _,_,height,width=im1.shape
            if height%32 or width%32:
                raise ValueError('Native staged input dimensions must be divisible by32')
            if cached is None:
                im0,_,_=self.preprocess_tensor(im0); im1,_,_=self.preprocess_tensor(im1)
                fine,coarse=self.forward_single(torch.cat((im0,im1),dim=0))
                f0,f1=fine.chunk(2); c0,c1=coarse.chunk(2)
            else:
                if set(cached)!={'fine0','fine1','coarse0','coarse1'}:
                    raise ValueError('Complete native fine/coarse cached features required')
                f0,f1,c0,c1=(cached[k] for k in ('fine0','fine1','coarse0','coarse1'))
                if any(x.requires_grad or x.grad_fn is not None or torch.is_inference(x)
                       for x in (f0,f1,c0,c1)):
                    raise ValueError('Frozen features must be detached normal autograd tensors')
                b=im0.shape[0]
                if (f0.shape!=f1.shape or c0.shape!=c1.shape or
                        tuple(f0.shape)!=(b,24,height//4,width//4) or
                        tuple(c0.shape)!=(b,64,height//8,width//8)):
                    raise ValueError('Cached features differ from input support/batch')
            corr=self.corr_volume(c0,c1)
            warp=self.pos_embed(corr)
            matches=torch.cat((warp,torch.zeros_like(warp[:,-1:])),dim=1)
            scale=torch.tensor((2/width,2/height,1)).to(im0.device)[None,:,None,None]
            if self.arm!='tiny_corr':
                warped=F.grid_sample(c1,matches.permute(0,2,3,1)[...,:2],mode='bilinear',align_corners=False)
                matches=matches+self.coarse_matcher(torch.cat((c0,warped,warp),dim=1))*scale
            out={8:{'flow':matches[:,:2],'certainty':matches[:,2:]}}
            if self.arm=='tiny_full':
                up=F.interpolate(matches,size=f0.shape[-2:],mode='bilinear',align_corners=False).detach()
                warped=F.grid_sample(f1,up.permute(0,2,3,1)[...,:2],mode='bilinear',align_corners=False)
                fine_matches=up+self.fine_matcher(torch.cat((f0,warped,up[:,:2]),dim=1))*scale
                out[4]={'flow':fine_matches[:,:2],'certainty':fine_matches[:,2:]}
            return out

    return NativeTinyRung


def frozen_native_features(author_model,batch):
    """Use author preprocessing/forward_single exactly once for common features."""
    import torch
    if not author_model.freeze_xfeat:
        raise ValueError('Only original frozen reference features may be shared')
    author_model.train(True)  # Heads train; hidden backbone remains eval.
    with torch.no_grad():
        im0,_,_=author_model.preprocess_tensor(batch['im_A'])
        im1,_,_=author_model.preprocess_tensor(batch['im_B'])
        fine,coarse=author_model.forward_single(torch.cat((im0,im1),dim=0))
        f0,f1=fine.chunk(2); c0,c1=coarse.chunk(2)
        return dict(fine0=f0.detach(),fine1=f1.detach(),coarse0=c0.detach(),coarse1=c1.detach())


class TinyCellRuntime:
    def __init__(self,model,arm,state,*,rng_state=None):
        import torch
        from romatch.losses.robust_loss_tiny_roma import RobustLosses
        self.torch=torch; self.model=model; self.recipe=native_tiny_recipe(arm,state)
        self.recipe['torch_version']=str(torch.__version__)
        self.recipe_sha=canonical_sha(self.recipe)
        self.cell_id=arm+'__'+state; self.updates=0; self.failed=False
        # Author frozen backbone lives in a Python list, so model.state_dict()
        # excludes it. Persist and verify it explicitly; never silently load a
        # different reference into the backbone shared by other frozen cells.
        self.reference_sha=(rng_digest(model.xfeat[0].state_dict()) if model.freeze_xfeat else None)
        self.rng=IndependentRNG(RNGBackend(torch=torch,cuda=True),seed=53,state=rng_state)
        self.parameters=[p for p in model.parameters() if p.requires_grad]
        self.trainable=self.cell_id!='tiny_corr__frozen'
        if bool(self.parameters)!=self.trainable:
            raise ValueError('Native Tiny optimizer ownership changed')
        self.optimizer=self.scheduler=self.scaler=None
        if self.trainable:
            self.optimizer=torch.optim.AdamW(self.parameters,lr=1e-4,weight_decay=.01)
            self.scheduler=torch.optim.lr_scheduler.MultiStepLR(self.optimizer,milestones=[225000])
            self.scaler=torch.cuda.amp.GradScaler(growth_interval=1000000)
        self.objective=RobustLosses(ce_weight=.01,local_dist={4:4},depth_interpolation_mode='bilinear',
                                   alpha={4:.15,8:.15},c=1e-4,epe_mask_prob_th=.001)

    def check_frozen_reference(self,*,saved=None,full=False):
        if not self.model.freeze_xfeat:
            if saved is not None: raise ValueError('Live Tiny must save backbone in registered model state')
            return None
        backbone=self.model.xfeat[0]
        if (any(module.training for module in backbone.modules())
                or any(p.requires_grad or p.grad is not None for p in backbone.parameters())):
            raise ValueError('Frozen reference BN/gradient ownership changed')
        if saved is not None or full:
            current=backbone.state_dict()
            if rng_digest(current)!=self.reference_sha:
                raise ValueError('Hidden frozen reference weight/buffers changed')
            if saved is not None and rng_digest(saved)!=self.reference_sha:
                raise ValueError('Checkpoint contains a different frozen reference')
            return current
        return None

    def step(self,batch,*,cached=None):
        if self.failed: raise RuntimeError('Failed cell requires durable checkpoint restore')
        self.check_frozen_reference()
        if not self.trainable:
            # Static corr is evaluated at fixed endpoints, not run250k times.
            return dict(optimizer_updates=0,parameters_validated=True,static_control=True)
        if batch['im_A'].shape[:2]!=(8,3) or batch['im_B'].shape!=batch['im_A'].shape:
            raise ValueError('Native Tiny requires actual physical batch8')
        import romatch
        try:
            with self.rng.scope():
                self.model.train(True)
                self.optimizer.zero_grad()
                romatch.STEP_SIZE=8; romatch.GLOBAL_STEP=self.updates*8
                out=self.model(batch,cached=cached)
                loss=self.objective(out,batch)
                if not bool(self.torch.isfinite(loss)):
                    raise ValueError('Nonfinite native loss')
                self.scaler.scale(loss).backward(); self.scaler.unscale_(self.optimizer)
                groups={'backbone':self.model.xfeat[0]} if not self.model.freeze_xfeat else {}
                if self.model.arm!='tiny_corr': groups['coarse']=self.model.coarse_matcher
                if self.model.arm=='tiny_full': groups['fine']=self.model.fine_matcher
                norms={}
                for name,module in groups.items():
                    grads=[p.grad for p in module.parameters() if p.requires_grad and p.grad is not None]
                    if (not grads or any(not bool(self.torch.isfinite(g).all()) for g in grads)
                            or not any(bool(self.torch.count_nonzero(g)) for g in grads)):
                        raise ValueError('Missing/zero/nonfinite gradients: '+name)
                    norms[name]=float(self.torch.stack([g.detach().norm() for g in grads]).norm())
                self.torch.nn.utils.clip_grad_norm_(self.parameters,.01)
                old_scale=self.scaler.get_scale()
                self.scaler.step(self.optimizer); self.scaler.update()
                if self.scaler.get_scale()<old_scale:
                    raise ValueError('GradScaler skipped an update; cannot commit exposure')
                # Same author floor policy, no AMP/autocast architecture change.
                if self.scaler._scale<1.:
                    self.scaler._scale=self.torch.tensor(1.,device=self.scaler._scale.device)
                if any(not bool(self.torch.isfinite(p).all()) for p in self.parameters):
                    raise ValueError('Nonfinite learned parameters')
                self.scheduler.step(); self.updates+=1
                romatch.GLOBAL_STEP=self.updates*8
                return dict(loss=float(loss.detach()),optimizer_updates=1,
                            parameters_validated=True,group_grad_norms=norms)
        except Exception:
            self.failed=True
            raise

    def state_dict(self):
        if self.failed: raise RuntimeError('Failed cell cannot publish advanced state')
        reference=self.check_frozen_reference(full=True)
        return dict(schema='shared-native-tiny-checkpoint-v2',cell_id=self.cell_id,
            recipe=copy.deepcopy(self.recipe),recipe_sha256=self.recipe_sha,
            model=self.model.state_dict(),optimizer=self.optimizer.state_dict() if self.optimizer else None,
            scheduler=self.scheduler.state_dict() if self.scheduler else None,
            scaler=self.scaler.state_dict() if self.scaler else None,
            reference_backbone=reference,reference_backbone_sha256=self.reference_sha,
            rng=self.rng.state_dict(),updates=self.updates,pair_exposures=self.updates*8)

    def load_state_dict(self,state):
        """Strict settled per-cell restore; legacy native100 needs a separate gate."""
        expected={'schema','cell_id','recipe','recipe_sha256','model','optimizer',
                  'scheduler','scaler','rng','updates','pair_exposures',
                  'reference_backbone','reference_backbone_sha256'}
        if (not isinstance(state,dict) or set(state)!=expected
                or state['schema']!='shared-native-tiny-checkpoint-v2'
                or state['cell_id']!=self.cell_id or state['recipe']!=self.recipe
                or state['recipe_sha256']!=self.recipe_sha
                or type(state['updates']) is not int or not 0<=state['updates']<=250000
                or state['pair_exposures']!=state['updates']*8
                or (not self.trainable and state['updates']!=0)):
            raise ValueError('Native cell checkpoint recipe/ownership/progress differs')
        if state['reference_backbone_sha256']!=self.reference_sha:
            raise ValueError('Frozen reference checkpoint identity drift')
        if self.model.freeze_xfeat and not isinstance(state['reference_backbone'],dict):
            raise ValueError('Hidden frozen backbone checkpoint state missing')
        self.check_frozen_reference(saved=state['reference_backbone'],full=True)
        current=self.model.state_dict()
        if set(state['model'])!=set(current): raise ValueError('Native model state keys changed')
        for key,tensor in state['model'].items():
            if tensor.shape!=current[key].shape or tensor.dtype!=current[key].dtype:
                raise ValueError('Native model state shape/dtype changed: '+key)
            if tensor.is_floating_point() and not bool(self.torch.isfinite(tensor).all()):
                raise ValueError('Nonfinite native checkpoint tensor')
        # Validate optimizer/schedule at the declared global progress, not job length.
        if self.trainable:
            from ray_cv_official_tiny import validate_optimizer_checkpoint
            validate_optimizer_checkpoint(dict(completed_updates=state['updates'],
                                                optimizer=state['optimizer'],scheduler=state['scheduler']))
            saved_ids=state['optimizer']['param_groups'][0]['params']
            moments=state['optimizer']['state']
            if len(saved_ids)!=len(self.parameters) or len(set(saved_ids))!=len(saved_ids):
                raise ValueError('Optimizer parameter ownership/count changed')
            if state['updates'] and set(moments)!=set(saved_ids):
                raise ValueError('Missing native optimizer moments')
            if not state['updates'] and moments:
                raise ValueError('Initial state cannot contain optimized moments')
            for parameter,key in zip(self.parameters,saved_ids):
                if key not in moments: continue
                item=moments[key]
                if set(item)!={'step','exp_avg','exp_avg_sq'} or float(item['step'])!=state['updates']:
                    raise ValueError('Native optimizer step/keys changed')
                for name in ('exp_avg','exp_avg_sq'):
                    tensor=item[name]
                    if (tensor.shape!=parameter.shape or tensor.dtype!=parameter.dtype
                            or not bool(self.torch.isfinite(tensor).all())):
                        raise ValueError('Native optimizer moment shape/dtype/finite changed')
        elif any(state[k] is not None for k in ('optimizer','scheduler','scaler')):
            raise ValueError('Static control cannot carry optimizer state')
        self.failed=True  # Partial restore failure must not permit continued RAM training.
        self.model.load_state_dict(state['model'],strict=True)
        if self.trainable:
            self.optimizer.load_state_dict(state['optimizer'])
            self.scheduler.load_state_dict(state['scheduler']); self.scaler.load_state_dict(state['scaler'])
        self.rng=IndependentRNG(RNGBackend(torch=self.torch,cuda=True),state=state['rng'])
        self.updates=state['updates']; self.failed=False


def build_tiny_runtime(g2l_root,arm,state,*,frozen_backbone=None):
    """Load pinned XFeat locally, construct author heads under isolated seed53."""
    import torch
    from modules.model import XFeatModel as Backbone
    from tiny_official_model import training_model_class
    from ray_cv_official_tiny import XFEAT_SHA
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise ValueError('Set reviewed numeric runtime before CUDA initialization')
    root=Path(g2l_root)
    author=training_model_class(root/'third_party/RoMa/experiments/train_tiny_roma_v1_outdoor.py')
    initializer=IndependentRNG(RNGBackend(torch=torch,cuda=True),seed=53)
    with initializer.scope():
        if frozen_backbone is None:
            path=root/'third_party/accelerated_features/weights/xfeat.pt'
            if path.is_symlink(): raise ValueError('Pinned original weight cannot be symlink')
            with path.open('rb') as handle:
                if hashlib.file_digest(handle,'sha256').hexdigest()!=XFEAT_SHA:
                    raise ValueError('Original XFeat weight SHA changed')
            backbone=Backbone()
            backbone.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            for name in ('heatmap_head','keypoint_head','fine_matcher'): delattr(backbone,name)
            backbone=backbone.cuda()
        else:
            if state!='frozen': raise ValueError('Live cells cannot share a reference backbone')
            # Reserve identical RNG draws from Backbone initialization even when
            # the frozen network is shared; head initialization must not depend
            # on build order or whether a prior frozen runtime already exists.
            unused=Backbone(); del unused
            backbone=frozen_backbone
        if state=='frozen':
            backbone.eval()
            for parameter in backbone.parameters(): parameter.requires_grad_(False)
        model=native_rung_class(author)(backbone,arm,state).cuda()
    # Continue model RNG from after initialization, not a per-update reseed.
    return TinyCellRuntime(model,arm,state,rng_state=initializer.state_dict())
